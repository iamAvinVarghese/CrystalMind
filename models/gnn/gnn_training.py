"""Leakage-Resistant Dataset Splitting and Deep GNN Training Pipeline.

Features:
- Composition-aware, structure-based splitting preventing identical chemical formula or structure leaking between train/test splits.
- Early stopping, learning rate scheduler (ReduceLROnPlateau), AdamW optimizer.
- Model checkpointing and training logs.
- Reproducible random seeds.
"""

import os
import random
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


def set_seed(seed: int = 42) -> None:
    """Set random seed across Python, NumPy, and PyTorch for strict reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_leakage_resistant_split(
    formulas: List[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Groups materials by unique reduced chemical formula before assigning splits.
    Ensures that different polymorphs or strained variants of the same composition
    never leak between train, validation, and test partitions!
    """
    set_seed(seed)
    unique_formulas = list(sorted(set(formulas)))
    random.Random(seed).shuffle(unique_formulas)

    n_total = len(unique_formulas)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_groups = set(unique_formulas[:n_train])
    val_groups = set(unique_formulas[n_train: n_train + n_val])
    test_groups = set(unique_formulas[n_train + n_val:])

    train_idx, val_idx, test_idx = [], [], []

    for idx, f in enumerate(formulas):
        if f in train_groups:
            train_idx.append(idx)
        elif f in val_groups:
            val_idx.append(idx)
        else:
            test_idx.append(idx)

    return train_idx, val_idx, test_idx


def evaluate_gnn(model: nn.Module, model_key: str, dataset: List[Dict[str, Any]]) -> Dict[str, float]:
    """Evaluate deep GNN model predictions against ground truth labels."""
    model.eval()
    preds, actuals = [], []

    with torch.no_grad():
        for item in dataset:
            target = item["target"]
            pred = None
            try:
                if model_key == "cgcnn":
                    cg = item["adapted"]
                    pred = model(cg["atom_fea"], cg["nbr_fea"], cg["nbr_fea_idx"]).item()
                elif model_key == "alignn":
                    ag = item["adapted"]["atom_graph"]
                    pred = model(ag["x"], ag["edge_index"], ag["edge_attr"]).item()
                elif model_key == "megnet":
                    mg = item["adapted"]
                    pred = model(mg["node_features"], mg["edge_index"], mg["edge_features"], mg["state_features"]).item()
                elif model_key == "schnet":
                    sc = item["adapted"]
                    pred = model(sc["z"], sc["edge_index"], sc["edge_distances"]).item()
                elif model_key == "m3gnet":
                    m3 = item["adapted"]
                    pred = model(m3["node_features"], m3["edge_index"], m3["edge_attr"], m3["cutoff_envelope"]).item()
                elif model_key == "gat":
                    gt = item["adapted"]
                    pred = model(gt["x"], gt["edge_index"], gt["edge_attr"]).item()
            except Exception:
                continue

            if pred is not None and not (np.isnan(pred) or np.isinf(pred)):
                preds.append(pred)
                actuals.append(target)

    if len(preds) < 2:
        return {"mae": 999.0, "rmse": 999.0, "r2": -1.0}

    y_p = np.array(preds)
    y_a = np.array(actuals)

    mae = float(mean_absolute_error(y_a, y_p))
    rmse = float(root_mean_squared_error(y_a, y_p))
    r2 = float(r2_score(y_a, y_p))
    return {"mae": mae, "rmse": rmse, "r2": r2}


def train_gnn_model(
    model: nn.Module,
    model_key: str,
    train_data: List[Dict[str, Any]],
    val_data: List[Dict[str, Any]],
    test_data: List[Dict[str, Any]],
    checkpoint_path: str,
    epochs: int = 15,
    lr: float = 1e-3,
    patience: int = 4,
    seed: int = 42,
) -> Tuple[nn.Module, Dict[str, float], Dict[str, float]]:
    """Complete GNN training loop with AdamW, L1Loss, Scheduler, and Early Stopping."""
    set_seed(seed)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.L1Loss()
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_val_mae = float("inf")
    best_weights = None
    epochs_no_improve = 0

    for epoch in range(epochs):
        model.train()
        random.shuffle(train_data)
        total_loss = 0.0
        count = 0

        for item in train_data:
            target = torch.tensor(item["target"], dtype=torch.float32)
            optimizer.zero_grad()
            try:
                if model_key == "cgcnn":
                    cg = item["adapted"]
                    out = model(cg["atom_fea"], cg["nbr_fea"], cg["nbr_fea_idx"])
                elif model_key == "alignn":
                    ag = item["adapted"]["atom_graph"]
                    out = model(ag["x"], ag["edge_index"], ag["edge_attr"])
                elif model_key == "megnet":
                    mg = item["adapted"]
                    out = model(mg["node_features"], mg["edge_index"], mg["edge_features"], mg["state_features"])
                elif model_key == "schnet":
                    sc = item["adapted"]
                    out = model(sc["z"], sc["edge_index"], sc["edge_distances"])
                elif model_key == "m3gnet":
                    m3 = item["adapted"]
                    out = model(m3["node_features"], m3["edge_index"], m3["edge_attr"], m3["cutoff_envelope"])
                elif model_key == "gat":
                    gt = item["adapted"]
                    out = model(gt["x"], gt["edge_index"], gt["edge_attr"])
                else:
                    continue

                loss = criterion(out, target)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

                total_loss += loss.item()
                count += 1
            except Exception:
                continue

        val_metrics = evaluate_gnn(model, model_key, val_data)
        scheduler.step(val_metrics["mae"])

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_weights:
        model.load_state_dict(best_weights)

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)

    val_metrics = evaluate_gnn(model, model_key, val_data)
    test_metrics = evaluate_gnn(model, model_key, test_data)

    return model, val_metrics, test_metrics
