"""Comprehensive Model Training & Benchmarking Orchestrator.

Trains all 10 models (4 Traditional ML + 6 Deep GNN) on real JARVIS-DFT crystal structures
for the two target properties (Band Gap and Formation Energy per Atom) using leakage-resistant splits.
"""

import os
import sys

# Ensure CrystalMind project root is in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import json
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
import torch

from pymatgen.core import Structure
from preprocessing.cif_parser import parse_cif_text_to_atoms, atoms_to_cif_string
from preprocessing.featurizer import featurize_structure
from preprocessing.graph_generator import CrystalGraphGenerator
from preprocessing.adapters import GNNGraphAdapters

from models.registry import (
    CHECKPOINTS_DIR,
    update_model_checkpoint,
)
from models.targets_config import EXTENDED_TARGETS
from models.traditional.traditional_models import train_traditional_model
from models.gnn.gnn_models import CGCNN, ALIGNN, MEGNet, SchNet, M3GNet, GAT
from models.gnn.gnn_training import create_leakage_resistant_split, train_gnn_model


def run_benchmarking(target_property: str = "formation_energy", max_records: int = 350) -> Dict[str, Any]:
    """Train and benchmark models on real JARVIS-DFT data for selected target."""
    print(f"=== Starting Real Benchmark for Target: {target_property} (Max: {max_records}) ===")
    from services.data_service import load_raw_dataset

    raw_data, err = load_raw_dataset(max_records=max_records)
    if err or not raw_data:
        raise RuntimeError(f"Could not load raw data: {err}")

    target_cfg = EXTENDED_TARGETS[target_property]
    raw_col = target_cfg["raw_field"]

    valid_structures = []
    formulas = []
    y_values = []
    graph_items = []

    generator = CrystalGraphGenerator(cutoff_radius=5.0, max_neighbors=12)

    for r in raw_data:
        val = r.get(raw_col)
        if val in (None, "", "na"):
            continue
        try:
            val_flt = float(val)
        except ValueError:
            continue

        atoms_dict = r.get("atoms")
        if not atoms_dict:
            continue

        try:
            from jarvis.core.atoms import Atoms
            jarvis_atoms = Atoms.from_dict(atoms_dict)
            struct = Structure(
                lattice=jarvis_atoms.lattice.matrix,
                species=jarvis_atoms.elements,
                coords=jarvis_atoms.frac_coords,
            )
            g = generator.build_graph(struct)

            valid_structures.append(struct)
            formulas.append(str(r.get("formula") or struct.composition.reduced_formula))
            y_values.append(val_flt)
            graph_items.append(g)
        except Exception:
            continue

    n_samples = len(valid_structures)
    print(f"Collected {n_samples} valid crystal structures with physical labels.")
    if n_samples < 20:
        raise RuntimeError(f"Insufficient samples ({n_samples}) for training.")

    # 1. Leakage-Resistant Composition Split
    train_idx, val_idx, test_idx = create_leakage_resistant_split(formulas, seed=42)
    print(f"Split sizes -> Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

    # 2. Featurize for Traditional ML
    X_features = np.array([featurize_structure(s) for s in valid_structures], dtype=np.float32)
    y_arr = np.array(y_values, dtype=np.float32)

    X_train, y_train = X_features[train_idx], y_arr[train_idx]
    X_val, y_val = X_features[val_idx], y_arr[val_idx]
    X_test, y_test = X_features[test_idx], y_arr[test_idx]

    benchmark_summary = {}

    # -------------------------------------------------------------
    # Traditional Models (1 - 4)
    # -------------------------------------------------------------
    trad_keys = ["linear_regression", "random_forest", "xgboost", "svr"]
    for mkey in trad_keys:
        ckpt = os.path.join(CHECKPOINTS_DIR, f"{mkey}_{target_property}.joblib")
        print(f"--> Training {mkey}...")
        _, val_m, test_m = train_traditional_model(
            model_key=mkey,
            X_train=X_train, y_train=y_train,
            X_val=X_val, y_val=y_val,
            X_test=X_test, y_test=y_test,
            checkpoint_path=ckpt,
            random_state=42,
        )
        update_model_checkpoint(mkey, target_property, ckpt, val_m, test_m)
        benchmark_summary[mkey] = {"val": val_m, "test": test_m}
        print(f"    Done {mkey}: Test MAE={test_m['mae']:.4f}, Test R2={test_m['r2']:.4f}")

    # -------------------------------------------------------------
    # Deep GNN Models (5 - 10)
    # -------------------------------------------------------------
    gnn_configs = [
        ("cgcnn", CGCNN(orig_atom_fea_len=8, nbr_fea_len=26, atom_fea_len=64, n_conv=3), GNNGraphAdapters.to_cgcnn),
        ("alignn", ALIGNN(atom_in_dim=8, edge_in_dim=26, hidden_dim=64), GNNGraphAdapters.to_alignn),
        ("megnet", MEGNet(node_dim=8, edge_dim=26, state_dim=3, hidden_dim=64), GNNGraphAdapters.to_megnet),
        ("schnet", SchNet(hidden_dim=64), GNNGraphAdapters.to_schnet),
        ("m3gnet", M3GNet(node_dim=8, edge_dim=26, hidden_dim=64), GNNGraphAdapters.to_m3gnet),
        ("gat", GAT(in_features=8, edge_dim=26, hidden_dim=64), GNNGraphAdapters.to_gat),
    ]

    for gkey, model_inst, adapter_fn in gnn_configs:
        print(f"--> Preprocessing graphs & Training GNN: {gkey}...")
        dataset = []
        for g, y in zip(graph_items, y_values):
            try:
                ad = adapter_fn(g)
                dataset.append({"adapted": ad, "target": y})
            except Exception:
                continue

        d_train = [dataset[i] for i in train_idx if i < len(dataset)]
        d_val = [dataset[i] for i in val_idx if i < len(dataset)]
        d_test = [dataset[i] for i in test_idx if i < len(dataset)]

        ckpt = os.path.join(CHECKPOINTS_DIR, f"{gkey}_{target_property}.pt")
        trained_model, val_m, test_m = train_gnn_model(
            model=model_inst,
            model_key=gkey,
            train_data=d_train,
            val_data=d_val,
            test_data=d_test,
            checkpoint_path=ckpt,
            epochs=12,
            lr=1.5e-3,
            seed=42,
        )
        update_model_checkpoint(gkey, target_property, ckpt, val_m, test_m)
        benchmark_summary[gkey] = {"val": val_m, "test": test_m}
        print(f"    Done {gkey}: Test MAE={test_m['mae']:.4f}, Test R2={test_m['r2']:.4f}")

    print("=== Benchmarking & Training for all 10 Models Complete! ===")
    return benchmark_summary


if __name__ == "__main__":
    run_benchmarking("formation_energy", max_records=250)
    run_benchmarking("band_gap", max_records=250)
