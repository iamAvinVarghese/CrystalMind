"""CrystalMind AI - Central Model Registry.

Records and tracks:
- Model Name & Model Type (Traditional ML vs. Deep GNN)
- Supported Target Properties (Band Gap, Formation Energy)
- Input Representation (Tabular Descriptors, Crystal Graphs, Line Graphs)
- Training Status ('not_trained', 'trained', 'unavailable')
- Checkpoint Path & Storage
- Validation & Testing Metrics (MAE, RMSE, R2 Score)
- Software Requirements & Environment Availability
"""

import os
import json
from typing import Dict, Any, List, Optional
from database import db_manager

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINTS_DIR = os.path.join(BASE_DIR, "models", "checkpoints")
REGISTRY_FILE = os.path.join(CHECKPOINTS_DIR, "model_registry.json")

from models.targets_config import EXTENDED_TARGETS as TARGETS

# The 10 canonical models
MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    # Traditional Machine Learning (1-4)
    "linear_regression": {
        "name": "Linear Regression",
        "type": "Traditional ML",
        "family": "traditional",
        "input_rep": "Pymatgen Compositional & Structural Descriptors",
        "description": "Baseline ordinary least squares with Ridge L2 regularization on physical descriptors.",
        "requirements": ["scikit-learn", "numpy"],
    },
    "random_forest": {
        "name": "Random Forest Regressor",
        "type": "Traditional ML",
        "family": "traditional",
        "input_rep": "Pymatgen Compositional & Structural Descriptors",
        "description": "Ensemble of 100 decorrelated decision trees with feature bootstrap subsampling.",
        "requirements": ["scikit-learn"],
    },
    "xgboost": {
        "name": "XGBoost Regressor",
        "type": "Traditional ML",
        "family": "traditional",
        "input_rep": "Pymatgen Compositional & Structural Descriptors",
        "description": "Extreme Gradient Boosting decision trees with second-order gradient optimization.",
        "requirements": ["xgboost"],
    },
    "svr": {
        "name": "Support Vector Regression (SVR)",
        "type": "Traditional ML",
        "family": "traditional",
        "input_rep": "Standardized Compositional & Structural Descriptors",
        "description": "Epsilon-SVR using Radial Basis Function (RBF) kernel in dual space.",
        "requirements": ["scikit-learn"],
    },
    # Graph & Deep Learning (5-10)
    "cgcnn": {
        "name": "CGCNN",
        "type": "Graph Neural Network",
        "family": "gnn",
        "input_rep": "Crystal Graph with Gaussian RBF expanded bond distances",
        "description": "Crystal Graph Convolutional Neural Network (Xie & Grossman, 2018) with convolutional and softplus pooling.",
        "requirements": ["torch", "pymatgen"],
    },
    "alignn": {
        "name": "ALIGNN",
        "type": "Graph Neural Network",
        "family": "gnn",
        "input_rep": "Atomistic Graph + Line Graph of Triplet Bond Angles",
        "description": "Atomistic Line Graph Neural Network (Choudhary & DeCost, 2021) alternating atom and bond angle convolutions.",
        "requirements": ["torch", "jarvis-tools"],
    },
    "megnet": {
        "name": "MEGNet",
        "type": "Graph Neural Network",
        "family": "gnn",
        "input_rep": "Crystal Graph with Global State Attributes",
        "description": "Materials Graph Network (Chen et al., 2019) with unified atom, bond, and state update functions.",
        "requirements": ["torch"],
    },
    "schnet": {
        "name": "SchNet",
        "type": "Continuous-Filter GNN",
        "family": "gnn",
        "input_rep": "Cartesian Coordinate Positions and Nuclear Charges",
        "description": "Continuous-filter convolutional network (Schütt et al., 2018) modeling interatomic electrostatic and quantum forces.",
        "requirements": ["torch"],
    },
    "m3gnet": {
        "name": "M3GNet",
        "type": "Graph Neural Network",
        "family": "gnn",
        "input_rep": "Many-Body Graph with Polynomial Cutoff Envelope",
        "description": "Universal Materials Graph network (Chen & Ong, 2022) with smooth many-body potential approximations.",
        "requirements": ["torch"],
    },
    "gat": {
        "name": "GAT (Graph Attention Network)",
        "type": "Attentive GNN",
        "family": "gnn",
        "input_rep": "Atomistic Graph with Multi-Head Self-Attention",
        "description": "Multi-head attention mechanism over crystallographic neighbor spheres with edge bias.",
        "requirements": ["torch"],
    },
}


def load_registry() -> Dict[str, Any]:
    """Load registry records from disk and merge with database."""
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    if not os.path.exists(REGISTRY_FILE):
        registry_data = {}
        for mid, meta in MODEL_CATALOG.items():
            for target_key in TARGETS.keys():
                full_id = f"{mid}_{target_key}"
                registry_data[full_id] = {
                    "model_id": full_id,
                    "model_key": mid,
                    "name": f"{meta['name']} ({TARGETS[target_key]['name']})",
                    "base_name": meta["name"],
                    "target_property": target_key,
                    "target_name": TARGETS[target_key]["name"],
                    "target_unit": TARGETS[target_key]["unit"],
                    "model_type": meta["type"],
                    "family": meta["family"],
                    "input_rep": meta["input_rep"],
                    "description": meta["description"],
                    "requirements": meta["requirements"],
                    "status": "not_trained",
                    "checkpoint_path": None,
                    "metrics": {
                        "val_mae": None,
                        "val_rmse": None,
                        "val_r2": None,
                        "test_mae": None,
                        "test_rmse": None,
                        "test_r2": None,
                    },
                    "trained_at": None,
                    "seed": 42,
                }
        save_registry(registry_data)
        return registry_data

    try:
        with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_registry(registry_data: Dict[str, Any]) -> None:
    """Save registry records to JSON and sync trained models to SQLite."""
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
        json.dump(registry_data, f, indent=2)

    # Sync trained models to SQLite database
    conn = db_manager.get_connection()
    cur = conn.cursor()
    for full_id, entry in registry_data.items():
        if entry.get("status") == "trained" and entry.get("metrics"):
            m = entry["metrics"]
            cur.execute(
                """
                INSERT INTO models (
                    model_id, name, architecture, target_property,
                    mae, rmse, r2_score, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_id) DO UPDATE SET
                    mae=excluded.mae,
                    rmse=excluded.rmse,
                    r2_score=excluded.r2_score,
                    status=excluded.status
                """,
                (
                    full_id,
                    entry["name"],
                    entry["base_name"],
                    entry["target_name"],
                    m.get("test_mae") or m.get("val_mae"),
                    m.get("test_rmse") or m.get("val_rmse"),
                    m.get("test_r2") or m.get("val_r2"),
                    "ready",
                ),
            )
    conn.commit()
    conn.close()


def update_model_checkpoint(
    model_key: str,
    target_property: str,
    checkpoint_path: str,
    val_metrics: Dict[str, float],
    test_metrics: Dict[str, float],
    training_log: Optional[Dict[str, Any]] = None,
) -> None:
    """Update registry record when a model finishes training."""
    registry = load_registry()
    full_id = f"{model_key}_{target_property}"

    if full_id not in registry:
        # Initialize if absent
        meta = MODEL_CATALOG[model_key]
        registry[full_id] = {
            "model_id": full_id,
            "model_key": model_key,
            "name": f"{meta['name']} ({TARGETS[target_property]['name']})",
            "base_name": meta["name"],
            "target_property": target_property,
            "target_name": TARGETS[target_property]["name"],
            "target_unit": TARGETS[target_property]["unit"],
            "model_type": meta["type"],
            "family": meta["family"],
            "input_rep": meta["input_rep"],
            "description": meta["description"],
            "requirements": meta["requirements"],
            "seed": 42,
        }

    import datetime
    registry[full_id]["status"] = "trained"
    registry[full_id]["checkpoint_path"] = checkpoint_path
    registry[full_id]["trained_at"] = datetime.datetime.now().isoformat()
    registry[full_id]["metrics"] = {
        "val_mae": round(val_metrics.get("mae", 0.0), 4),
        "val_rmse": round(val_metrics.get("rmse", 0.0), 4),
        "val_r2": round(val_metrics.get("r2", 0.0), 4),
        "test_mae": round(test_metrics.get("mae", 0.0), 4),
        "test_rmse": round(test_metrics.get("rmse", 0.0), 4),
        "test_r2": round(test_metrics.get("r2", 0.0), 4),
    }
    if training_log:
        registry[full_id]["training_log"] = training_log

    save_registry(registry)


def get_best_model_for_target(target_property: str) -> Optional[Dict[str, Any]]:
    """Retrieve the best-performing trained model (highest test/val R2 score) for target."""
    registry = load_registry()
    candidates = [
        v for v in registry.values()
        if v.get("target_property") == target_property
        and v.get("status") == "trained"
        and v.get("metrics", {}).get("test_r2") is not None
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda x: x["metrics"]["test_r2"], reverse=True)
    return candidates[0]
