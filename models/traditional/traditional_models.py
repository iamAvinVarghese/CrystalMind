"""Traditional Machine Learning Model Implementations.

Models:
1. Linear Regression (Ridge L2 regularized to prevent collinearity issues)
2. Random Forest Regressor
3. XGBoost Regressor
4. Support Vector Regression (SVR with RBF kernel and standard scaler)

Contains model definitions, serialization, training, evaluation, and inference functions.
"""

import os
import joblib
from typing import Dict, Any, Tuple
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
import xgboost as xgb


def build_traditional_model(model_key: str, random_state: int = 42) -> Pipeline:
    """Instantiate Scikit-learn or XGBoost model with optimized hyperparameters."""
    if model_key == "linear_regression":
        reg = Ridge(alpha=0.5, random_state=random_state)
    elif model_key == "random_forest":
        reg = RandomForestRegressor(
            n_estimators=300,
            max_depth=20,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features="sqrt",
            n_jobs=-1,
            random_state=random_state,
        )
    elif model_key == "xgboost":
        reg = xgb.XGBRegressor(
            n_estimators=250,
            max_depth=7,
            learning_rate=0.04,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=-1,
        )
    elif model_key == "svr":
        reg = SVR(C=25.0, epsilon=0.02, kernel="rbf", gamma="scale")
    else:
        raise ValueError(f"Unknown traditional model key: {model_key}")

    # Wrap in standard scaler pipeline for numeric stability
    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", reg),
    ])


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate standard regression metrics: MAE, RMSE, and R2."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "rmse": rmse, "r2": r2}


def train_traditional_model(
    model_key: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    checkpoint_path: str,
    random_state: int = 42,
) -> Tuple[Pipeline, Dict[str, float], Dict[str, float]]:
    """Train traditional model, evaluate on val/test, and serialize checkpoint."""
    model = build_traditional_model(model_key, random_state=random_state)
    model.fit(X_train, y_train)

    val_preds = model.predict(X_val)
    val_metrics = evaluate_predictions(y_val, val_preds)

    test_preds = model.predict(X_test)
    test_metrics = evaluate_predictions(y_test, test_preds)

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    joblib.dump(model, checkpoint_path)

    return model, val_metrics, test_metrics


def predict_traditional(model_path: str, X: np.ndarray) -> np.ndarray:
    """Load model pipeline from disk and predict target property."""
    model = joblib.load(model_path)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    return model.predict(X)
