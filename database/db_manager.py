"""CrystalMind AI - Database schema, connection management and data access layer."""

import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

DB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crystalmind.db")


def get_connection() -> sqlite3.Connection:
    """Get SQLite connection with Row row_factory for dict-like access."""
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialize database tables with professional crystal/materials schema."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.executescript(
        """
        CREATE TABLE IF NOT EXISTS materials (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            material_id TEXT UNIQUE NOT NULL,
            formula TEXT NOT NULL,
            crystal_system TEXT,
            space_group_symbol TEXT,
            space_group_number INTEGER,
            lattice_a REAL,
            lattice_b REAL,
            lattice_c REAL,
            lattice_alpha REAL,
            lattice_beta REAL,
            lattice_gamma REAL,
            volume REAL,
            density REAL,
            nsites INTEGER,
            elements_json TEXT,
            cif_data TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            architecture TEXT NOT NULL,
            target_property TEXT NOT NULL,
            mae REAL,
            rmse REAL,
            r2_score REAL,
            status TEXT DEFAULT 'ready',
            trained_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id TEXT UNIQUE NOT NULL,
            material_id TEXT,
            formula TEXT NOT NULL,
            property_name TEXT NOT NULL,
            predicted_value REAL NOT NULL,
            unit TEXT NOT NULL,
            confidence_score REAL,
            model_id TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    conn.commit()
    conn.close()


def get_stats() -> Dict[str, Any]:
    """Retrieve operational statistics without fabrication or fake metrics."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) AS total_materials FROM materials")
    total_materials = cursor.fetchone()["total_materials"]

    cursor.execute("SELECT COUNT(*) AS total_models FROM models")
    total_models = cursor.fetchone()["total_models"]

    cursor.execute("SELECT COUNT(*) AS total_predictions FROM predictions")
    total_predictions = cursor.fetchone()["total_predictions"]

    cursor.execute(
        """
        SELECT name, target_property, r2_score, mae 
        FROM models 
        WHERE r2_score IS NOT NULL 
        ORDER BY r2_score DESC LIMIT 1
        """
    )
    best_model_row = cursor.fetchone()
    best_model = dict(best_model_row) if best_model_row else None

    conn.close()

    return {
        "total_materials": total_materials,
        "total_models": total_models,
        "total_predictions": total_predictions,
        "best_model": best_model,
    }


def get_recent_predictions(limit: int = 5) -> List[Dict[str, Any]]:
    """Retrieve recent real predictions."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT prediction_id, formula, property_name, predicted_value, unit, confidence_score, model_id, timestamp
        FROM predictions
        ORDER BY timestamp DESC
        LIMIT ?
        """,
        (limit,),
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_all_models() -> List[Dict[str, Any]]:
    """Get all registered models and benchmark metrics."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM models ORDER BY r2_score DESC")
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_all_materials(limit: int = 100) -> List[Dict[str, Any]]:
    """Get materials list."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM materials ORDER BY id DESC LIMIT ?", (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]
