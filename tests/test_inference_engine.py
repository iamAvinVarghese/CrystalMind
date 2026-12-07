"""Comprehensive tests for Inference Engine, Uncertainty Estimation, and Audit Persistence."""

import unittest
import sqlite3
from pymatgen.io.cif import CifParser
from services.inference_service import run_crystal_inference, get_best_model_by_validation
from models.targets_config import EXTENDED_TARGETS


class TestInferenceAndUncertainty(unittest.TestCase):
    def setUp(self):
        conn = sqlite3.connect("database/crystalmind.db")
        cur = conn.cursor()
        cur.execute("SELECT cif_data FROM materials WHERE cif_data IS NOT NULL LIMIT 1")
        row = cur.fetchone()
        conn.close()

        self.assertIsNotNone(row)
        parser = CifParser.from_str(row[0])
        self.structure = parser.parse_structures(primitive=False)[0]

    def test_validation_model_selection(self):
        for target_key in EXTENDED_TARGETS.keys():
            best = get_best_model_by_validation(target_key)
            if best:
                self.assertIn("val_mae", best["metrics"])
                self.assertIsNotNone(best["metrics"]["val_mae"])

    def test_inference_with_uncertainty(self):
        targets_to_test = ["formation_energy", "band_gap", "bulk_modulus"]
        for target in targets_to_test:
            res = run_crystal_inference(
                structure=self.structure,
                target_property=target,
                model_key="auto",
                material_id="TEST-VSE2",
            )
            self.assertIsNotNone(res["predicted_value"])
            self.assertIsNotNone(res["uncertainty_estimate"])
            self.assertIn("1σ", res["uncertainty_method"])
            self.assertGreater(res["inference_time_ms"], 0.0)
            self.assertIn("prediction_id", res)

    def test_sqlite_persistence(self):
        res = run_crystal_inference(
            structure=self.structure,
            target_property="formation_energy",
            model_key="auto",
            material_id="TEST-AUDIT",
        )
        conn = sqlite3.connect("database/crystalmind.db")
        cur = conn.cursor()
        cur.execute("SELECT * FROM predictions WHERE prediction_id = ?", (res["prediction_id"],))
        row = cur.fetchone()
        conn.close()

        self.assertIsNotNone(row, "Inference record must be persisted to SQLite")


if __name__ == "__main__":
    unittest.main()
