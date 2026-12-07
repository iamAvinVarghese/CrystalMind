"""Comprehensive test suite for all 10 trained models and inference engine."""

import unittest
import sqlite3
from pymatgen.io.cif import CifParser
from models.registry import load_registry, get_best_model_for_target
from services.inference_service import predict_material_property


class TestTenModelsInference(unittest.TestCase):
    def setUp(self):
        conn = sqlite3.connect("database/crystalmind.db")
        cur = conn.cursor()
        cur.execute("SELECT cif_data FROM materials WHERE cif_data IS NOT NULL LIMIT 1")
        row = cur.fetchone()
        conn.close()

        self.assertIsNotNone(row)
        parser = CifParser.from_str(row[0])
        self.structure = parser.parse_structures(primitive=False)[0]

    def test_registry_loaded(self):
        reg = load_registry()
        self.assertGreaterEqual(len(reg), 20)  # 10 models x 2 targets

    def test_traditional_models_inference(self):
        trad_keys = ["linear_regression", "random_forest", "xgboost", "svr"]
        for mkey in trad_keys:
            res = predict_material_property(
                structure=self.structure,
                target_property="formation_energy",
                model_key=mkey,
            )
            self.assertIsNotNone(res["predicted_value"])
            self.assertEqual(res["unit"], "eV/atom")
            self.assertGreater(res["confidence_score"], 0.0)

    def test_deep_gnn_models_inference(self):
        gnn_keys = ["cgcnn", "alignn", "megnet", "schnet", "m3gnet", "gat"]
        for gkey in gnn_keys:
            res = predict_material_property(
                structure=self.structure,
                target_property="formation_energy",
                model_key=gkey,
            )
            self.assertIsNotNone(res["predicted_value"])
            self.assertEqual(res["unit"], "eV/atom")

    def test_auto_best_model_selection(self):
        res = predict_material_property(
            structure=self.structure,
            target_property="formation_energy",
            model_key="auto",
        )
        self.assertIsNotNone(res["predicted_value"])
        self.assertIn("model_name", res)


if __name__ == "__main__":
    unittest.main()
