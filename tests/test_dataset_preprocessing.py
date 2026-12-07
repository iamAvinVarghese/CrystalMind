"""Comprehensive tests for CrystalMind AI dataset loading and preprocessing."""

import unittest
import os
import pandas as pd
from jarvis.core.atoms import Atoms
from preprocessing.pipeline import validate_structure, clean_numeric, process_raw_records
from preprocessing.cif_parser import atoms_to_cif_string, parse_cif_text_to_atoms
from services.data_service import get_dataset_status, load_raw_dataset


class TestDatasetAndPreprocessing(unittest.TestCase):
    def test_clean_numeric(self):
        self.assertEqual(clean_numeric("12.34"), 12.34)
        self.assertEqual(clean_numeric(5), 5.0)
        self.assertIsNone(clean_numeric("na"))
        self.assertIsNone(clean_numeric("NaN"))
        self.assertIsNone(clean_numeric(""))
        self.assertIsNone(clean_numeric(None))

    def test_structure_validation_and_cif(self):
        # Create a simple cubic Silicon unit cell
        lattice = [[5.43, 0, 0], [0, 5.43, 0], [0, 0, 5.43]]
        frac_coords = [[0, 0, 0], [0.5, 0.5, 0]]
        elements = ["Si", "Si"]
        atoms = Atoms(lattice_mat=lattice, coords=frac_coords, elements=elements, cartesian=False)
        atoms_dict = atoms.to_dict()

        is_valid, atoms_obj, err = validate_structure(atoms_dict)
        self.assertTrue(is_valid)
        self.assertIsNotNone(atoms_obj)
        self.assertIsNone(err)

        # Test CIF formatting
        cif_str = atoms_to_cif_string(atoms_obj, with_spg_info=False)
        self.assertIn("_cell_length_a", cif_str)
        self.assertIn("Si", cif_str)

        # Test CIF parsing back
        parsed_atoms, p_err = parse_cif_text_to_atoms(cif_str)
        self.assertIsNone(p_err)
        self.assertIsNotNone(parsed_atoms)
        self.assertEqual(parsed_atoms.num_atoms, 2)

    def test_status_retrieval(self):
        status = get_dataset_status()
        self.assertIn("status", status)
        self.assertIn("raw_size_mb", status)

    def test_sample_preprocessing(self):
        raw_data, err = load_raw_dataset(max_records=50)
        self.assertIsNone(err)
        self.assertGreater(len(raw_data), 0)

        df, stats = process_raw_records(raw_data, generate_cif=False)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), len(raw_data))
        self.assertIn("material_id", df.columns)
        self.assertIn("band_gap_ev", df.columns)
        self.assertIn("formation_energy_ev_atom", df.columns)


if __name__ == "__main__":
    unittest.main()
