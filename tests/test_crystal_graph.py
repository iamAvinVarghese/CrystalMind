"""Unit tests for CrystalGraphGenerator, GNN Adapters, and 3D Visualizer."""

import unittest
import sqlite3
from pymatgen.io.cif import CifParser
from preprocessing.graph_generator import CrystalGraphGenerator
from preprocessing.adapters import GNNGraphAdapters
from visualization.viewer_3d import create_3d_crystal_figure


class TestCrystalGraphAndAdapters(unittest.TestCase):
    def setUp(self):
        conn = sqlite3.connect("database/crystalmind.db")
        cur = conn.cursor()
        cur.execute("SELECT cif_data FROM materials WHERE cif_data IS NOT NULL LIMIT 1")
        row = cur.fetchone()
        conn.close()

        self.assertIsNotNone(row, "Requires at least one CIF record in database")
        cif_str = row[0]
        parser = CifParser.from_str(cif_str)
        self.structure = parser.parse_structures(primitive=False)[0]

    def test_graph_generation(self):
        generator = CrystalGraphGenerator(cutoff_radius=5.0, max_neighbors=12)
        graph_data = generator.build_graph(self.structure)

        self.assertEqual(graph_data["num_nodes"], len(self.structure))
        self.assertGreater(graph_data["num_edges"], 0)
        self.assertEqual(graph_data["edge_index"].shape[0], 2)
        self.assertEqual(graph_data["node_features"].shape[0], len(self.structure))
        self.assertEqual(graph_data["node_features"].shape[1], 8)
        self.assertIn("formula", graph_data["structure_info"])

    def test_gnn_adapters(self):
        generator = CrystalGraphGenerator(cutoff_radius=5.0, max_neighbors=12)
        graph_data = generator.build_graph(self.structure)

        # CGCNN
        cgcnn = GNNGraphAdapters.to_cgcnn(graph_data)
        self.assertEqual(cgcnn["architecture"], "CGCNN")
        self.assertEqual(cgcnn["atom_fea"].shape[0], len(self.structure))
        self.assertEqual(cgcnn["nbr_fea"].shape[0], len(self.structure))

        # ALIGNN
        alignn = GNNGraphAdapters.to_alignn(graph_data)
        self.assertEqual(alignn["architecture"], "ALIGNN")
        self.assertIn("atom_graph", alignn)
        self.assertIn("line_graph", alignn)

        # MEGNet
        megnet = GNNGraphAdapters.to_megnet(graph_data)
        self.assertEqual(megnet["architecture"], "MEGNet")
        self.assertEqual(megnet["state_features"].shape[0], 3)

        # SchNet
        schnet = GNNGraphAdapters.to_schnet(graph_data)
        self.assertEqual(schnet["architecture"], "SchNet")
        self.assertEqual(schnet["z"].shape[0], len(self.structure))
        self.assertEqual(schnet["pos"].shape[0], len(self.structure))

        # M3GNet
        m3gnet = GNNGraphAdapters.to_m3gnet(graph_data)
        self.assertEqual(m3gnet["architecture"], "M3GNet")
        self.assertEqual(m3gnet["lattice_matrix"].shape, (3, 3))

        # GAT
        gat = GNNGraphAdapters.to_gat(graph_data)
        self.assertEqual(gat["architecture"], "GAT")
        self.assertEqual(gat["num_nodes"], len(self.structure))

    def test_3d_figure_creation(self):
        generator = CrystalGraphGenerator(cutoff_radius=5.0, max_neighbors=12)
        graph_data = generator.build_graph(self.structure)
        fig = create_3d_crystal_figure(self.structure, graph_data=graph_data)
        self.assertIsNotNone(fig)
        self.assertGreater(len(fig.data), 0)


if __name__ == "__main__":
    unittest.main()
