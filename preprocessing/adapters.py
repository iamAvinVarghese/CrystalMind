"""Multi-Architecture GNN Graph Preprocessing Adapters.

Converts standardized CrystalGraph dictionary into architecture-specific representations:
- CGCNN (Crystal Graph Convolutional Neural Networks): Atom features, edge bond distances expanded in RBF, neighbor indices.
- ALIGNN (Atomistic Line Graph Neural Network): Atom graph + Line graph of triplet bond angles.
- MEGNet (MatErials Graph Network): Node features, bond features, state/global features (volume, density).
- SchNet: Continuous filter convolutions with Cartesian positions and atomic numbers Z.
- M3GNet: Many-body graph with 3-body angles and cutoff envelopes.
- GAT (Graph Attention Network): Node feature matrix, PyTorch Geometric standard edge_index, edge attributes.
"""

from typing import Dict, Any
import torch
import numpy as np


class GNNGraphAdapters:
    """Multi-Architecture graph adapters for solid-state crystal GNN models."""

    @staticmethod
    def to_cgcnn(graph_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Adapter for CGCNN (Xie & Grossman, 2018).
        Requires:
        - atom_fea: Tensor of shape (N, atom_dim)
        - nbr_fea: Tensor of shape (N, M, nbr_dim) expanded in RBF
        - nbr_fea_idx: LongTensor of shape (N, M)
        """
        num_nodes = graph_data["num_nodes"]
        max_nbr = graph_data["max_neighbors"]
        edge_index = graph_data["edge_index"].numpy()
        edge_attr = graph_data["edge_attr"].numpy()
        rbf_dim = edge_attr.shape[1] if edge_attr.shape[0] > 0 else 26

        nbr_fea = np.zeros((num_nodes, max_nbr, rbf_dim), dtype=np.float32)
        nbr_fea_idx = np.zeros((num_nodes, max_nbr), dtype=np.int64)

        counts = [0] * num_nodes
        if edge_index.shape[1] > 0:
            for k in range(edge_index.shape[1]):
                src = edge_index[0, k]
                dst = edge_index[1, k]
                if counts[src] < max_nbr:
                    nbr_fea[src, counts[src]] = edge_attr[k]
                    nbr_fea_idx[src, counts[src]] = dst
                    counts[src] += 1

        return {
            "architecture": "CGCNN",
            "atom_fea": graph_data["node_features"],
            "nbr_fea": torch.tensor(nbr_fea, dtype=torch.float32),
            "nbr_fea_idx": torch.tensor(nbr_fea_idx, dtype=torch.long),
            "num_atoms": num_nodes,
        }

    @staticmethod
    def to_alignn(graph_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Adapter for ALIGNN (Choudhary & DeCost, 2021).
        Builds atom graph (A) and line graph of bonds (L) with bond angles.
        """
        edge_index = graph_data["edge_index"]
        edge_vectors = graph_data["edge_vectors"]
        num_edges = edge_index.shape[1]

        # Line graph edges connect directed bonds sharing an atom (i -> j and j -> k)
        line_edge_src = []
        line_edge_dst = []
        bond_angles = []

        if num_edges > 0 and num_edges <= 1200:  # Bound for performance on large supercells
            for e1 in range(num_edges):
                dst1 = edge_index[1, e1].item()
                v1 = edge_vectors[e1].numpy()
                norm1 = np.linalg.norm(v1)

                for e2 in range(num_edges):
                    if e1 != e2 and edge_index[0, e2].item() == dst1:
                        v2 = edge_vectors[e2].numpy()
                        norm2 = np.linalg.norm(v2)
                        if norm1 > 1e-4 and norm2 > 1e-4:
                            cos_theta = np.clip(np.dot(v1, v2) / (norm1 * norm2), -1.0, 1.0)
                            theta = np.arccos(cos_theta)
                            line_edge_src.append(e1)
                            line_edge_dst.append(e2)
                            bond_angles.append(float(theta))

        return {
            "architecture": "ALIGNN",
            "atom_graph": {
                "x": graph_data["node_features"],
                "edge_index": graph_data["edge_index"],
                "edge_attr": graph_data["edge_attr"],
            },
            "line_graph": {
                "num_bonds": num_edges,
                "line_edge_index": torch.tensor([line_edge_src, line_edge_dst], dtype=torch.long)
                if line_edge_src
                else torch.empty((2, 0), dtype=torch.long),
                "bond_angles": torch.tensor(bond_angles, dtype=torch.float32),
            },
        }

    @staticmethod
    def to_megnet(graph_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Adapter for MEGNet (Chen et al., 2019).
        Requires atom features, bond features, state/global features (volume, density).
        """
        info = graph_data["structure_info"]
        state_features = torch.tensor(
            [info["volume"] / 100.0, info["density"] / 10.0, info["num_atoms"] / 50.0],
            dtype=torch.float32,
        )

        return {
            "architecture": "MEGNet",
            "node_features": graph_data["node_features"],
            "edge_features": graph_data["edge_attr"],
            "edge_index": graph_data["edge_index"],
            "state_features": state_features,
        }

    @staticmethod
    def to_schnet(graph_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Adapter for SchNet (Schütt et al., 2018).
        Requires continuous Cartesian positions `pos`, atomic numbers `z`, and distances.
        """
        info = graph_data["structure_info"]
        return {
            "architecture": "SchNet",
            "z": torch.tensor(info["atomic_numbers"], dtype=torch.long),
            "pos": torch.tensor(info["cart_coords"], dtype=torch.float32),
            "edge_index": graph_data["edge_index"],
            "edge_distances": graph_data["edge_distances"],
        }

    @staticmethod
    def to_m3gnet(graph_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Adapter for M3GNet (Chen & Ong, 2022).
        Requires many-body representation with smooth polynomial cutoff envelope.
        """
        d = graph_data["edge_distances"].numpy()
        rc = graph_data["cutoff_radius"]
        # Smooth polynomial envelope function (1 - 6*(d/rc)^5 + 15*(d/rc)^4 - 10*(d/rc)^3)
        s = np.clip(d / rc, 0.0, 1.0)
        envelope = 1.0 - 6.0 * (s**5) + 15.0 * (s**4) - 10.0 * (s**3)

        return {
            "architecture": "M3GNet",
            "node_features": graph_data["node_features"],
            "edge_index": graph_data["edge_index"],
            "edge_attr": graph_data["edge_attr"],
            "cutoff_envelope": torch.tensor(envelope, dtype=torch.float32),
            "lattice_matrix": torch.tensor(graph_data["structure_info"]["lattice_matrix"], dtype=torch.float32),
        }

    @staticmethod
    def to_gat(graph_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Adapter for standard Graph Attention Network (GAT / PyTorch Geometric Data).
        """
        return {
            "architecture": "GAT",
            "x": graph_data["node_features"],
            "edge_index": graph_data["edge_index"],
            "edge_attr": graph_data["edge_attr"],
            "num_nodes": graph_data["num_nodes"],
            "num_edges": graph_data["num_edges"],
        }
