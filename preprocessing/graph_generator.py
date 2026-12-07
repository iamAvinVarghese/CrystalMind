"""Crystal Graph Generation and Periodic Boundary Condition Neighbor Analysis.

Extracts:
- Chemical formula, species, atomic numbers, coordinates (Cartesian & Fractional).
- Lattice parameters (a, b, c, alpha, beta, gamma), unit cell volume, space group.
- Periodic boundary neighbor lists with radial cutoffs or max neighbor counts.
- Atomic node feature embeddings (electronegativity, atomic radius, group, period, valence).
- Edge geometric features (interatomic distances, Gaussian radial basis expansions, displacement vectors).
"""

import math
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import torch
from pymatgen.core import Structure, Element
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer


# Periodic Table standard elemental property lookup for informative node embeddings
ELEMENTAL_DATA = {
    el: {
        "z": Element(el).Z,
        "atomic_mass": float(Element(el).atomic_mass),
        "atomic_radius": float(Element(el).atomic_radius or 1.5),
        "electronegativity": float(Element(el).X if Element(el).X is not None else 1.8),
        "group": int(Element(el).group),
        "row": int(Element(el).row),
        "valence": int(Element(el).common_oxidation_states[0] if Element(el).common_oxidation_states else 0),
    }
    for el in [
        "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
        "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
        "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
        "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
        "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
        "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
        "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
        "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
        "Pa", "U", "Np", "Pu"
    ]
}


def gaussian_rbf(distances: np.ndarray, dmin: float = 0.0, dmax: float = 8.0, step: float = 0.2, var: Optional[float] = None) -> np.ndarray:
    """Expand 1D interatomic distances into Gaussian Radial Basis Function (RBF) vector."""
    filter_centers = np.arange(dmin, dmax + step, step)
    if var is None:
        var = step
    # distances shape: (N,), centers shape: (K,) -> (N, K)
    diff = distances[:, np.newaxis] - filter_centers[np.newaxis, :]
    return np.exp(-(diff ** 2) / (2 * (var ** 2)))


class CrystalGraphGenerator:
    """Extracts crystal parameters and constructs periodic graphs."""

    def __init__(self, cutoff_radius: float = 5.0, max_neighbors: int = 12):
        self.cutoff_radius = cutoff_radius
        self.max_neighbors = max_neighbors

    def extract_structure_info(self, structure: Structure) -> Dict[str, Any]:
        """Extract comprehensive crystallographic properties using Pymatgen."""
        lattice = structure.lattice
        a, b, c = lattice.a, lattice.b, lattice.c
        alpha, beta, gamma = lattice.alpha, lattice.beta, lattice.gamma

        # Space group determination with tolerance
        try:
            sga = SpacegroupAnalyzer(structure, symprec=0.1)
            spg_symbol = sga.get_space_group_symbol()
            spg_number = sga.get_space_group_number()
            crystal_system = sga.get_crystal_system().capitalize()
        except Exception:
            spg_symbol = "P 1"
            spg_number = 1
            crystal_system = "Unknown"

        species_list = [str(site.specie.symbol) for site in structure]
        atomic_numbers = [site.specie.Z for site in structure]
        cart_coords = structure.cart_coords
        frac_coords = structure.frac_coords

        return {
            "formula": structure.composition.reduced_formula,
            "formula_pretty": structure.composition.formula,
            "num_atoms": len(structure),
            "elements": sorted(list(set(species_list))),
            "species": species_list,
            "atomic_numbers": atomic_numbers,
            "cart_coords": cart_coords.tolist(),
            "frac_coords": frac_coords.tolist(),
            "lattice_parameters": {
                "a": round(float(a), 4),
                "b": round(float(b), 4),
                "c": round(float(c), 4),
                "alpha": round(float(alpha), 2),
                "beta": round(float(beta), 2),
                "gamma": round(float(gamma), 2),
            },
            "volume": round(float(structure.volume), 4),
            "density": round(float(structure.density), 4),
            "space_group_symbol": spg_symbol,
            "space_group_number": spg_number,
            "crystal_system": crystal_system,
            "lattice_matrix": lattice.matrix.tolist(),
        }

    def build_graph(self, structure: Structure) -> Dict[str, Any]:
        """
        Construct crystal graph under Periodic Boundary Conditions (PBC).
        Identifies neighboring atoms within `cutoff_radius`, up to `max_neighbors`.
        """
        struct_info = self.extract_structure_info(structure)
        num_atoms = len(structure)

        # 1. Node Features (Atomic Information)
        node_features = []
        for site in structure:
            el = site.specie.symbol
            data = ELEMENTAL_DATA.get(el, {
                "z": site.specie.Z,
                "atomic_mass": float(site.specie.atomic_mass),
                "atomic_radius": 1.5,
                "electronegativity": 1.8,
                "group": 1,
                "row": 1,
                "valence": 0,
            })
            # 8-dimensional normalized physical atom feature vector
            feat = [
                float(data["z"]) / 100.0,
                float(data["atomic_mass"]) / 250.0,
                float(data["atomic_radius"]) / 3.0,
                float(data["electronegativity"]) / 4.0,
                float(data["group"]) / 18.0,
                float(data["row"]) / 7.0,
                float(data["valence"]) / 8.0,
                float(site.specie.Z),  # raw atomic number for embedding lookups
            ]
            node_features.append(feat)

        node_features_tensor = torch.tensor(node_features, dtype=torch.float32)

        # 2. Periodic Boundary Condition Neighbors
        # structure.get_all_neighbors returns list of PeriodicNeighbor for each site
        all_nbrs = structure.get_all_neighbors(r=self.cutoff_radius, include_index=True)

        edge_src = []
        edge_dst = []
        edge_distances = []
        edge_vectors = []

        for i, nbr_list in enumerate(all_nbrs):
            # Sort neighbors by distance
            nbr_list.sort(key=lambda n: n.nn_distance)
            selected_nbrs = nbr_list[: self.max_neighbors]

            for nbr in selected_nbrs:
                j = nbr.index
                d = float(nbr.nn_distance)
                vec = (nbr.coords - structure[i].coords).tolist()

                edge_src.append(i)
                edge_dst.append(j)
                edge_distances.append(d)
                edge_vectors.append(vec)

        # Edge distance array and RBF expansion
        if len(edge_distances) > 0:
            edge_dist_arr = np.array(edge_distances, dtype=np.float32)
            edge_rbf = gaussian_rbf(edge_dist_arr, dmin=0.0, dmax=self.cutoff_radius, step=0.2)
            edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
            edge_attr = torch.tensor(edge_rbf, dtype=torch.float32)
            edge_dist_tensor = torch.tensor(edge_dist_arr, dtype=torch.float32)
            edge_vec_tensor = torch.tensor(edge_vectors, dtype=torch.float32)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, int(self.cutoff_radius / 0.2) + 1), dtype=torch.float32)
            edge_dist_tensor = torch.empty((0,), dtype=torch.float32)
            edge_vec_tensor = torch.empty((0, 3), dtype=torch.float32)

        return {
            "structure_info": struct_info,
            "num_nodes": num_atoms,
            "num_edges": len(edge_distances),
            "edge_index": edge_index,
            "node_features": node_features_tensor,
            "edge_attr": edge_attr,
            "edge_distances": edge_dist_tensor,
            "edge_vectors": edge_vec_tensor,
            "cutoff_radius": self.cutoff_radius,
            "max_neighbors": self.max_neighbors,
        }
