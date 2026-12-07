"""Crystal Structure and Compositional Featurizer.

Generates physical, chemical, and crystallographic numerical descriptors using Pymatgen
for traditional machine learning models (Linear Regression, Random Forest, XGBoost, SVR).

Descriptors extracted:
1. Compositional Statistics:
   - Mean, std, min, max of atomic number Z
   - Mean, std, min, max of atomic mass
   - Mean, std, min, max of Pauling electronegativity
   - Mean, std, min, max of atomic radius
   - Mean, std of valence electron count
2. Structural / Lattice Descriptors:
   - Lattice parameters a, b, c
   - Lattice angles alpha, beta, gamma
   - Unit cell volume
   - Density (g/cm³)
   - Packing fraction / volume per atom
   - Space group number
"""

from typing import Dict, Any, List
import numpy as np
from pymatgen.core import Structure, Element
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer


FEATURE_NAMES = [
    # Atomic numbers
    "z_mean", "z_std", "z_min", "z_max",
    # Atomic mass
    "mass_mean", "mass_std", "mass_min", "mass_max",
    # Electronegativity
    "en_mean", "en_std", "en_min", "en_max",
    # Atomic radius
    "rad_mean", "rad_std", "rad_min", "rad_max",
    # Valence
    "valence_mean", "valence_std",
    # Unit cell geometry
    "lattice_a", "lattice_b", "lattice_c",
    "lattice_alpha", "lattice_beta", "lattice_gamma",
    "volume", "density", "volume_per_atom",
    "space_group_number", "num_atoms", "num_elements",
]


def featurize_structure(structure: Structure) -> np.ndarray:
    """Featurize single Pymatgen Structure into fixed-dimension 1D numpy array."""
    elements = [site.specie for site in structure]
    n_atoms = len(structure)

    # 1. Atomic Numbers
    z_vals = np.array([el.Z for el in elements], dtype=np.float64)
    # 2. Atomic Mass
    mass_vals = np.array([float(el.atomic_mass) for el in elements], dtype=np.float64)
    # 3. Electronegativity
    en_vals = np.array([float(el.X if el.X is not None else 1.8) for el in elements], dtype=np.float64)
    # 4. Atomic Radius
    rad_vals = np.array([float(el.atomic_radius or 1.5) for el in elements], dtype=np.float64)
    # 5. Valence
    val_vals = np.array([
        float(el.common_oxidation_states[0] if el.common_oxidation_states else 0)
        for el in elements
    ], dtype=np.float64)

    # Lattice
    lat = structure.lattice
    a, b, c = float(lat.a), float(lat.b), float(lat.c)
    alpha, beta, gamma = float(lat.alpha), float(lat.beta), float(lat.gamma)
    vol = float(structure.volume)
    dens = float(structure.density)
    vol_per_atom = vol / max(1, n_atoms)

    # Symmetry
    try:
        sga = SpacegroupAnalyzer(structure, symprec=0.1)
        spg_num = float(sga.get_space_group_number())
    except Exception:
        spg_num = 1.0

    n_elem = float(len(set(structure.symbol_set)))

    feats = [
        # Z stats
        np.mean(z_vals), np.std(z_vals), np.min(z_vals), np.max(z_vals),
        # Mass stats
        np.mean(mass_vals), np.std(mass_vals), np.min(mass_vals), np.max(mass_vals),
        # EN stats
        np.mean(en_vals), np.std(en_vals), np.min(en_vals), np.max(en_vals),
        # Rad stats
        np.mean(rad_vals), np.std(rad_vals), np.min(rad_vals), np.max(rad_vals),
        # Valence stats
        np.mean(val_vals), np.std(val_vals),
        # Geometry
        a, b, c, alpha, beta, gamma,
        vol, dens, vol_per_atom,
        spg_num, float(n_atoms), n_elem,
    ]

    return np.array(feats, dtype=np.float32)
