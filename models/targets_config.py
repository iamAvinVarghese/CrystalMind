"""Extended Target Properties and Unit Specifications.

Supports:
1. Band gap (eV)
2. Formation energy per atom (eV/atom)
3. Energy above hull (eV/atom)
4. Bulk modulus (GPa)
5. Shear modulus (GPa)
"""

from typing import Dict, Any

EXTENDED_TARGETS: Dict[str, Dict[str, Any]] = {
    "formation_energy": {
        "column": "formation_energy_ev_atom",
        "raw_field": "formation_energy_peratom",
        "name": "Formation Energy per Atom",
        "unit": "eV/atom",
        "symbol": "ΔE_f",
        "description": "Calculated formation energy per atom relative to elemental standard states.",
    },
    "band_gap": {
        "column": "band_gap_ev",
        "raw_field": "optb88vdw_bandgap",
        "name": "Band Gap (OptB88vdW)",
        "unit": "eV",
        "symbol": "E_g",
        "description": "Kohn-Sham fundamental electronic band gap.",
    },
    "energy_above_hull": {
        "column": "energy_above_hull_ev_atom",
        "raw_field": "ehull",
        "name": "Energy Above Hull",
        "unit": "eV/atom",
        "symbol": "E_hull",
        "description": "Thermodynamic stability threshold above the convex decomposition hull.",
    },
    "bulk_modulus": {
        "column": "bulk_modulus_gpa",
        "raw_field": "bulk_modulus_kv",
        "name": "Bulk Modulus (Voigt-Reuss-Hill)",
        "unit": "GPa",
        "symbol": "K_VRH",
        "description": "Resistance to uniform volumetric compression under hydrostatic pressure.",
    },
    "shear_modulus": {
        "column": "shear_modulus_gpa",
        "raw_field": "shear_modulus_gv",
        "name": "Shear Modulus (Voigt-Reuss-Hill)",
        "unit": "GPa",
        "symbol": "G_VRH",
        "description": "Resistance to plastic or elastic shear deformation.",
    },
}
