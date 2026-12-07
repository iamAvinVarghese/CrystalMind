"""CrystalMind AI - Constants, Units, and Metadata Specification for Crystallography & DFT Datasets.

Strict adherence to data provenance, source tracking, and non-fabricated scientific fields.
"""

from typing import Dict, Any

# Primary Dataset Identifiers
DATASET_NAME = "JARVIS-DFT 3D"
DATASET_PROVIDER = "National Institute of Standards and Technology (NIST)"
DATASET_SOURCE_URL = "https://jarvis.nist.gov/jarvisdft"
DATASET_DOI = "https://doi.org/10.1016/j.commatsci.2025.114063"

# Standardized Target Property Definitions and Units
PROPERTY_METADATA: Dict[str, Dict[str, Any]] = {
    "band_gap": {
        "raw_field": "optb88vdw_bandgap",
        "alt_field": "mbj_bandgap",
        "display_name": "Band Gap (OptB88vdW)",
        "unit": "eV",
        "description": "Kohn-Sham fundamental electronic band gap computed using the OptB88vdW functional.",
        "scientific_symbol": "E_g",
    },
    "formation_energy_peratom": {
        "raw_field": "formation_energy_peratom",
        "alt_field": None,
        "display_name": "Formation Energy per Atom",
        "unit": "eV/atom",
        "description": "Calculated formation energy per atom relative to elemental reference states.",
        "scientific_symbol": "ΔE_f",
    },
    "energy_above_hull": {
        "raw_field": "ehull",
        "alt_field": None,
        "display_name": "Energy Above Convex Hull",
        "unit": "eV/atom",
        "description": "Thermodynamic stability metric measured relative to the convex hull decomposition threshold.",
        "scientific_symbol": "E_hull",
    },
    "bulk_modulus": {
        "raw_field": "bulk_modulus_kv",
        "alt_field": None,
        "display_name": "Bulk Modulus (Voigt-Reuss-Hill)",
        "unit": "GPa",
        "description": "Measure of material resistance to uniform isotropic compression from elastic tensor analysis.",
        "scientific_symbol": "K_VRH",
    },
    "shear_modulus": {
        "raw_field": "shear_modulus_gv",
        "alt_field": None,
        "display_name": "Shear Modulus (Voigt-Reuss-Hill)",
        "unit": "GPa",
        "description": "Measure of material resistance to shear deformation from elastic tensor calculations.",
        "scientific_symbol": "G_VRH",
    },
}

# Supported Raw Dataset Statuses
STATUS_NOT_DOWNLOADED = "Not downloaded"
STATUS_DOWNLOADING = "Downloading"
STATUS_AVAILABLE = "Available"
STATUS_PROCESSED = "Processed"
STATUS_ERROR = "Error"
