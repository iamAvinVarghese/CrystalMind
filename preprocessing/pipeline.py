"""CrystalMind AI - Preprocessing, Deduplication, and Normalization Pipeline.

Strict Requirements:
1. Extract material ID (jid), chemical formula, atomic structure, and target properties.
2. Support CIF structure files and format conversions.
3. Validate missing or corrupted structures.
4. Handle missing property values cleanly without synthetic fabrication.
5. Deduplicate records strictly without assuming formula uniquely identifies a crystal (use material_id / structure similarity).
6. Standardize property units.
7. Save processed data in data/processed/.
"""

import os
import json
import logging
from typing import Dict, Any, List, Optional, Tuple, Callable
import pandas as pd
import numpy as np

from jarvis.core.atoms import Atoms
from preprocessing.constants import (
    PROPERTY_METADATA,
    DATASET_NAME,
    DATASET_SOURCE_URL,
    STATUS_PROCESSED,
)
from preprocessing.cif_parser import atoms_to_cif_string
from services.data_service import PROCESSED_DATA_DIR, update_status

logger = logging.getLogger(__name__)


def clean_numeric(val: Any) -> Optional[float]:
    """Parse numeric property value, converting 'na', empty strings, or nulls to None."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        if np.isnan(val) or np.isinf(val):
            return None
        return float(val)
    if isinstance(val, str):
        v = val.strip().lower()
        if v in ("na", "nan", "null", "none", "", "-"):
            return None
        try:
            return float(v)
        except ValueError:
            return None
    return None


def validate_structure(atoms_dict: Any) -> Tuple[bool, Optional[Atoms], Optional[str]]:
    """
    Validate whether the raw atomic structure dictionary is well-formed.
    Checks:
    - Dict integrity
    - Non-zero atoms
    - Positive finite lattice volume
    - Valid fractional coordinates
    """
    if not atoms_dict or not isinstance(atoms_dict, dict):
        return False, None, "Missing or non-dict atomic structure"

    try:
        atoms = Atoms.from_dict(atoms_dict)
        if atoms.num_atoms == 0:
            return False, None, "Structure contains 0 atoms"
        if atoms.volume <= 0.01:
            return False, None, f"Non-positive lattice volume: {atoms.volume}"
        if np.isnan(atoms.volume) or np.isinf(atoms.volume):
            return False, None, "Infinite or NaN volume"

        # Check coordinates shape and validity
        coords = np.array(atoms.frac_coords)
        if np.any(np.isnan(coords)) or np.any(np.isinf(coords)):
            return False, None, "Atomic coordinates contain NaN or Inf values"

        return True, atoms, None
    except Exception as e:
        return False, None, f"Atoms construction failed: {str(e)}"


def process_raw_records(
    raw_records: List[Dict[str, Any]],
    generate_cif: bool = True,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Execute standard preprocessing, validation, deduplication, and feature extraction.

    Returns:
        df_processed: pandas DataFrame containing standardized cleaned records
        stats: dictionary of preprocessing summary metrics
    """
    total_raw = len(raw_records)
    valid_records = []
    seen_ids = set()

    dropped_missing_id = 0
    dropped_invalid_structure = 0
    dropped_duplicates = 0

    step_interval = max(1, total_raw // 20)

    for idx, r in enumerate(raw_records):
        if progress_callback and (idx % step_interval == 0 or idx == total_raw - 1):
            progress_callback(
                (idx + 1) / total_raw,
                f"Validating and parsing structure {idx + 1:,} of {total_raw:,}...",
            )

        # 1. Extract material_id
        jid = r.get("jid")
        if not jid:
            dropped_missing_id += 1
            continue

        jid = str(jid).strip()

        # 2. Careful Deduplication: Deduplicate on canonical Material ID (JID)
        # Polymorphs with identical chemical formulas are PRESERVED!
        if jid in seen_ids:
            dropped_duplicates += 1
            continue
        seen_ids.add(jid)

        # 3. Validate Atomic Structure
        is_valid_struct, atoms, struct_err = validate_structure(r.get("atoms"))
        if not is_valid_struct or atoms is None:
            dropped_invalid_structure += 1
            continue

        # 4. Extract Crystallographic Properties
        formula = str(r.get("formula") or atoms.composition.reduced_formula).strip()
        space_group_symbol = str(r.get("spg_symbol") or "").strip()
        spg_num = r.get("spg_number")
        try:
            spg_number = int(spg_num) if spg_num not in (None, "", "na") else None
        except ValueError:
            spg_number = None

        lattice_params = atoms.lattice.parameters
        a, b, c, alpha, beta, gamma = lattice_params
        volume = float(atoms.volume)
        density = clean_numeric(r.get("density"))
        natoms = int(atoms.num_atoms)
        elements_list = sorted(list(set(atoms.elements)))

        # 5. Extract Standardized Target Properties (without fabrication)
        band_gap = clean_numeric(r.get("optb88vdw_bandgap"))
        mbj_band_gap = clean_numeric(r.get("mbj_bandgap"))
        formation_energy = clean_numeric(r.get("formation_energy_peratom"))
        ehull = clean_numeric(r.get("ehull"))
        bulk_modulus = clean_numeric(r.get("bulk_modulus_kv"))
        shear_modulus = clean_numeric(r.get("shear_modulus_gv"))

        # Optional CIF Generation
        cif_str = None
        if generate_cif:
            try:
                cif_str = atoms_to_cif_string(atoms, with_spg_info=False)
            except Exception:
                cif_str = None

        record = {
            "material_id": jid,
            "formula": formula,
            "crystal_system": str(r.get("crys") or "").capitalize(),
            "space_group_symbol": space_group_symbol,
            "space_group_number": spg_number,
            "lattice_a": round(a, 5),
            "lattice_b": round(b, 5),
            "lattice_c": round(c, 5),
            "lattice_alpha": round(alpha, 3),
            "lattice_beta": round(beta, 3),
            "lattice_gamma": round(gamma, 3),
            "volume": round(volume, 4),
            "density": round(density, 4) if density is not None else None,
            "num_atoms": natoms,
            "elements": ",".join(elements_list),
            "num_elements": len(elements_list),
            # Standardized Target Properties
            "band_gap_ev": band_gap,
            "mbj_band_gap_ev": mbj_band_gap,
            "formation_energy_ev_atom": formation_energy,
            "energy_above_hull_ev_atom": ehull,
            "bulk_modulus_gpa": bulk_modulus,
            "shear_modulus_gpa": shear_modulus,
            # Provenance
            "source_dataset": DATASET_NAME,
            "cif_content": cif_str,
        }
        valid_records.append(record)

    df = pd.DataFrame(valid_records)

    # Summary Statistics
    summary_stats = {
        "total_raw": total_raw,
        "valid_processed": len(df),
        "dropped_missing_id": dropped_missing_id,
        "dropped_duplicates": dropped_duplicates,
        "dropped_invalid_structure": dropped_invalid_structure,
        "properties_coverage": {
            "band_gap": int(df["band_gap_ev"].notnull().sum()) if not df.empty else 0,
            "formation_energy": int(df["formation_energy_ev_atom"].notnull().sum()) if not df.empty else 0,
            "energy_above_hull": int(df["energy_above_hull_ev_atom"].notnull().sum()) if not df.empty else 0,
            "bulk_modulus": int(df["bulk_modulus_gpa"].notnull().sum()) if not df.empty else 0,
            "shear_modulus": int(df["shear_modulus_gpa"].notnull().sum()) if not df.empty else 0,
        },
    }

    return df, summary_stats


def save_processed_dataset(
    df: pd.DataFrame,
    summary_stats: Dict[str, Any],
    filename: str = "jarvis_3d_processed.csv",
) -> str:
    """Save the processed clean dataset to data/processed/ with a metadata sidecar."""
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    out_csv = os.path.join(PROCESSED_DATA_DIR, filename)

    # Save CSV without bulky CIF strings for high-speed analysis
    csv_cols = [c for c in df.columns if c != "cif_content"]
    df[csv_cols].to_csv(out_csv, index=False)

    # Also save metadata JSON
    meta_path = os.path.join(PROCESSED_DATA_DIR, "preprocessing_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary_stats, f, indent=2)

    update_status(STATUS_PROCESSED)
    return out_csv


def sync_processed_to_database(df: pd.DataFrame, limit: int = 2000) -> int:
    """Sync processed clean materials into SQLite database without fabricating fields."""
    from database import db_manager
    conn = db_manager.get_connection()
    cursor = conn.cursor()

    inserted_count = 0
    slice_df = df.head(limit)

    for _, row in slice_df.iterrows():
        try:
            cursor.execute(
                """
                INSERT INTO materials (
                    material_id, formula, crystal_system, space_group_symbol,
                    space_group_number, lattice_a, lattice_b, lattice_c,
                    lattice_alpha, lattice_beta, lattice_gamma, volume,
                    density, nsites, elements_json, cif_data
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(material_id) DO UPDATE SET
                    formula=excluded.formula,
                    volume=excluded.volume,
                    density=excluded.density
                """,
                (
                    row["material_id"],
                    row["formula"],
                    row["crystal_system"],
                    row["space_group_symbol"],
                    row["space_group_number"],
                    row["lattice_a"],
                    row["lattice_b"],
                    row["lattice_c"],
                    row["lattice_alpha"],
                    row["lattice_beta"],
                    row["lattice_gamma"],
                    row["volume"],
                    row["density"],
                    row["num_atoms"],
                    json.dumps(row["elements"].split(",")),
                    row.get("cif_content"),
                ),
            )
            inserted_count += 1
        except Exception as e:
            logger.warning("Could not sync record %s: %s", row["material_id"], e)

    conn.commit()
    conn.close()
    return inserted_count
