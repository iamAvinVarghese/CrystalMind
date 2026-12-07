"""Dataset Ingestion, Cache Management, and Download Service for JARVIS-DFT 3D.

Stores the raw dataset strictly separately in data/raw/ from processed datasets.
"""

import os
import shutil
import zipfile
import json
from typing import Dict, Any, List, Optional, Tuple, Callable
from jarvis.db.figshare import get_cache_dir, get_request_data
from preprocessing.constants import (
    DATASET_NAME,
    DATASET_PROVIDER,
    DATASET_SOURCE_URL,
    STATUS_NOT_DOWNLOADED,
    STATUS_DOWNLOADING,
    STATUS_AVAILABLE,
    STATUS_PROCESSED,
    STATUS_ERROR,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
STATUS_FILE = os.path.join(RAW_DATA_DIR, "dataset_status.json")

JARVIS_3D_TAG = "jdft_3d-9-24-2025.json"
JARVIS_3D_ZIP = JARVIS_3D_TAG + ".zip"
LOCAL_RAW_JSON = os.path.join(RAW_DATA_DIR, JARVIS_3D_TAG)
LOCAL_RAW_ZIP = os.path.join(RAW_DATA_DIR, JARVIS_3D_ZIP)


def get_dataset_status() -> Dict[str, Any]:
    """Inspect and return the authoritative live status of raw and processed datasets."""
    # Ensure folders exist
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    # Check for processed CSV
    processed_csv = os.path.join(PROCESSED_DATA_DIR, "jarvis_3d_processed.csv")
    is_processed = os.path.exists(processed_csv) and os.path.getsize(processed_csv) > 0

    # Check for local raw dataset copy
    has_raw_local = (
        (os.path.exists(LOCAL_RAW_JSON) and os.path.getsize(LOCAL_RAW_JSON) > 0)
        or (os.path.exists(LOCAL_RAW_ZIP) and os.path.getsize(LOCAL_RAW_ZIP) > 0)
    )

    # Check jarvis-tools standard cache
    cache_dir = get_cache_dir("jarvis_data")
    cache_zip = os.path.join(cache_dir, JARVIS_3D_ZIP)
    has_cache_zip = os.path.exists(cache_zip) and os.path.getsize(cache_zip) > 0

    raw_path = None
    raw_size_mb = 0.0

    if has_raw_local:
        if os.path.exists(LOCAL_RAW_ZIP):
            raw_path = LOCAL_RAW_ZIP
            raw_size_mb = os.path.getsize(LOCAL_RAW_ZIP) / (1024 * 1024)
        else:
            raw_path = LOCAL_RAW_JSON
            raw_size_mb = os.path.getsize(LOCAL_RAW_JSON) / (1024 * 1024)
    elif has_cache_zip:
        raw_path = cache_zip
        raw_size_mb = os.path.getsize(cache_zip) / (1024 * 1024)

    # Determine status string
    if is_processed:
        status_str = STATUS_PROCESSED
    elif raw_path is not None:
        status_str = STATUS_AVAILABLE
    else:
        status_str = STATUS_NOT_DOWNLOADED

    # Read status file if metadata recorded
    meta = {}
    if os.path.exists(STATUS_FILE):
        try:
            with open(STATUS_FILE, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            pass

    return {
        "status": meta.get("status", status_str),
        "dataset_name": DATASET_NAME,
        "provider": DATASET_PROVIDER,
        "source_url": DATASET_SOURCE_URL,
        "raw_path": raw_path,
        "raw_size_mb": round(raw_size_mb, 2),
        "is_processed": is_processed,
        "processed_file": processed_csv if is_processed else None,
        "last_updated": meta.get("last_updated"),
        "error_message": meta.get("error_message"),
    }


def update_status(status: str, error_message: Optional[str] = None) -> None:
    """Persist status state transitions."""
    import datetime
    payload = {
        "status": status,
        "last_updated": datetime.datetime.now().isoformat(),
        "error_message": error_message,
    }
    with open(STATUS_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def sync_raw_cache_to_local() -> Optional[str]:
    """Ensure raw zip from jarvis-tools cache is safely stored inside data/raw/."""
    cache_dir = get_cache_dir("jarvis_data")
    cache_zip = os.path.join(cache_dir, JARVIS_3D_ZIP)
    if os.path.exists(cache_zip):
        if not os.path.exists(LOCAL_RAW_ZIP):
            shutil.copy2(cache_zip, LOCAL_RAW_ZIP)
        return LOCAL_RAW_ZIP
    return None


def load_raw_dataset(
    max_records: Optional[int] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """
    Load raw records from local storage or cached JARVIS zip archive.
    Does not invent or fabricate records.
    """
    try:
        # Check local raw zip first
        target_zip = None
        if os.path.exists(LOCAL_RAW_ZIP):
            target_zip = LOCAL_RAW_ZIP
        else:
            cache_dir = get_cache_dir("jarvis_data")
            cache_zip = os.path.join(cache_dir, JARVIS_3D_ZIP)
            if os.path.exists(cache_zip):
                target_zip = cache_zip
                # copy to local raw
                if progress_callback:
                    progress_callback(0.05, "Storing copy in data/raw/...")
                shutil.copy2(cache_zip, LOCAL_RAW_ZIP)

        if not target_zip:
            return [], "JARVIS-DFT 3D dataset not found locally. Please trigger download or supply a local file."

        if progress_callback:
            progress_callback(0.15, "Opening raw zip archive...")

        with zipfile.ZipFile(target_zip, "r") as z:
            names = z.namelist()
            json_name = names[0]
            if progress_callback:
                progress_callback(0.35, f"Decompressing {json_name}...")
            raw_bytes = z.read(json_name)

        if progress_callback:
            progress_callback(0.70, "Parsing raw JSON records...")

        data = json.loads(raw_bytes)
        total = len(data)

        if max_records and max_records < total:
            data = data[:max_records]

        if progress_callback:
            progress_callback(1.0, f"Loaded {len(data):,} raw records.")

        update_status(STATUS_AVAILABLE)
        return data, None

    except Exception as e:
        err_msg = f"Failed to load raw dataset: {str(e)}"
        update_status(STATUS_ERROR, error_message=err_msg)
        return [], err_msg


def load_from_custom_file(file_path: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Allow users to load an arbitrary local dataset file (JSON or ZIP)."""
    if not os.path.exists(file_path):
        return [], f"File not found: {file_path}"
    try:
        if file_path.endswith(".zip"):
            with zipfile.ZipFile(file_path, "r") as z:
                first = z.namelist()[0]
                records = json.loads(z.read(first))
        elif file_path.endswith(".json"):
            with open(file_path, "r", encoding="utf-8") as f:
                records = json.load(f)
        else:
            return [], "Unsupported file format. Please provide a .json or .zip archive."

        if not isinstance(records, list):
            return [], "Invalid format: Expected a JSON array of material records."

        # Save into raw folder as user upload
        dest = os.path.join(RAW_DATA_DIR, os.path.basename(file_path))
        if dest != file_path:
            shutil.copy2(file_path, dest)

        update_status(STATUS_AVAILABLE)
        return records, None
    except Exception as e:
        return [], f"Failed to parse custom dataset: {str(e)}"
