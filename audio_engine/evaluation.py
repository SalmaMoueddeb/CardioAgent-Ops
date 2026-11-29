"""
evaluation.py — Canonical fold definitions for CardioAgent.

Defines the UNIQUE 3-fold StratifiedGroupKFold split used by all models.
Groups are derived from filename prefixes (patient-level for PASCAL,
recording-level for PhysioNet since no patient ID is available).

This module is the SINGLE SOURCE OF TRUTH for fold indices.
"""

import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

# ── Constants ───────────────────────────────────────────────────────────
N_FOLDS = 3
SEED = 1
DATASET_DIR = Path(__file__).resolve().parent.parent / "api" / "ourdataset" / "train"

# ── Source identification ───────────────────────────────────────────────

_PHYSIONET_RE = re.compile(r"^([a-f])\d+\.wav$", re.IGNORECASE)
# PASCAL: <patient_id>_<timestamp>_<location>.wav (location may have spaces/underscores)
_PASCAL_RE = re.compile(r"^(\d+)_(\d+)_(.+)\.wav$")
# PASCAL-B numeric-only: <timestamp>.wav (e.g. 201101070538.wav)
_PASCAL_B_NUMERIC_RE = re.compile(r"^(\d{12})\.wav$")


def identify_source(filename: str) -> str:
    """Return source label: physionet-a..f, pascal-a, pascal-b, or unknown."""
    m = _PHYSIONET_RE.match(filename)
    if m:
        return f"physionet-{m.group(1).lower()}"
    m = _PASCAL_RE.match(filename)
    if m:
        patient_id = int(m.group(1))
        # PASCAL Heart Challenge A: patient IDs 101-199
        # PASCAL Heart Challenge B: patient IDs 200+
        if patient_id < 200:
            return "pascal-a"
        return "pascal-b"
    if _PASCAL_B_NUMERIC_RE.match(filename):
        return "pascal-b"
    return "unknown"


def get_group(filename: str) -> str:
    """Return group key for StratifiedGroupKFold.

    - PASCAL (patient_timestamp_loc): patient ID — groups recordings
      from the same patient.
    - PASCAL-B numeric: each file is its own group (no patient ID).
    - PhysioNet: full filename stem (no patient ID available).
    """
    m = _PASCAL_RE.match(filename)
    if m:
        return m.group(1)  # patient ID
    return Path(filename).stem


def load_dataset() -> Tuple[List[str], np.ndarray, np.ndarray, List[str]]:
    """Scan dataset dir and return (filenames, paths_array, labels, groups).

    Returns
    -------
    filenames : list[str]  — basename of each .wav
    paths : np.ndarray     — absolute path strings
    y : np.ndarray         — 0 = normal, 1 = abnormal
    groups : list[str]     — group key per sample
    """
    filenames, paths, labels, groups = [], [], [], []
    for label_val, subdir in [(0, "normal"), (1, "abnormal")]:
        d = DATASET_DIR / subdir
        if not d.exists():
            continue
        for f in sorted(d.glob("*.wav")):
            filenames.append(f.name)
            paths.append(str(f))
            labels.append(label_val)
            groups.append(get_group(f.name))
    return filenames, np.array(paths), np.array(labels), groups


def get_folds() -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return list of (train_idx, test_idx) for the canonical 3-fold split."""
    filenames, paths, y, groups = load_dataset()
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return list(sgkf.split(paths, y, groups=groups))


def get_folds_with_data():
    """Return (filenames, paths, y, groups, folds) — convenience wrapper."""
    filenames, paths, y, groups = load_dataset()
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(sgkf.split(paths, y, groups=groups))
    return filenames, paths, y, groups, folds
