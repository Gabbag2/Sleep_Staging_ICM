"""Per-subject preprocessing cache.

Caching the output of `_process_one_edf` (one .npz per subject) skips the
expensive EDF decode + bandpass + resample + Welch-PSD on subsequent runs.
The cache key encodes every preprocessing parameter that affects X, plus
the EDF file mtime so a re-saved file invalidates automatically.

Layout: <cache_dir>/<key>/<subject_id>.npz
Each .npz contains:
  X       : (n_epochs, n_channels, K) float32
  y       : (n_epochs,) int64
  sid     : str (subject id, redundant — also encoded in filename)
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..utils import get_logger

logger = get_logger(__name__)


def cache_key(params: Dict[str, Any]) -> str:
    """Deterministic short hash of all preprocessing parameters.

    `params` MUST contain everything that influences the output of
    _process_one_edf so that a parameter change forces a re-build.
    """
    # sort_keys + default=str makes the JSON canonical and hash-stable.
    blob = json.dumps(params, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:16]


def cache_path(cache_dir: str, key: str, subject_id: str) -> str:
    return os.path.join(cache_dir, key, f"{subject_id}.npz")


def load_cached(path: str) -> Optional[Tuple[np.ndarray, np.ndarray, str]]:
    """Return (X, y, sid) if `path` exists and is loadable, else None."""
    if not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as f:
            return f["X"], f["y"], str(f["sid"])
    except Exception as e:
        logger.warning("[cache] failed to load %s (%s) -> rebuilding", path, e)
        return None


def save_cached(path: str, X: np.ndarray, y: np.ndarray, sid: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # atomic write: np.savez auto-appends ".npz", so pass a base without it
    # then rename the produced file to `path`. Avoids partial files on crash.
    base = path[:-4] if path.endswith(".npz") else path
    tmp_base = base + ".tmp"
    np.savez(tmp_base, X=X.astype(np.float32), y=y.astype(np.int64), sid=np.array(sid))
    os.replace(tmp_base + ".npz", path)


def edf_mtime(edf_path: str) -> float:
    """File-level invalidation: re-saving the EDF triggers a rebuild."""
    return os.path.getmtime(edf_path)
