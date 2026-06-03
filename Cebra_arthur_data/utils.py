"""Shared utilities: reproducibility, logging, channel selection.

The project channel list lives in `pipeline/config.txt::channels` and is the
single source of truth — passed explicitly into every function that needs it. `select_channels` here just enforces that ordering on a recording's
data, zero-filling any requested channel that is missing from the file so the
output shape is always `(len(requested), n_samples)`.
"""

from __future__ import annotations

import logging
import os
import random
from typing import Mapping, Optional, Sequence

import numpy as np

# Stages that appear in the hypnogram .txt files. We merge N4 -> N3 (modern AASM).
STAGE_TO_INT = {"W": 0, "1": 1, "2": 2, "3": 3, "4": 3, "R": 4}
# 5-class AASM labels used throughout the pipeline.
INT_TO_STAGE = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy and (if available) PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_logger(name: str = "cebra_pipeline") -> logging.Logger:
    """Return a configured logger; safe to call repeatedly."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        ))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def select_channels(
    data: np.ndarray,
    available: Sequence[str],
    requested: Sequence[str],
    fallback: Optional[Mapping[str, str]] = None,
    logger: Optional[logging.Logger] = None,
) -> np.ndarray:
    """Reorder and select channels to enforce a fixed canonical layout.

    Parameters
    ----------
    data : (n_available, n_samples) array.
    available : channel names matching the rows of `data`.
    requested : the desired channels in the desired order.
    fallback : optional mapping {missing_name: replacement_name}. If a
        requested channel is missing from `available` but the mapping has
        an entry whose value is present, that signal is copied in instead
        of zero-filling. Useful in SHHS when ``EEG(sec)`` is absent on a
        subject — substituting with ``EEG`` keeps the channel on-distribution.

    Missing channels with no usable fallback are zero-filled and a warning
    is logged. Output is always shape (len(requested), n_samples).
    """
    if data.shape[0] != len(available):
        raise ValueError(
            f"data has {data.shape[0]} rows but {len(available)} channel names"
        )
    name_to_idx = {name: i for i, name in enumerate(available)}
    out = np.zeros((len(requested), data.shape[1]), dtype=data.dtype)
    substituted: list[tuple[str, str]] = []
    missing: list[str] = []
    for i, ch in enumerate(requested):
        if ch in name_to_idx:
            out[i] = data[name_to_idx[ch]]
            continue
        if fallback and ch in fallback and fallback[ch] in name_to_idx:
            fb = fallback[ch]
            out[i] = data[name_to_idx[fb]]
            substituted.append((ch, fb))
            continue
        missing.append(ch)
    if substituted and logger is not None:
        logger.info("Channel fallback applied (missing -> replacement): %s",
                    substituted)
    if missing and logger is not None:
        logger.warning("Missing channels zero-filled: %s", missing)
    return out
