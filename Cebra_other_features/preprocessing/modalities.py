"""Modality logic: channel -> modality, per-modality bands, feature dispatch.

A "modality" is one of ``eeg | eog | emg | ecg``. The same physical pipeline
used to treat every channel as EEG (one 0.3-35 Hz band, the EEG 32-feature
set). This module is the single place that decides, per channel:

  1. which **bandpass** to apply   (``resolved_band`` / ``DEFAULT_BANDS``)
  2. which **feature extractor** to run (``FEATURE_EXTRACTORS``)

It imports the per-modality extractors from ``features.py`` (a leaf module)
and is itself imported by ``preprocessing.py`` (filtering) and
``dataloader.py`` (features + cache key). Feature vectors of different lengths
are right-padded to a common width so the downstream ``(n_channels, K)`` array
stays rectangular; EEG (32) is the widest, so ``K == 32`` whenever EEG is in
the channel list — backward-compatible with the EEG-only default.
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

from ..utils import get_logger
from .features import (
    EEG_FEATURE_NAMES,
    EMG_FEATURE_NAMES,
    EOG_FEATURE_NAMES,
    extract_features_per_channel,
    extract_features_per_channel_emg,
    extract_features_per_channel_eog,
)

logger = get_logger(__name__)

MODALITIES: Tuple[str, ...] = ("eeg", "eog", "emg", "ecg")

# Default bandpass (l_freq, h_freq) Hz per modality. EEG is overridden at
# runtime by the global config keys (bandpass_l/h_freq); the others use these.
DEFAULT_BANDS: dict[str, Tuple[float, float]] = {
    "eeg": (0.3, 35.0),
    "eog": (0.3, 35.0),   # keep EEG-band content the EOG electrode picks up
    "emg": (10.0, 60.0),  # chin muscle tone; high-pass kills EEG/EOG bleed,
                          # high edge auto-capped below Nyquist (64 Hz @ 128)
    "ecg": (0.5, 40.0),   # preserve the QRS rate
}

# Per-modality feature extractor. ECG has no dedicated extractor (the user does
# not feed it); ``_extractor_for`` falls it back to EEG with a one-time warning.
FEATURE_EXTRACTORS = {
    "eeg": extract_features_per_channel,
    "eog": extract_features_per_channel_eog,
    "emg": extract_features_per_channel_emg,
}

FEATURE_NAMES_BY_MODALITY: dict[str, Tuple[str, ...]] = {
    "eeg": EEG_FEATURE_NAMES,
    "eog": EOG_FEATURE_NAMES,
    "emg": EMG_FEATURE_NAMES,
}

# Process-local guards so per-subject loops don't spam identical warnings.
_WARNED_UNKNOWN: set[str] = set()
_WARNED_FALLBACK: set[str] = set()


def infer_modality(name: str) -> str:
    """Heuristic channel-name -> modality. Case-insensitive substring match.

    Covers the SHHS naming (``EEG``, ``EEG(sec)``, ``EOG(L/R)``, ``EMG``,
    ``ECG``). Anything unrecognised falls back to ``eeg`` (the historical
    behaviour) with a one-time warning so a typo doesn't silently change a band.
    """
    n = name.lower()
    if "eog" in n:
        return "eog"
    if "emg" in n:
        return "emg"
    if "ecg" in n or "ekg" in n:
        return "ecg"
    if "eeg" in n:
        return "eeg"
    if name not in _WARNED_UNKNOWN:
        logger.warning(
            "[modality] could not infer modality for channel %r -> defaulting "
            "to 'eeg'; set channel_modalities in config.txt to override", name,
        )
        _WARNED_UNKNOWN.add(name)
    return "eeg"


def resolve_modalities(
    channels: Sequence[str],
    overrides: Optional[Mapping[str, str]] = None,
) -> list[str]:
    """Per-channel modality, in ``channels`` order. Override wins over inference."""
    out: list[str] = []
    for ch in channels:
        if overrides and ch in overrides:
            m = overrides[ch].lower()
            if m not in MODALITIES:
                raise ValueError(
                    f"channel_modalities[{ch!r}] = {overrides[ch]!r} is not one "
                    f"of {MODALITIES}"
                )
            out.append(m)
        else:
            out.append(infer_modality(ch))
    return out


def resolved_band(
    modality: str,
    modality_bands: Optional[Mapping[str, Tuple[float, float]]],
    eeg_lh: Optional[Tuple[float, float]],
    sfreq: float,
) -> Tuple[float, float]:
    """Return the (l_freq, h_freq) to filter ``modality`` with.

    Precedence: explicit ``modality_bands[modality]`` > (for eeg only) the
    global ``eeg_lh`` from config > ``DEFAULT_BANDS``. ``h_freq`` is capped just
    below the current Nyquist so MNE's filter never raises.
    """
    if modality_bands and modality in modality_bands:
        lo, hi = modality_bands[modality]
    elif modality == "eeg" and eeg_lh is not None:
        lo, hi = eeg_lh
    else:
        lo, hi = DEFAULT_BANDS.get(modality, DEFAULT_BANDS["eeg"])
    nyq = sfreq / 2.0
    if hi is not None and hi >= nyq:
        hi = nyq - 1e-3
    return float(lo), float(hi)


def _extractor_for(modality: str):
    extractor = FEATURE_EXTRACTORS.get(modality)
    if extractor is None:
        if modality not in _WARNED_FALLBACK:
            logger.warning(
                "[modality] no feature extractor for %r -> using the EEG "
                "extractor for those channels", modality,
            )
            _WARNED_FALLBACK.add(modality)
        return FEATURE_EXTRACTORS["eeg"]
    return extractor


def n_features(modality: str) -> int:
    """Native feature count for a modality (ECG -> EEG count, via fallback)."""
    return len(FEATURE_NAMES_BY_MODALITY.get(modality, EEG_FEATURE_NAMES))


def common_feature_width(modalities: Sequence[str]) -> int:
    """Padded per-channel width: max native count over the modalities present."""
    return max(n_features(m) for m in modalities)


def extract_features(
    epoch: np.ndarray, sfreq: float, modalities: Sequence[str]
) -> np.ndarray:
    """One epoch -> (n_channels, K), each channel via its modality's extractor.

    ``epoch`` : (n_channels, n_samples); ``modalities`` aligns to its rows.
    Shorter feature vectors are right-padded with zeros to ``K`` (the widest
    modality present) so the output is rectangular.
    """
    if len(modalities) != epoch.shape[0]:
        raise ValueError(
            f"modalities has {len(modalities)} entries but epoch has "
            f"{epoch.shape[0]} channels"
        )
    width = common_feature_width(modalities)
    out = np.zeros((epoch.shape[0], width), dtype=np.float32)
    for c, modality in enumerate(modalities):
        vec = _extractor_for(modality)(epoch[c], sfreq)
        out[c, : vec.shape[0]] = vec
    return out


def extract_features_batch(
    epochs: np.ndarray, sfreq: float, modalities: Sequence[str]
) -> np.ndarray:
    """Batch version. ``epochs`` : (N, n_channels, n_samples) -> (N, n_channels, K)."""
    return np.stack(
        [extract_features(e, sfreq, modalities) for e in epochs],
        axis=0,
    ).astype(np.float32)
