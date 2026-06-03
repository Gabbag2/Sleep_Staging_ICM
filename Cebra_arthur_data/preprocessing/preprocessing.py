"""EEG preprocessing for the CEBRA sleep-staging pipeline.

Reads an EDF, restricts I/O to the configured channel set (passing
`include=` to MNE avoids the 50 GB allocation that occurs when MNE tries to
parse the TAL annotation channel of the full file), then applies the
classic sleep-staging chain: bandpass filter -> resample -> per-channel
z-score.

The channel list is supplied explicitly by the caller (sourced from
`pipeline/config.txt::channels`) — there is no global default.
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence, Tuple

import mne
import numpy as np

from ..utils import get_logger

logger = get_logger(__name__)


def load_edf(
    path: str,
    include: Sequence[str],
    preload: bool = True,
) -> mne.io.BaseRaw:
    """Read an EDF restricted to `include` channels (memory-safe)."""
    logger.info("Loading EDF %s", path)
    raw = mne.io.read_raw_edf(
        path, include=list(include), preload=preload, verbose="ERROR"
    )
    return raw


def bandpass_filter(raw: mne.io.BaseRaw, l_freq: float = 0.3, h_freq: float = 35.0) -> mne.io.BaseRaw:
    raw.filter(l_freq=l_freq, h_freq=h_freq, verbose="ERROR")
    return raw


def resample(raw: mne.io.BaseRaw, sfreq: float = 128.0) -> mne.io.BaseRaw:
    if raw.info["sfreq"] != sfreq:
        raw.resample(sfreq, verbose="ERROR")
    return raw


def zscore_per_channel(data: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Z-score each channel independently across time."""
    mean = data.mean(axis=-1, keepdims=True)
    std = data.std(axis=-1, keepdims=True)
    return (data - mean) / (std + eps)


def preprocess_recording(
    path: str,
    channels: Sequence[str],
    l_freq: float = 0.3,
    h_freq: float = 35.0,
    sfreq: float = 128.0,
    fallback_channels: Optional[Mapping[str, str]] = None,
) -> Tuple[np.ndarray, list, float]:
    """Full preprocessing for one EDF file.

    Parameters
    ----------
    channels : sequence of str
        Channels passed to MNE's `include=` filter so we never load the
        full file (~50 GB allocation otherwise). Channels not present in
        this EDF are simply absent from `ch_names`; the dataloader's
        `select_channels` step substitutes via ``fallback_channels`` or
        zero-fills.
    fallback_channels : optional mapping {missing: replacement}. The
        replacement names are union'd into MNE's ``include=`` so the
        fallback signal is actually loaded when the primary is absent.

    Returns
    -------
    data : (n_channels, n_samples) float32 array, channel order = read order.
    ch_names : channel names matching the rows of `data`.
    sfreq : final sample rate (Hz).
    """
    include = list(channels)
    if fallback_channels:
        for fb in fallback_channels.values():
            if fb and fb not in include:
                include.append(fb)
    raw = load_edf(path, include=include)
    raw = bandpass_filter(raw, l_freq, h_freq)
    raw = resample(raw, sfreq)
    data = raw.get_data().astype(np.float32)
    data = zscore_per_channel(data)
    return data, list(raw.ch_names), float(raw.info["sfreq"])
