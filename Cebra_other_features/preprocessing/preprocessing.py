"""EEG preprocessing for the CEBRA sleep-staging pipeline.

Reads an EDF, restricts I/O to the configured channel set (passing
`include=` to MNE avoids the 50 GB allocation that occurs when MNE tries to
parse the TAL annotation channel of the full file), then applies the
classic sleep-staging chain: bandpass filter -> resample -> per-channel
z-score.

The bandpass is **per modality**: each channel is filtered to the band that
fits its signal (EEG 0.3-35, EOG 0.3-35, EMG 10-60, ECG 0.5-40 by default),
resolved via `modalities.py`. EEG-only recordings filter exactly as before.

The channel list is supplied explicitly by the caller (sourced from
`pipeline/config.txt::channels`) — there is no global default.
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence, Tuple

import mne
import numpy as np

from ..utils import get_logger
from .modalities import resolve_modalities, resolved_band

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


def bandpass_filter_by_modality(
    raw: mne.io.BaseRaw,
    eeg_lh: Optional[Tuple[float, float]] = None,
    modality_bands: Optional[Mapping[str, Tuple[float, float]]] = None,
    channel_modalities: Optional[Mapping[str, str]] = None,
) -> mne.io.BaseRaw:
    """Filter each channel to its modality's band (in place).

    Channels are grouped by their resolved (l_freq, h_freq) so MNE runs one
    `raw.filter(..., picks=...)` per distinct band. When every channel is EEG
    with the same band this is a single call over all channels — identical to
    the old `bandpass_filter`. `eeg_lh` is the global (l_freq, h_freq) from
    config, used as the EEG band default.
    """
    ch_names = list(raw.ch_names)
    mods = resolve_modalities(ch_names, channel_modalities)
    cur_sfreq = float(raw.info["sfreq"])

    by_band: dict[Tuple[float, float], list[str]] = {}
    for name, modality in zip(ch_names, mods):
        band = resolved_band(modality, modality_bands, eeg_lh, cur_sfreq)
        by_band.setdefault(band, []).append(name)

    for (l_freq, h_freq), picks in by_band.items():
        raw.filter(l_freq=l_freq, h_freq=h_freq, picks=picks, verbose="ERROR")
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
    channel_modalities: Optional[Mapping[str, str]] = None,
    modality_bands: Optional[Mapping[str, Tuple[float, float]]] = None,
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
    l_freq, h_freq : the EEG bandpass; also the default band for any channel
        whose modality has no explicit ``modality_bands`` entry and isn't a
        non-EEG default (see ``modalities.resolved_band``).
    channel_modalities : optional {channel: modality} override; otherwise the
        modality is inferred from the channel name.
    modality_bands : optional {modality: (l_freq, h_freq)} override of the
        per-modality default bandpass.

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
    raw = bandpass_filter_by_modality(
        raw,
        eeg_lh=(l_freq, h_freq),
        modality_bands=modality_bands,
        channel_modalities=channel_modalities,
    )
    raw = resample(raw, sfreq)
    data = raw.get_data().astype(np.float32)
    data = zscore_per_channel(data)
    return data, list(raw.ch_names), float(raw.info["sfreq"])
