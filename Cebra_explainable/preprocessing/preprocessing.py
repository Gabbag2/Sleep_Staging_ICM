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


def infer_modality(ch_name: str) -> str:
    """Classify a channel name into a modality: ``eeg`` | ``eog`` | ``emg``.

    Pure name heuristic (case-insensitive substring): ``EMG`` -> ``emg``,
    ``EOG`` -> ``eog``, everything else (``EEG``, ``EEG(sec)``, ...) -> ``eeg``.
    Override per channel via ``channel_modalities`` in the config when a name
    doesn't follow this convention.
    """
    name = ch_name.upper()
    if "EMG" in name:
        return "emg"
    if "EOG" in name:
        return "eog"
    return "eeg"


def bandpass_filter_by_modality(
    raw: mne.io.BaseRaw,
    bands: Mapping[str, Tuple[float, float]],
    overrides: Optional[Mapping[str, str]] = None,
) -> mne.io.BaseRaw:
    """Bandpass each channel according to its modality.

    Parameters
    ----------
    bands : mapping ``{modality: (l_freq, h_freq)}`` for ``eeg``/``eog``/``emg``.
        A modality absent from ``bands`` falls back to the ``eeg`` band.
    overrides : optional ``{channel_name: modality}`` to force a channel's
        modality; channels not listed are classified by :func:`infer_modality`.

    Channels are grouped by modality and filtered group-by-group with MNE's
    ``picks=`` so each derivation keeps its appropriate band (critical for EMG,
    whose muscle-tone power lives above the EEG 35 Hz low-pass).
    """
    overrides = overrides or {}
    eeg_band = bands.get("eeg")
    groups: dict[str, list[str]] = {}
    for ch in raw.ch_names:
        modality = overrides.get(ch) or infer_modality(ch)
        groups.setdefault(modality, []).append(ch)

    for modality, names in groups.items():
        band = bands.get(modality, eeg_band)
        if band is None:
            raise ValueError(
                f"No band for modality {modality!r} and no 'eeg' fallback band"
            )
        l_freq, h_freq = band
        logger.info("[preprocess] %s filtered %.3g-%.3g Hz: %s",
                    modality.upper(), l_freq, h_freq, names)
        raw.filter(l_freq=l_freq, h_freq=h_freq, picks=names, verbose="ERROR")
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
    modality_bands: Optional[Mapping[str, Tuple[float, float]]] = None,
    channel_modalities: Optional[Mapping[str, str]] = None,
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
    modality_bands : optional mapping ``{modality: (l_freq, h_freq)}``. When
        given, each channel is bandpassed by its modality
        (:func:`bandpass_filter_by_modality`) instead of the single
        ``l_freq``/``h_freq`` band — needed so EMG keeps its high-frequency
        muscle-tone power. When ``None``, the legacy single-band path is used.
    channel_modalities : optional ``{channel_name: modality}`` override for the
        name-based modality inference (only used with ``modality_bands``).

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
    if modality_bands:
        raw = bandpass_filter_by_modality(raw, modality_bands, channel_modalities)
    else:
        raw = bandpass_filter(raw, l_freq, h_freq)
    raw = resample(raw, sfreq)
    data = raw.get_data().astype(np.float32)
    data = zscore_per_channel(data)
    return data, list(raw.ch_names), float(raw.info["sfreq"])
