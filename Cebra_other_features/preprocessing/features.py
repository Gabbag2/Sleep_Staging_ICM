"""Per-channel feature extraction for one 30 s sleep epoch.

This module holds the **per-modality** extractors (EEG / EOG / EMG) plus the
shared private helpers they reuse. It deliberately imports nothing from the
rest of the package so it stays a leaf: the modality dispatch (channel ->
extractor) and the pad-to-common-width batch entry points live in
``modalities.py``, which imports the extractors from here.

EEG (the original 32-feature extractor, ``extract_features_per_channel``):

  Spectral (Welch PSD, 4 s segments)
  - 9 absolute bandpowers : slow_delta, fast_delta, delta, theta, alpha,
                            slow_spindle, fast_spindle, sigma, beta
  - 9 relative bandpowers : abs_band / total_power(0.5-30 Hz)
  - 3 ratios              : delta/alpha, theta/alpha, delta/beta
  - 1 spectral entropy    : H(p) = -sum p_i log p_i  on the normalised PSD
  - 2 spectral shape      : spectral_edge_95 (Hz), spectral_median (Hz)

  Time-domain
  - std, rms                                        (amplitude)
  - skewness, kurtosis (excess)                     (distribution shape)
  - zero_crossing_rate (per second), petrosian_fd   (rate / complexity)
  - Hjorth mobility, Hjorth complexity              (variance ratios)

Notes
-----
- ``slow_delta`` (0.5-2 Hz) and ``fast_delta`` (2-4 Hz) are sub-bands of
  ``delta``; ``slow_spindle`` (11-13.5 Hz) and ``fast_spindle`` (13.5-16 Hz)
  are sub-bands of ``sigma``. The parent bands are kept on purpose — the
  redundancy is cheap and lets simple classifiers latch onto either level.
- Low-gamma (>30 Hz) is intentionally absent: with the default bandpass at
  ``h_freq = 35`` the signal is already attenuated above ~33 Hz, so any
  gamma feature mostly reads filter rolloff. Raise ``bandpass_h_freq`` in
  ``config.txt`` first if you want to add it.

Every channel gets the full 32-feature base (``_base32``); EOG and EMG then
**append** modality-specific extras on top — so no channel loses the generally
informative broadband descriptors:

  EOG (``extract_features_per_channel_eog``, 39 feats) adds eye-movement
  specifics: movement velocity, sub-0.5 Hz slow-eye-movement power, slow-band
  dominance, and large-deflection amplitude/rate.
  EMG (``extract_features_per_channel_emg``, 42 feats) adds the 30-60 Hz
  muscle-tone band the base ``BANDS`` (<=30 Hz) miss, plus rectified-envelope
  and derivative-energy tone measures.

Each modality is filtered to its own band upstream (see ``modalities.py``) so
these powers read real signal, not EEG rolloff.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.signal import welch

# Order matters here — FEATURE_NAMES below is derived in this order, and
# the extractor consumes it left-to-right.
BANDS = {
    "slow_delta":   (0.5, 2.0),
    "fast_delta":   (2.0, 4.0),
    "delta":        (0.5, 4.0),
    "theta":        (4.0, 8.0),
    "alpha":        (8.0, 12.0),
    "slow_spindle": (11.0, 13.5),
    "fast_spindle": (13.5, 16.0),
    "sigma":        (12.0, 16.0),
    "beta":         (16.0, 30.0),
}

FEATURE_NAMES: Tuple[str, ...] = (
    # Absolute bandpowers (log1p-compressed)
    "abs_slow_delta", "abs_fast_delta",
    "abs_delta", "abs_theta", "abs_alpha",
    "abs_slow_spindle", "abs_fast_spindle",
    "abs_sigma", "abs_beta",
    # Relative bandpowers (log1p-compressed)
    "rel_slow_delta", "rel_fast_delta",
    "rel_delta", "rel_theta", "rel_alpha",
    "rel_slow_spindle", "rel_fast_spindle",
    "rel_sigma", "rel_beta",
    # Ratios (already log-domain by construction)
    "ratio_delta_alpha", "ratio_theta_alpha", "ratio_delta_beta",
    # Spectral shape
    "spectral_entropy",
    "spectral_edge_95", "spectral_median",
    # Time-domain
    "std", "rms",
    "skewness", "kurtosis",
    "zero_crossing_rate", "petrosian_fd",
    "hjorth_mobility", "hjorth_complexity",
)
N_FEATURES_PER_CHANNEL = len(FEATURE_NAMES)  # 32
# Alias so ``modalities.py`` can assemble FEATURE_NAMES_BY_MODALITY uniformly.
EEG_FEATURE_NAMES = FEATURE_NAMES

# Every channel gets the full 32 broadband base; EOG/EMG append modality
# extras on top (see the corresponding extractors). The base is generally
# informative on any biosignal — narrowing it to a few hand-designed features
# (the previous design) lost signal, so we keep all 32 and add to them.

# EOG extras: eye-movement specifics the base doesn't capture (slow-eye-movement
# sub-bands, movement velocity, large-deflection amplitude/rate).
EOG_EXTRA_NAMES: Tuple[str, ...] = (
    "eog_velocity",
    "eog_abs_0.3_1", "eog_abs_1_2",
    "eog_low_ratio",
    "eog_range", "eog_p95_abs", "eog_n_excursions",
)
EOG_FEATURE_NAMES: Tuple[str, ...] = EEG_FEATURE_NAMES + EOG_EXTRA_NAMES  # 39

# EMG extras: the 30-60 Hz muscle-tone band the base BANDS (<=30 Hz) miss, plus
# rectified-envelope and derivative energy that track chin tone (REM atonia).
EMG_EXTRA_NAMES: Tuple[str, ...] = (
    "emg_abs_30_45", "emg_abs_45_60", "emg_abs_30_60",
    "emg_rel_30_60", "emg_rel_20_60",
    "emg_log_var",
    "emg_env_mean", "emg_env_std",
    "emg_rms_deriv",
    "emg_spectral_edge_60",
)
EMG_FEATURE_NAMES: Tuple[str, ...] = EEG_FEATURE_NAMES + EMG_EXTRA_NAMES  # 42

_EPS = 1e-12


def _bandpower(freqs: np.ndarray, psd: np.ndarray, fmin: float, fmax: float) -> float:
    mask = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(mask):
        return 0.0
    return float(np.trapz(psd[mask], freqs[mask]))


def _spectral_entropy(psd: np.ndarray) -> float:
    """Shannon entropy of the normalised PSD (in nats)."""
    total = psd.sum()
    if total <= 0:
        return 0.0
    p = psd / (total + _EPS)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def _spectral_edge(
    freqs: np.ndarray, psd: np.ndarray, frac: float, fmax: float = 30.0
) -> float:
    """Lowest frequency below ``fmax`` containing ``frac`` of total power.

    ``frac=0.95`` -> classic spectral edge frequency (SEF95), which drops
    sharply in N3 because slow waves concentrate power at the low end.
    ``frac=0.5`` -> median frequency.
    """
    mask = freqs <= fmax
    f = freqs[mask]
    p = psd[mask]
    if f.size == 0:
        return 0.0
    csum = np.cumsum(p)
    if csum[-1] <= 0:
        return 0.0
    idx = int(np.searchsorted(csum, frac * csum[-1]))
    return float(f[min(idx, f.size - 1)])


def _skewness(x: np.ndarray) -> float:
    """Population skewness — picks up asymmetric waveforms like K-complexes."""
    m = x.mean()
    s = x.std()
    if s < _EPS:
        return 0.0
    z = (x - m) / s
    return float(np.mean(z * z * z))


def _kurtosis_excess(x: np.ndarray) -> float:
    """Excess kurtosis (subtract 3). N3 slow waves -> high, wake -> ~0."""
    m = x.mean()
    s = x.std()
    if s < _EPS:
        return 0.0
    z = (x - m) / s
    return float(np.mean(z * z * z * z) - 3.0)


def _zero_crossing_rate(x: np.ndarray, sfreq: float) -> float:
    """Mean-zero crossings per second. Falls in N3, rises in wake/N1."""
    if x.size < 2:
        return 0.0
    centered = x - x.mean()
    crossings = int(np.sum(np.diff(np.signbit(centered)) != 0))
    duration_s = x.size / sfreq
    return float(crossings / duration_s) if duration_s > 0 else 0.0


def _petrosian_fd(x: np.ndarray) -> float:
    """Petrosian fractal dimension on the first derivative sign changes.

    A cheap complexity index that's lower in N3 (smooth slow waves) and
    higher in wake / N1 (rich high-frequency content).
    """
    n = x.size
    if n < 3:
        return 0.0
    dx = np.diff(x)
    nzc = int(np.sum(np.diff(np.signbit(dx)) != 0))
    if nzc == 0:
        return 0.0
    log_n = np.log10(n)
    return float(log_n / (log_n + np.log10(n / (n + 0.4 * nzc))))


def _hjorth(x: np.ndarray) -> Tuple[float, float]:
    """Hjorth mobility and complexity."""
    dx = np.diff(x)
    ddx = np.diff(dx)
    var0 = float(np.var(x))  + _EPS
    var1 = float(np.var(dx)) + _EPS
    var2 = float(np.var(ddx)) + _EPS
    mobility = float(np.sqrt(var1 / var0))
    complexity = float(np.sqrt(var2 / var1) / (mobility + _EPS))
    return mobility, complexity


def _welch(x: np.ndarray, sfreq: float) -> Tuple[np.ndarray, np.ndarray]:
    """Welch PSD with 4 s segments (typical for sleep), capped to signal length."""
    nperseg = int(min(len(x), max(64, sfreq * 4)))
    return welch(x, fs=sfreq, nperseg=nperseg)


def _base32(x: np.ndarray, sfreq: float, freqs: np.ndarray, psd: np.ndarray) -> list:
    """The 32 broadband features in ``EEG_FEATURE_NAMES`` order.

    Computed for *every* modality (not just EEG): the full-spectrum bandpowers,
    spectral shape, time-domain stats, Hjorth and complexity descriptors are
    generally informative on any biosignal, so no channel should lose them.
    Takes a precomputed ``(freqs, psd)`` so callers run Welch once.
    """
    # Raw powers are kept for the ratio block (a ratio is already a log-domain
    # object: log(a/b) = log a - log b; double-logging would distort it).
    # The features stored as "abs_*" / "rel_*" are log1p-compressed because
    # band power is log-normal -- the long tail otherwise dominates KNN
    # distances.
    abs_raw = [_bandpower(freqs, psd, *BANDS[b]) for b in BANDS]
    total = _bandpower(freqs, psd, 0.5, 30.0) + _EPS
    rel_raw = [p / total for p in abs_raw]
    abs_powers = [float(np.log1p(p)) for p in abs_raw]
    rel_powers = [float(np.log1p(p)) for p in rel_raw]

    # Ratios use the parent bands (delta/alpha/beta) so they stay
    # interpretable even when sub-bands are added/removed.
    p_delta = _bandpower(freqs, psd, *BANDS["delta"])
    p_theta = _bandpower(freqs, psd, *BANDS["theta"])
    p_alpha = _bandpower(freqs, psd, *BANDS["alpha"])
    p_beta  = _bandpower(freqs, psd, *BANDS["beta"])
    ratios = [
        p_delta / (p_alpha + _EPS),
        p_theta / (p_alpha + _EPS),
        p_delta / (p_beta + _EPS),
    ]

    sent = _spectral_entropy(psd)
    sef95 = _spectral_edge(freqs, psd, frac=0.95)
    smed  = _spectral_edge(freqs, psd, frac=0.5)

    std = float(np.std(x))
    rms = float(np.sqrt(np.mean(x * x)))
    skew = _skewness(x)
    kurt = _kurtosis_excess(x)
    zcr = _zero_crossing_rate(x, sfreq)
    pfd = _petrosian_fd(x)
    mobility, complexity = _hjorth(x)

    return (
        abs_powers + rel_powers + ratios
        + [sent, sef95, smed]
        + [std, rms, skew, kurt, zcr, pfd, mobility, complexity]
    )


def extract_features_per_channel(x: np.ndarray, sfreq: float) -> np.ndarray:
    """One EEG channel, one epoch -> the 32 broadband features (EEG extractor)."""
    freqs, psd = _welch(x, sfreq)
    return np.asarray(_base32(x, sfreq, freqs, psd), dtype=np.float32)


def extract_features_per_channel_eog(x: np.ndarray, sfreq: float) -> np.ndarray:
    """One EOG channel, one epoch -> the 32 broadband base + EOG extras
    (length ``len(EOG_FEATURE_NAMES)`` = 39).

    With the EOG band at 0.3-35 Hz the broadband base captures the EEG-like
    content the electrode picks up; the extras add eye-movement specifics:
    movement velocity, sub-0.5 Hz slow-eye-movement power, slow-band dominance,
    and large-deflection amplitude/rate (REMs in REM sleep, blinks in wake).
    """
    freqs, psd = _welch(x, sfreq)
    feats = _base32(x, sfreq, freqs, psd)

    velocity = float(np.mean(np.abs(np.diff(x))) * sfreq) if x.size > 1 else 0.0
    abs_0_3_1 = float(np.log1p(_bandpower(freqs, psd, 0.3, 1.0)))
    abs_1_2 = float(np.log1p(_bandpower(freqs, psd, 1.0, 2.0)))
    p_low = _bandpower(freqs, psd, 0.3, 2.0)
    p_ref = _bandpower(freqs, psd, 0.3, 30.0) + _EPS
    low_ratio = float(p_low / p_ref)
    rng = float(np.ptp(x)) if x.size else 0.0
    p95 = float(np.percentile(np.abs(x), 95)) if x.size else 0.0
    if x.size > 1:
        centered = x - x.mean()
        thr = 2.5 * (float(x.std()) + _EPS)
        n_excursions = float(np.sum(np.abs(centered) > thr) / (x.size / sfreq))
    else:
        n_excursions = 0.0

    # Order must match EOG_EXTRA_NAMES.
    feats += [velocity, abs_0_3_1, abs_1_2, low_ratio, rng, p95, n_excursions]
    return np.asarray(feats, dtype=np.float32)


def extract_features_per_channel_emg(x: np.ndarray, sfreq: float) -> np.ndarray:
    """One EMG channel, one epoch -> the 32 broadband base + EMG extras
    (length ``len(EMG_FEATURE_NAMES)`` = 42).

    Chin EMG carries muscle *tone* (REM atonia drops it, wake/movement raise
    it), whose power sits in the 30-60 Hz band the broadband ``BANDS`` (<=30 Hz)
    miss. The extras add those high-band powers plus rectified-envelope and
    derivative-energy measures of overall tone. The EMG bandpass is ~10-60 Hz;
    the high edge is capped just below Nyquist so the bands stay valid.
    """
    freqs, psd = _welch(x, sfreq)
    feats = _base32(x, sfreq, freqs, psd)

    hi = min(60.0, sfreq / 2.0 - _EPS)   # high edge capped below Nyquist
    p_30_45 = _bandpower(freqs, psd, 30.0, min(45.0, hi))
    p_45_60 = _bandpower(freqs, psd, 45.0, hi)
    p_30_60 = _bandpower(freqs, psd, 30.0, hi)
    p_20_60 = _bandpower(freqs, psd, 20.0, hi)
    p_10_60 = _bandpower(freqs, psd, 10.0, hi) + _EPS
    abs_30_45 = float(np.log1p(p_30_45))
    abs_45_60 = float(np.log1p(p_45_60))
    abs_30_60 = float(np.log1p(p_30_60))
    rel_30_60 = float(p_30_60 / p_10_60)
    rel_20_60 = float(p_20_60 / p_10_60)
    log_var = float(np.log(np.var(x) + _EPS))
    env = np.abs(x)
    env_mean = float(env.mean()) if x.size else 0.0
    env_std = float(env.std()) if x.size else 0.0
    rms_deriv = float(np.sqrt(np.mean(np.diff(x) ** 2))) if x.size > 1 else 0.0
    sef60 = _spectral_edge(freqs, psd, frac=0.95, fmax=hi)

    # Order must match EMG_EXTRA_NAMES.
    feats += [abs_30_45, abs_45_60, abs_30_60, rel_30_60, rel_20_60,
              log_var, env_mean, env_std, rms_deriv, sef60]
    return np.asarray(feats, dtype=np.float32)
