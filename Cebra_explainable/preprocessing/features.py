"""Per-channel feature extraction for one 30 s sleep epoch.

For each channel we compute 32 features:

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

Output shape per epoch is (n_channels, N_FEATURES_PER_CHANNEL).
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


def extract_features_per_channel(x: np.ndarray, sfreq: float) -> np.ndarray:
    """One channel, one epoch -> 1D feature vector of length N_FEATURES_PER_CHANNEL."""
    # 4 s Welch segments (typical for sleep PSD); cap to signal length.
    nperseg = int(min(len(x), max(64, sfreq * 4)))
    freqs, psd = welch(x, fs=sfreq, nperseg=nperseg)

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

    feats = (
        abs_powers + rel_powers + ratios
        + [sent, sef95, smed]
        + [std, rms, skew, kurt, zcr, pfd, mobility, complexity]
    )
    return np.asarray(feats, dtype=np.float32)


def extract_features(epoch: np.ndarray, sfreq: float) -> np.ndarray:
    """One epoch -> (n_channels, N_FEATURES_PER_CHANNEL).

    epoch : (n_channels, n_samples)
    """
    return np.stack(
        [extract_features_per_channel(epoch[c], sfreq) for c in range(epoch.shape[0])],
        axis=0,
    )


def extract_features_batch(epochs: np.ndarray, sfreq: float) -> np.ndarray:
    """Batch version. epochs : (N, n_channels, n_samples)
    -> (N, n_channels, N_FEATURES_PER_CHANNEL)."""
    return np.stack(
        [extract_features(e, sfreq) for e in epochs],
        axis=0,
    ).astype(np.float32)
