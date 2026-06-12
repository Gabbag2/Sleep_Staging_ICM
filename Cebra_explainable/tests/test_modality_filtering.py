"""Verify per-modality bandpass filtering (no EDF / data needed).

Builds a synthetic two-channel recording (``EEG`` and ``EMG``), each a sum of a
10 Hz and a 50 Hz sine, and checks that ``bandpass_filter_by_modality`` keeps
the 50 Hz component on the EMG channel (band 10-60 Hz) but removes it on the
EEG channel (band 0.3-35 Hz), while 10 Hz survives on both. Also checks the
modality inference and the cache-key collapse helper.

Run::

    python -m Cebra_explainable.tests.test_modality_filtering
"""

from __future__ import annotations

import numpy as np


def _band_power(x: np.ndarray, sfreq: float, f0: float, half_bw: float = 2.0) -> float:
    from scipy.signal import welch
    freqs, psd = welch(x, fs=sfreq, nperseg=int(sfreq * 4))
    mask = (freqs >= f0 - half_bw) & (freqs <= f0 + half_bw)
    return float(psd[mask].sum())


def test_modality_filtering() -> None:
    import mne
    from Cebra_explainable.preprocessing.preprocessing import (
        bandpass_filter_by_modality,
        infer_modality,
    )

    # --- modality inference --------------------------------------------------
    assert infer_modality("EEG") == "eeg"
    assert infer_modality("EEG(sec)") == "eeg"
    assert infer_modality("EOG(L)") == "eog"
    assert infer_modality("EMG") == "emg"

    # --- synthetic raw: EEG + EMG, each 10 Hz + 50 Hz ------------------------
    sfreq = 128.0
    t = np.arange(int(sfreq * 60)) / sfreq            # 60 s
    sig = np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 50 * t)
    data = np.vstack([sig, sig])                       # (2, n)
    info = mne.create_info(["EEG", "EMG"], sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")

    bands = {"eeg": (0.3, 35.0), "eog": (0.3, 35.0), "emg": (10.0, 60.0)}
    bandpass_filter_by_modality(raw, bands)

    out = raw.get_data()
    eeg, emg = out[0], out[1]

    p10_eeg = _band_power(eeg, sfreq, 10.0)
    p50_eeg = _band_power(eeg, sfreq, 50.0)
    p10_emg = _band_power(emg, sfreq, 10.0)
    p50_emg = _band_power(emg, sfreq, 50.0)

    # 10 Hz survives on both channels.
    assert p10_eeg > 0.1 * p50_emg, f"10 Hz lost on EEG: {p10_eeg}"
    assert p10_emg > 0.1 * p50_emg, f"10 Hz lost on EMG: {p10_emg}"
    # 50 Hz removed on EEG (35 Hz low-pass) but retained on EMG (60 Hz).
    assert p50_eeg < 0.01 * p50_emg, (
        f"50 Hz not removed on EEG: eeg={p50_eeg:.3e} emg={p50_emg:.3e}"
    )
    assert p50_emg > 0.5 * p10_emg, f"50 Hz lost on EMG: {p50_emg}"
    print(f"OK: 50Hz EEG={p50_eeg:.3e} (suppressed) vs EMG={p50_emg:.3e} (kept); "
          f"10Hz EEG={p10_eeg:.3e} EMG={p10_emg:.3e}")


def test_cache_key_collapse() -> None:
    from Cebra_explainable.preprocessing.dataloader import _resolve_bands_in_use

    bands = {"eeg": (0.3, 35.0), "eog": (0.3, 35.0), "emg": (10.0, 60.0)}
    # EEG-only -> single band -> None (legacy cache key preserved).
    assert _resolve_bands_in_use(["EEG", "EEG(sec)"], None, bands, None) is None
    # modality_bands off -> None.
    assert _resolve_bands_in_use(["EEG", "EMG"], None, None, None) is None
    # EEG + EMG -> two distinct bands -> dict (new cache namespace).
    got = _resolve_bands_in_use(["EEG", "EMG"], None, bands, None)
    assert got is not None and "emg" in got and "eeg" in got, got
    # explicit override reclassifies a channel.
    got2 = _resolve_bands_in_use(["EEG", "X1"], None, bands, {"X1": "emg"})
    assert got2 is not None and "emg" in got2, got2
    print("OK: cache-key collapse:", got)


if __name__ == "__main__":
    test_modality_filtering()
    test_cache_key_collapse()
    print("ALL PASSED")
