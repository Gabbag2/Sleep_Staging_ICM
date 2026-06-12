"""Build the (X, y, subject_ids) dataset from SHHS EDF + NSRR XML pairs.

Layout assumed under ``data_dir``::

    data_dir/edfs/shhs1/shhs1-<id>.edf
    data_dir/edfs/shhs2/shhs2-<id>.edf
    data_dir/annotations-events-nsrr/shhs1/shhs1-<id>-nsrr.xml
    data_dir/annotations-events-nsrr/shhs2/shhs2-<id>-nsrr.xml

Pipeline per recording:
  1. preprocess_recording() -> (n_channels, n_samples) at target sfreq
  2. select_channels()      -> reorder + zero-fill missing -> fixed shape
  3. derive n_epochs from the recording length, build a per-epoch label array
     from the NSRR XML (Stages|Stages events; Duration expanded per epoch)
  4. drop epochs whose label is missing/unknown

The dataset is concatenated across subjects; subject_ids enables a
subject-wise (group) train/test split.
"""

from __future__ import annotations

import glob
import os
import xml.etree.ElementTree as ET
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

from ..utils import get_logger, select_channels
from .cache import cache_key, cache_path, edf_mtime, load_cached, save_cached
from .features import FEATURE_NAMES, extract_features_batch
from .preprocessing import infer_modality, preprocess_recording

logger = get_logger(__name__)

# SHHS / NSRR EventConcept stage codes -> 5-class AASM labels.
# Wake/N1/N2/N3/REM with N4 merged into N3. Anything else (Unscored/9, ...) -> -1.
SHHS_STAGE_TO_INT = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 4}


def _resolve_bands_in_use(
    channels: Sequence[str],
    fallback_channels: Optional[Mapping[str, str]],
    modality_bands: Optional[Mapping[str, Tuple[float, float]]],
    channel_modalities: Optional[Mapping[str, str]],
) -> Optional[dict]:
    """Cache-key contribution for per-modality filtering.

    Returns the ``{modality: [l, h]}`` bands that will actually be applied to
    the channels in use — but only when more than one distinct band is in play.
    When modality filtering is off, or every channel resolves to the same band
    (e.g. EEG-only), returns ``None`` so the cache key is identical to the
    legacy single-band path (existing caches stay valid).
    """
    if not modality_bands:
        return None
    names = list(channels)
    if fallback_channels:
        for fb in fallback_channels.values():
            if fb and fb not in names:
                names.append(fb)
    overrides = channel_modalities or {}
    eeg_band = modality_bands.get("eeg")
    used: dict[str, tuple] = {}
    for ch in names:
        mod = overrides.get(ch) or infer_modality(ch)
        band = modality_bands.get(mod, eeg_band)
        if band is not None:
            used[mod] = tuple(band)
    if len(set(used.values())) <= 1:
        return None
    return {k: list(v) for k, v in sorted(used.items())}


def _subject_id_from_edf(path: str) -> str:
    """``.../edfs/shhs1/shhs1-200001.edf`` -> ``shhs1-200001``."""
    return os.path.splitext(os.path.basename(path))[0]


def _annotation_path_for(edf_path: str) -> str:
    """Map an EDF path to its paired NSRR XML annotation path.

    ``.../edfs/shhsN/shhsN-XXXXX.edf``
        -> ``.../annotations-events-nsrr/shhsN/shhsN-XXXXX-nsrr.xml``
    """
    sid = _subject_id_from_edf(edf_path)
    visit_dir = os.path.basename(os.path.dirname(edf_path))  # "shhs1" or "shhs2"
    data_dir = os.path.dirname(os.path.dirname(os.path.dirname(edf_path)))
    return os.path.join(
        data_dir, "annotations-events-nsrr", visit_dir, f"{sid}-nsrr.xml"
    )


def load_hypnogram_xml(
    path: str, n_epochs: int, epoch_seconds: float = 30.0
) -> np.ndarray:
    """Parse NSRR XML and return a (n_epochs,) int64 label array.

    Keeps only ``<ScoredEvent>`` blocks whose ``<EventType>`` is
    ``Stages|Stages``. Each event spans ``Duration`` seconds starting at
    ``Start``; we expand it into per-epoch labels by filling
    ``labels[round(start/epoch) : round((start+duration)/epoch)]``.
    Missing / unknown stages stay at ``-1`` and are dropped downstream.
    """
    labels = np.full(n_epochs, -1, dtype=np.int64)
    root = ET.parse(path).getroot()
    for ev in root.iter("ScoredEvent"):
        etype = ev.findtext("EventType") or ""
        if etype != "Stages|Stages":
            continue
        concept = ev.findtext("EventConcept") or ""
        try:
            code = int(concept.rsplit("|", 1)[-1])
        except ValueError:
            continue
        mapped = SHHS_STAGE_TO_INT.get(code, -1)
        if mapped < 0:
            continue
        try:
            start = float(ev.findtext("Start") or "nan")
            duration = float(ev.findtext("Duration") or "nan")
        except ValueError:
            continue
        if not (np.isfinite(start) and np.isfinite(duration)) or duration <= 0:
            continue
        i0 = int(round(start / epoch_seconds))
        i1 = int(round((start + duration) / epoch_seconds))
        i0 = max(0, i0)
        i1 = min(n_epochs, i1)
        if i1 > i0:
            labels[i0:i1] = mapped
    return labels


def epoch_recording(
    data: np.ndarray, sfreq: float, n_epochs: int, epoch_seconds: float = 30.0
) -> np.ndarray:
    """Cut (n_channels, n_samples) into (n_epochs, n_channels, samples_per_epoch).

    Truncates to min(n_epochs, available) so we always align with the
    hypnogram length.
    """
    samples_per_epoch = int(round(epoch_seconds * sfreq))
    available = data.shape[1] // samples_per_epoch
    n = min(n_epochs, available)
    data = data[:, : n * samples_per_epoch]
    epochs = data.reshape(data.shape[0], n, samples_per_epoch).transpose(1, 0, 2)
    return epochs.astype(np.float32)


def _stack_context(
    X: np.ndarray, window: int, bidirectional: bool = False
) -> np.ndarray:
    """Temporal context stacking, replication-padded at the edges.

    Causal mode (default, ``bidirectional=False``):
        output[t] = concat(X[t-w], ..., X[t-1], X[t]) — past-only, edge-padded
        at the start. Last-axis dim becomes ``K * (window + 1)``.

    Bidirectional mode (``bidirectional=True``):
        output[t] = concat(X[t-w], ..., X[t-1], X[t], X[t+1], ..., X[t+w]) —
        symmetric, edge-padded at BOTH ends. Last-axis dim becomes
        ``K * (2 * window + 1)``. Breaks causality; only valid for offline
        scoring where future epochs are available.

    Parameters
    ----------
    X : (n_epochs, C, K) — one subject's epoch sequence, already z-scored.
    window : int >= 0. 0 -> no-op (returns X unchanged).
    bidirectional : bool. Whether to also stack `window` future epochs.

    Returns
    -------
    (n_epochs, C, K * (window + 1))           float32 if causal, or
    (n_epochs, C, K * (2 * window + 1))       float32 if bidirectional.
    n_epochs is preserved so the label array `y` does not need to change.

    NOTE: must be called per-subject so neither past nor future bridges
    recordings.
    """
    if window <= 0:
        return X
    n = X.shape[0]
    if bidirectional:
        padded = np.pad(X, ((window, window), (0, 0), (0, 0)), mode="edge")
        blocks = [padded[i: i + n] for i in range(2 * window + 1)]
    else:
        padded = np.pad(X, ((window, 0), (0, 0), (0, 0)), mode="edge")
        blocks = [padded[i: i + n] for i in range(window + 1)]
    return np.concatenate(blocks, axis=-1).astype(np.float32)


def _process_one_edf(
    edf_path: str,
    xml_path: str,
    channels: Sequence[str],
    use_raw: bool,
    use_features: bool,
    per_subject_zscore: bool,
    raw_feature_balance: bool,
    context_window: int = 0,
    bidirectional_context: bool = False,
    l_freq: float = 0.3,
    h_freq: float = 35.0,
    sfreq: float = 128.0,
    epoch_seconds: float = 30.0,
    fallback_channels: Optional[Mapping[str, str]] = None,
    modality_bands: Optional[Mapping[str, Tuple[float, float]]] = None,
    channel_modalities: Optional[Mapping[str, str]] = None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Build one subject's (X, y, sid) from its EDF + NSRR XML pair.

    Top-level (not nested) so it can be pickled by `joblib.Parallel`.
    Pure function — no global state, fully reproducible from its args
    plus the file contents.
    """
    sid = _subject_id_from_edf(edf_path)
    data, ch_names, actual_sfreq = preprocess_recording(
        edf_path, channels=channels,
        l_freq=l_freq, h_freq=h_freq, sfreq=sfreq,
        fallback_channels=fallback_channels,
        modality_bands=modality_bands,
        channel_modalities=channel_modalities,
    )
    data = select_channels(
        data, ch_names, channels,
        fallback=fallback_channels, logger=logger,
    )

    samples_per_epoch = int(round(epoch_seconds * actual_sfreq))
    n_epochs_avail = data.shape[1] // samples_per_epoch
    labels = load_hypnogram_xml(
        xml_path, n_epochs=n_epochs_avail, epoch_seconds=epoch_seconds,
    )

    epochs = epoch_recording(
        data, actual_sfreq, n_epochs=len(labels), epoch_seconds=epoch_seconds,
    )
    labels = labels[: epochs.shape[0]]
    keep = labels >= 0
    epochs, labels = epochs[keep], labels[keep]

    raw_block = epochs if use_raw else None

    feat_block = None
    if use_features:
        feat_block = extract_features_batch(epochs, actual_sfreq)
        if per_subject_zscore:
            mean = feat_block.mean(axis=0, keepdims=True)
            std = feat_block.std(axis=0, keepdims=True) + 1e-8
            feat_block = ((feat_block - mean) / std).astype(np.float32)

    if raw_block is not None and feat_block is not None:
        if raw_feature_balance:
            scale = float(np.sqrt(raw_block.shape[-1] / feat_block.shape[-1]))
            raw_block = (raw_block / scale).astype(np.float32)
        X = np.concatenate([raw_block, feat_block], axis=-1)
    elif feat_block is not None:
        X = feat_block
    else:
        X = raw_block

    X = _stack_context(X, context_window, bidirectional=bidirectional_context)

    return X.astype(np.float32), labels.astype(np.int64), sid


def _process_or_load(
    edf_path: str,
    xml_path: str,
    channels: Sequence[str],
    use_raw: bool,
    use_features: bool,
    per_subject_zscore: bool,
    raw_feature_balance: bool,
    context_window: int,
    bidirectional_context: bool,
    cache_dir: Optional[str],
    key: Optional[str],
    l_freq: float = 0.3,
    h_freq: float = 35.0,
    sfreq: float = 128.0,
    epoch_seconds: float = 30.0,
    fallback_channels: Optional[Mapping[str, str]] = None,
    modality_bands: Optional[Mapping[str, Tuple[float, float]]] = None,
    channel_modalities: Optional[Mapping[str, str]] = None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Cache-aware wrapper around `_process_one_edf` (single-pass mode).

    Returns the full ``(X, y, sid)`` tuple — used only when ``cache_dir``
    is None. For SHHS-scale data the two-pass path (`_build_to_cache` +
    streaming aggregation in `build_dataset`) is preferred.
    """
    sid = _subject_id_from_edf(edf_path)
    if cache_dir is not None and key is not None:
        path = cache_path(cache_dir, key, sid)
        cached = load_cached(path)
        if cached is not None:
            X, y, sid_ = cached
            return X, y, sid_

    logger.info("[dataset] building %s", sid)
    X, y, sid = _process_one_edf(
        edf_path, xml_path, channels,
        use_raw, use_features, per_subject_zscore, raw_feature_balance,
        context_window=context_window,
        bidirectional_context=bidirectional_context,
        l_freq=l_freq, h_freq=h_freq, sfreq=sfreq,
        epoch_seconds=epoch_seconds,
        fallback_channels=fallback_channels,
        modality_bands=modality_bands,
        channel_modalities=channel_modalities,
    )
    if cache_dir is not None and key is not None:
        save_cached(cache_path(cache_dir, key, sid), X, y, sid)
    return X, y, sid


def _build_to_cache(
    edf_path: str,
    xml_path: str,
    channels: Sequence[str],
    use_raw: bool,
    use_features: bool,
    per_subject_zscore: bool,
    raw_feature_balance: bool,
    context_window: int,
    bidirectional_context: bool,
    cache_dir: str,
    key: str,
    l_freq: float = 0.3,
    h_freq: float = 35.0,
    sfreq: float = 128.0,
    epoch_seconds: float = 30.0,
    fallback_channels: Optional[Mapping[str, str]] = None,
    modality_bands: Optional[Mapping[str, Tuple[float, float]]] = None,
    channel_modalities: Optional[Mapping[str, str]] = None,
) -> str:
    """Pass-1 worker: write the subject's cache file, return only its ``sid``.

    The full ``(X, y)`` arrays are local to this function and go out of
    scope on return — joblib never has to serialise them back to the
    parent. That's what keeps Pass 1's per-worker peak bounded to roughly
    (MNE working set + one subject's epochs), independent of how many
    subjects the worker processes.

    If the cache file already exists the function short-circuits and
    returns immediately, so a re-run after an OOM resumes where it
    stopped without re-processing finished subjects.
    """
    sid = _subject_id_from_edf(edf_path)
    path = cache_path(cache_dir, key, sid)
    if os.path.exists(path):
        return sid

    logger.info("[dataset] building %s", sid)
    X, y, sid = _process_one_edf(
        edf_path, xml_path, channels,
        use_raw, use_features, per_subject_zscore, raw_feature_balance,
        context_window=context_window,
        bidirectional_context=bidirectional_context,
        l_freq=l_freq, h_freq=h_freq, sfreq=sfreq,
        epoch_seconds=epoch_seconds,
        fallback_channels=fallback_channels,
        modality_bands=modality_bands,
        channel_modalities=channel_modalities,
    )
    save_cached(path, X, y, sid)
    return sid


def build_dataset(
    data_dir: str,
    channels: Sequence[str],
    use_raw: bool = False,
    use_features: bool = False,
    per_subject_zscore: bool = True,
    raw_feature_balance: bool = False,
    context_window: int = 0,
    bidirectional_context: bool = False,
    cache_dir: Optional[str] = None,
    n_jobs: int = 1,
    l_freq: float = 0.3,
    h_freq: float = 35.0,
    sfreq: float = 128.0,
    epoch_seconds: float = 30.0,
    fallback_channels: Optional[Mapping[str, str]] = None,
    modality_bands: Optional[Mapping[str, Tuple[float, float]]] = None,
    channel_modalities: Optional[Mapping[str, str]] = None,
    max_subjects: int = -1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate all (EDF, NSRR-XML) pairs found under ``data_dir``.

    Walks ``data_dir/edfs/shhs1/*.edf`` and ``data_dir/edfs/shhs2/*.edf``.

    Returns
    -------
    X : (N, n_channels, K) float32  -- K depends on use_raw / use_features flags
    y : (N,) int64 sleep-stage labels
    subject_ids : (N,) str — one entry per epoch (for group splits)
    """
    if not (use_raw or use_features):
        raise ValueError(
            "build_dataset needs use_raw or use_features (or both) to be True"
        )

    edfs: list[str] = []
    for visit in ("shhs1", "shhs2"):
        edfs.extend(sorted(glob.glob(os.path.join(data_dir, "edfs", visit, "*.edf"))))
    if not edfs:
        raise FileNotFoundError(
            f"No EDF files found under {data_dir}\\edfs\\shhs1 or shhs2"
        )

    pairs: list[Tuple[str, str]] = []
    for edf in edfs:
        xml = _annotation_path_for(edf)
        if not os.path.exists(xml):
            logger.warning("No NSRR XML for %s -> skipped", edf)
            continue
        pairs.append((edf, xml))

    if max_subjects is not None and max_subjects > 0 and len(pairs) > max_subjects:
        logger.info("[dataset] capping subjects: %d -> %d (max_subjects)",
                    len(pairs), max_subjects)
        pairs = pairs[:max_subjects]

    key: Optional[str] = None
    if cache_dir is not None:
        key = cache_key({
            "channels": list(channels),
            "fallback_channels": dict(fallback_channels) if fallback_channels else None,
            "use_raw": use_raw,
            "use_features": use_features,
            "feature_names": list(FEATURE_NAMES) if use_features else None,
            "per_subject_zscore": per_subject_zscore,
            "raw_feature_balance": raw_feature_balance,
            "context_window": context_window,
            "bidirectional_context": bidirectional_context,
            "l_freq": l_freq,
            "h_freq": h_freq,
            "modality_bands": _resolve_bands_in_use(
                channels, fallback_channels, modality_bands, channel_modalities),
            "sfreq": sfreq,
            "epoch_seconds": epoch_seconds,
            "edf_mtime": {os.path.basename(p): edf_mtime(p) for p, _ in pairs},
            "xml_mtime": {os.path.basename(x): edf_mtime(x) for _, x in pairs},
        })
        os.makedirs(os.path.join(cache_dir, key), exist_ok=True)
        logger.info("[cache] dir=%s  key=%s", cache_dir, key)

    logger.info("[dataset] %d subjects, n_jobs=%s, cache=%s",
                len(pairs), n_jobs, "on" if cache_dir else "off")

    common_kwargs = dict(
        l_freq=l_freq, h_freq=h_freq, sfreq=sfreq,
        epoch_seconds=epoch_seconds,
        fallback_channels=fallback_channels,
        modality_bands=modality_bands,
        channel_modalities=channel_modalities,
    )

    # === Two-pass via cache (memory-safe for SHHS-scale) ====================
    # Pass 1: workers compute (X, y) for each subject, save to cache,
    # return only the `sid` string. The parent never holds more than a
    # list of sids -> bounded memory regardless of subject count.
    # Pass 2: parent reads cache files sequentially into a preallocated
    # output array. No np.concatenate doubling.
    if cache_dir is not None and key is not None:
        pass1_args = (
            channels, use_raw, use_features,
            per_subject_zscore, raw_feature_balance,
            context_window, bidirectional_context,
            cache_dir, key,
        )
        if n_jobs == 1:
            built_sids: list[str] = [
                _build_to_cache(edf, xml, *pass1_args, **common_kwargs)
                for edf, xml in pairs
            ]
        else:
            from joblib import Parallel, delayed
            built_sids = Parallel(n_jobs=n_jobs, verbose=5)(
                delayed(_build_to_cache)(
                    edf, xml, *pass1_args, **common_kwargs,
                )
                for edf, xml in pairs
            )

        # ---- Pass 2: stream cache -> preallocated output -------------------
        logger.info("[dataset] Pass 2: aggregating %d cache files", len(built_sids))
        # 2a. Discover sizes + shape (only metadata is loaded here)
        summaries: list[Tuple[str, int, Tuple[int, ...]]] = []
        feat_shape: Optional[Tuple[int, ...]] = None
        for sid in built_sids:
            with np.load(cache_path(cache_dir, key, sid), allow_pickle=False) as f:
                n_epochs = int(f["y"].shape[0])
                shape = tuple(f["X"].shape[1:])
            if feat_shape is None:
                feat_shape = shape
            elif shape != feat_shape:
                raise RuntimeError(
                    f"[dataset] feature shape mismatch: {sid} {shape} != {feat_shape}"
                )
            summaries.append((sid, n_epochs, shape))
        total = sum(n for _, n, _ in summaries)
        if total == 0 or feat_shape is None:
            raise RuntimeError("[dataset] aggregation found 0 epochs across all subjects")

        # 2b. Preallocate
        X = np.empty((total, *feat_shape), dtype=np.float32)
        y = np.empty(total, dtype=np.int64)
        subject_ids = np.empty(total, dtype=object)

        # 2c. Stream cache files into the slots, free per-subject memory each step
        i = 0
        for k, (sid, n, _) in enumerate(summaries):
            with np.load(cache_path(cache_dir, key, sid), allow_pickle=False) as f:
                X[i:i + n] = f["X"]
                y[i:i + n] = f["y"]
            subject_ids[i:i + n] = sid
            i += n
            if (k + 1) % 500 == 0 or (k + 1) == len(summaries):
                logger.info(
                    "[dataset] Pass 2: %d/%d subjects aggregated",
                    k + 1, len(summaries),
                )
    else:
        # === No cache -> original single-pass behaviour ======================
        # Memory grows linearly with subject count + concat doubling at the end.
        # Set `cache_dir` for SHHS-scale runs to enable the two-pass path above.
        if n_jobs == 1:
            results = [
                _process_or_load(edf, xml, channels, use_raw, use_features,
                                 per_subject_zscore, raw_feature_balance,
                                 context_window, bidirectional_context,
                                 cache_dir, key, **common_kwargs)
                for edf, xml in pairs
            ]
        else:
            from joblib import Parallel, delayed
            results = Parallel(n_jobs=n_jobs, verbose=5)(
                delayed(_process_or_load)(
                    edf, xml, channels, use_raw, use_features,
                    per_subject_zscore, raw_feature_balance,
                    context_window, bidirectional_context,
                    cache_dir, key, **common_kwargs,
                )
                for edf, xml in pairs
            )

        Xs = [r[0] for r in results]
        ys = [r[1] for r in results]
        sids = [np.array([r[2]] * len(r[1])) for r in results]
        for r in results:
            logger.info("  -> %s : %d epochs (shape=%s)", r[2], len(r[1]), r[0].shape[1:])
        X = np.concatenate(Xs, axis=0)
        y = np.concatenate(ys, axis=0)
        subject_ids = np.concatenate(sids, axis=0)

    logger.info(
        "[dataset] total: X=%s  y=%s  subjects=%d  use_raw=%s  use_features=%s  "
        "per_subject_zscore=%s  raw_feature_balance=%s",
        X.shape, y.shape, len(set(subject_ids.tolist())),
        use_raw, use_features,
        per_subject_zscore and use_features,
        raw_feature_balance and use_raw and use_features,
    )
    return X, y, subject_ids


def subject_wise_split(
    subject_ids: np.ndarray, test_size: float = 0.3, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Group split: returns boolean masks (train_mask, test_mask)."""
    from sklearn.model_selection import GroupShuffleSplit

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(subject_ids, groups=subject_ids))
    train_mask = np.zeros(len(subject_ids), dtype=bool)
    test_mask = np.zeros(len(subject_ids), dtype=bool)
    train_mask[train_idx] = True
    test_mask[test_idx] = True
    return train_mask, test_mask


# ---------------------------------------------------------------------------
# Memory-efficient path: build cache only, split at the sid level, aggregate
# each split independently. Lets the caller hold one split's X in RAM at a
# time instead of the full dataset plus split copies.
# ---------------------------------------------------------------------------

def build_cache_only(
    data_dir: str,
    channels: Sequence[str],
    cache_dir: str,
    use_raw: bool = False,
    use_features: bool = False,
    per_subject_zscore: bool = True,
    raw_feature_balance: bool = False,
    context_window: int = 0,
    bidirectional_context: bool = False,
    n_jobs: int = 1,
    l_freq: float = 0.3,
    h_freq: float = 35.0,
    sfreq: float = 128.0,
    epoch_seconds: float = 30.0,
    fallback_channels: Optional[Mapping[str, str]] = None,
    modality_bands: Optional[Mapping[str, Tuple[float, float]]] = None,
    channel_modalities: Optional[Mapping[str, str]] = None,
    max_subjects: int = -1,
) -> Tuple[list[str], str, str]:
    """Pass-1 only: write every subject's cache file. No aggregation.

    Returns
    -------
    sids : list of subject ids in deterministic iteration order
           (sorted shhs1 then sorted shhs2).
    cache_dir : echoed back so the caller can address files.
    key : the per-config cache hash (subdir under cache_dir).
    """
    if not (use_raw or use_features):
        raise ValueError(
            "build_cache_only needs use_raw or use_features (or both) to be True"
        )
    if cache_dir is None:
        raise ValueError("build_cache_only requires cache_dir to be set")

    edfs: list[str] = []
    for visit in ("shhs1", "shhs2"):
        edfs.extend(sorted(glob.glob(os.path.join(data_dir, "edfs", visit, "*.edf"))))
    if not edfs:
        raise FileNotFoundError(
            f"No EDF files found under {data_dir}\\edfs\\shhs1 or shhs2"
        )

    pairs: list[Tuple[str, str]] = []
    for edf in edfs:
        xml = _annotation_path_for(edf)
        if not os.path.exists(xml):
            logger.warning("No NSRR XML for %s -> skipped", edf)
            continue
        pairs.append((edf, xml))

    if max_subjects is not None and max_subjects > 0 and len(pairs) > max_subjects:
        logger.info("[dataset] capping subjects: %d -> %d (max_subjects)",
                    len(pairs), max_subjects)
        pairs = pairs[:max_subjects]

    key = cache_key({
        "channels": list(channels),
        "fallback_channels": dict(fallback_channels) if fallback_channels else None,
        "use_raw": use_raw,
        "use_features": use_features,
        "feature_names": list(FEATURE_NAMES) if use_features else None,
        "per_subject_zscore": per_subject_zscore,
        "raw_feature_balance": raw_feature_balance,
        "context_window": context_window,
        "bidirectional_context": bidirectional_context,
        "l_freq": l_freq,
        "h_freq": h_freq,
        "modality_bands": _resolve_bands_in_use(
            channels, fallback_channels, modality_bands, channel_modalities),
        "sfreq": sfreq,
        "epoch_seconds": epoch_seconds,
        "edf_mtime": {os.path.basename(p): edf_mtime(p) for p, _ in pairs},
        "xml_mtime": {os.path.basename(x): edf_mtime(x) for _, x in pairs},
    })
    os.makedirs(os.path.join(cache_dir, key), exist_ok=True)
    logger.info("[cache] dir=%s  key=%s", cache_dir, key)
    logger.info("[dataset] Pass 1: build cache for %d subjects, n_jobs=%s",
                len(pairs), n_jobs)

    common_kwargs = dict(
        l_freq=l_freq, h_freq=h_freq, sfreq=sfreq,
        epoch_seconds=epoch_seconds,
        fallback_channels=fallback_channels,
        modality_bands=modality_bands,
        channel_modalities=channel_modalities,
    )
    pass1_args = (
        channels, use_raw, use_features,
        per_subject_zscore, raw_feature_balance,
        context_window, bidirectional_context,
        cache_dir, key,
    )
    if n_jobs == 1:
        built_sids: list[str] = [
            _build_to_cache(edf, xml, *pass1_args, **common_kwargs)
            for edf, xml in pairs
        ]
    else:
        from joblib import Parallel, delayed
        built_sids = Parallel(n_jobs=n_jobs, verbose=5)(
            delayed(_build_to_cache)(
                edf, xml, *pass1_args, **common_kwargs,
            )
            for edf, xml in pairs
        )
    return built_sids, cache_dir, key


def split_unique_subjects(
    sids: Sequence[str], test_size: float = 0.3, seed: int = 42
) -> Tuple[list[str], list[str]]:
    """Subject-level analogue of `subject_wise_split`.

    Wraps ``GroupShuffleSplit`` on a list of unique sid strings. Returns
    ``(train_sids, test_sids)`` lists. Deterministic for a given
    (sids, test_size, seed) — and crucially produces the same partition
    as the old per-epoch ``subject_wise_split`` because sklearn picks
    groups, not rows.
    """
    from sklearn.model_selection import GroupShuffleSplit

    sids_arr = np.asarray(list(sids))
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    # GroupShuffleSplit just needs a same-length array as X; values don't matter.
    train_idx, test_idx = next(splitter.split(sids_arr, groups=sids_arr))
    return sids_arr[train_idx].tolist(), sids_arr[test_idx].tolist()


def aggregate_subjects(
    sids: Sequence[str], cache_dir: str, key: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream the cache files for `sids` into a preallocated (X, y, sids) tuple.

    Peak RAM ≈ sizeof(output X) + one subject. The full dataset is never
    materialised; only the requested subset.
    """
    if not sids:
        raise ValueError("aggregate_subjects called with empty sid list")

    # --- 1. Metadata pass: total epochs + feature shape (no data load) -----
    summaries: list[Tuple[str, int, Tuple[int, ...]]] = []
    feat_shape: Optional[Tuple[int, ...]] = None
    for sid in sids:
        with np.load(cache_path(cache_dir, key, sid), allow_pickle=False) as f:
            n_epochs = int(f["y"].shape[0])
            shape = tuple(f["X"].shape[1:])
        if feat_shape is None:
            feat_shape = shape
        elif shape != feat_shape:
            raise RuntimeError(
                f"feature shape mismatch: {sid} {shape} != {feat_shape}"
            )
        summaries.append((sid, n_epochs, shape))
    total = sum(n for _, n, _ in summaries)
    if total == 0 or feat_shape is None:
        raise RuntimeError("aggregate_subjects: 0 epochs across all subjects")

    # --- 2. Preallocate -----------------------------------------------------
    X = np.empty((total, *feat_shape), dtype=np.float32)
    y = np.empty(total, dtype=np.int64)
    subject_ids = np.empty(total, dtype=object)

    # --- 3. Stream-copy each subject; the per-subject array dies at the `with` exit
    i = 0
    for k, (sid, n, _) in enumerate(summaries):
        with np.load(cache_path(cache_dir, key, sid), allow_pickle=False) as f:
            X[i:i + n] = f["X"]
            y[i:i + n] = f["y"]
        subject_ids[i:i + n] = sid
        i += n
        if (k + 1) % 500 == 0 or (k + 1) == len(summaries):
            logger.info(
                "[aggregate] %d/%d subjects (epochs so far: %d)",
                k + 1, len(summaries), i,
            )
    return X, y, subject_ids
