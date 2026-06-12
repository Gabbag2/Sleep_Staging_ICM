"""End-to-end latent-space stage: data -> CEBRA -> embeddings (+ plots).

Returns a dict with everything downstream stages need (embeddings, labels,
subject ids per split). Saves the trained CEBRA model and the plots to
the configured output directory.
"""

from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np

from ..model.Cebra import build_cebra, embed, save_cebra, train_cebra
from ..metrics.visualisation import (
    plot_cebra_loss,
    plot_embedding_2d_time,
    plot_embedding_3d,
    project_to_2d,
)
from ..preprocessing.dataloader import (
    aggregate_subjects,
    build_cache_only,
    build_dataset,
    split_unique_subjects,
    subject_wise_split,
)
from ..utils import get_logger, seed_everything

logger = get_logger(__name__)


def _first_n_subject_mask(sids: np.ndarray, max_subjects: int) -> np.ndarray:
    """Boolean mask keeping epochs of the first ``max_subjects`` subjects.

    Subjects are kept in order of first appearance in ``sids``. ``<= 0``
    keeps everyone (mask all-True), so it's a no-op for the default config.
    """
    if max_subjects is None or int(max_subjects) <= 0:
        return np.ones(len(sids), dtype=bool)
    _, first_idx = np.unique(sids, return_index=True)
    keep = sids[np.sort(first_idx)][:int(max_subjects)]
    return np.isin(sids, keep)


def run_latent_space(config: Dict[str, Any]) -> Dict[str, Any]:
    seed_everything(config.get("seed", 42))
    out_dir = config["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    cache_dir = config.get("cache_dir", None)
    seed = int(config.get("seed", 42))
    test_size = float(config.get("test_size", 0.3))
    val_size = float(config.get("val_size", 0.0))

    if cache_dir is None:
        # No cache -> fall back to the legacy single-array path. Memory hungry;
        # only safe for small datasets. SHHS-scale runs MUST set cache_dir.
        logger.warning(
            "[latent] cache_dir is unset; using legacy build_dataset (peak RAM ~2.5x dataset)"
        )
        X, y, subject_ids = build_dataset(
            data_dir=config["data_dir"],
            channels=config["channels"],
            use_raw=config.get("use_raw", False),
            use_features=config.get("use_features", False),
            per_subject_zscore=config.get("per_subject_zscore", True),
            raw_feature_balance=config.get("raw_feature_balance", False),
            context_window=config.get("context_window", 0),
            bidirectional_context=config.get("bidirectional_context", False),
            cache_dir=None,
            n_jobs=config.get("n_jobs", 1),
            l_freq=config.get("bandpass_l_freq", 0.3),
            h_freq=config.get("bandpass_h_freq", 35.0),
            sfreq=config.get("resample_sfreq", 128.0),
            epoch_seconds=config.get("epoch_seconds", 30.0),
            fallback_channels=config.get("fallback_channels", None),
            channel_modalities=config.get("channel_modalities", None),
            modality_bands=config.get("modality_bands", None),
        )
        train_mask, test_mask = subject_wise_split(
            subject_ids, test_size=test_size, seed=seed,
        )
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        sids_train = subject_ids[train_mask]
        sids_test = subject_ids[test_mask]
        del X, y, subject_ids

        if val_size > 0.0:
            inner_train_mask, val_mask = subject_wise_split(
                sids_train, test_size=val_size, seed=seed + 1,
            )
            X_inner = X_train[inner_train_mask]
            y_inner = y_train[inner_train_mask]
            sids_inner = sids_train[inner_train_mask]
            X_val = X_train[val_mask]
            y_val = y_train[val_mask]
            sids_val = sids_train[val_mask]
        else:
            X_inner, y_inner, sids_inner = X_train, y_train, sids_train
            X_val = y_val = sids_val = None
        del X_train

        model = build_cebra(config.get("cebra", {}))
        train_cebra(model, X_inner, y_inner)
        emb_inner = embed(model, X_inner)
        emb_val = embed(model, X_val) if X_val is not None else None
        emb_test = embed(model, X_test)
        # Reconstruct full-train embedding without re-materialising X_train.
        if emb_val is not None:
            emb_train = np.concatenate([emb_inner, emb_val], axis=0)
            y_train_out = np.concatenate([y_inner, y_val], axis=0)
            sids_train_out = np.concatenate([sids_inner, sids_val], axis=0)
        else:
            emb_train = emb_inner
            y_train_out = y_inner
            sids_train_out = sids_inner
        y_train, sids_train = y_train_out, sids_train_out
    else:
        # === Pre-split aggregation =========================================
        # 1) Fill caches (workers return only sids; peak ~per-worker MNE state).
        # 2) Split at the unique-sid level -- deterministic, same partition as
        #    the old per-epoch subject_wise_split.
        # 3) Materialise one split at a time, embed, free. Peak ≈ max(split).
        all_sids, cache_dir, key = build_cache_only(
            data_dir=config["data_dir"],
            channels=config["channels"],
            cache_dir=cache_dir,
            use_raw=config.get("use_raw", False),
            use_features=config.get("use_features", False),
            per_subject_zscore=config.get("per_subject_zscore", True),
            raw_feature_balance=config.get("raw_feature_balance", False),
            context_window=config.get("context_window", 0),
            bidirectional_context=config.get("bidirectional_context", False),
            n_jobs=config.get("n_jobs", 1),
            l_freq=config.get("bandpass_l_freq", 0.3),
            h_freq=config.get("bandpass_h_freq", 35.0),
            sfreq=config.get("resample_sfreq", 128.0),
            epoch_seconds=config.get("epoch_seconds", 30.0),
            fallback_channels=config.get("fallback_channels", None),
            channel_modalities=config.get("channel_modalities", None),
            modality_bands=config.get("modality_bands", None),
        )
        unique_sids = sorted(set(all_sids))
        train_sids, test_sids = split_unique_subjects(
            unique_sids, test_size=test_size, seed=seed,
        )
        logger.info("[split] train subjects (%d): %s", len(train_sids), train_sids)
        logger.info("[split] test  subjects (%d): %s", len(test_sids), test_sids)

        if val_size > 0.0:
            inner_sids, val_sids = split_unique_subjects(
                train_sids, test_size=val_size, seed=seed + 1,
            )
            logger.info("[inner-split] CEBRA-train subjects (%d): %s",
                        len(inner_sids), inner_sids)
            logger.info("[inner-split] held-out val subjects (%d): %s",
                        len(val_sids), val_sids)
        else:
            inner_sids, val_sids = train_sids, []
            logger.info("[inner-split] disabled (val_size=0); pick_k will use leaky CV on the train pool")

        # --- inner split: build, train CEBRA, embed, free ------------------
        logger.info("[latent] aggregating inner-train (%d subjects)", len(inner_sids))
        X_inner, y_inner, sids_inner = aggregate_subjects(inner_sids, cache_dir, key)
        model = build_cebra(config.get("cebra", {}))
        train_cebra(model, X_inner, y_inner)
        emb_inner = embed(model, X_inner)
        del X_inner  # 15 GB freed before val/test are loaded

        # --- val: build, embed, free ---------------------------------------
        if val_sids:
            logger.info("[latent] aggregating val (%d subjects)", len(val_sids))
            X_val, y_val, sids_val = aggregate_subjects(val_sids, cache_dir, key)
            emb_val = embed(model, X_val)
            del X_val
        else:
            emb_val = y_val = sids_val = None

        # --- test: build, embed, free --------------------------------------
        logger.info("[latent] aggregating test (%d subjects)", len(test_sids))
        X_test, y_test, sids_test = aggregate_subjects(test_sids, cache_dir, key)
        emb_test = embed(model, X_test)
        del X_test

        # --- reconstruct emb_train without re-materialising X_train --------
        # embed() is per-epoch independent post-training, so
        #   concat(embed(X_inner), embed(X_val)) == embed(concat(X_inner, X_val))
        # which equals embed(X_train) bit-for-bit.
        if emb_val is not None:
            emb_train = np.concatenate([emb_inner, emb_val], axis=0)
            y_train = np.concatenate([y_inner, y_val], axis=0)
            sids_train = np.concatenate([sids_inner, sids_val], axis=0)
        else:
            emb_train = emb_inner
            y_train = y_inner
            sids_train = sids_inner

    # ---- 4. persist ---------------------------------------------------------
    save_cebra(model, os.path.join(out_dir, "cebra_model.pt"))
    np.savez(
        os.path.join(out_dir, "embeddings.npz"),
        emb_train=emb_train, y_train=y_train, sids_train=sids_train,
        emb_test=emb_test, y_test=y_test, sids_test=sids_test,
    )

    # ---- 5. visualise -------------------------------------------------------
    plot_cebra_loss(
        model,
        save_path=os.path.join(out_dir, "cebra_loss.png"),
    )

    # Cap how many subjects (nights) land in the embedding plots — hundreds of
    # subjects overlaid is an unreadable cloud. Subset to the first N subjects
    # *before* projecting, so PCA/UMAP is fit only on the points actually shown.
    # `embeddings.npz` and the returned dict keep the full arrays.
    plot_max_subjects = int(config.get("plot_max_subjects", -1))
    mask_tr = _first_n_subject_mask(sids_train, plot_max_subjects)
    mask_te = _first_n_subject_mask(sids_test, plot_max_subjects)
    emb_train_p, y_train_p, sids_train_p = emb_train[mask_tr], y_train[mask_tr], sids_train[mask_tr]
    emb_test_p, y_test_p, sids_test_p = emb_test[mask_te], y_test[mask_te], sids_test[mask_te]

    plot_embedding_3d(
        emb_train_p, y_train_p,
        save_path=os.path.join(out_dir, "embedding_train_3d.png"),
        title="CEBRA latent space (train, by stage, 3D)",
    )
    plot_embedding_3d(
        emb_test_p, y_test_p,
        save_path=os.path.join(out_dir, "embedding_test_3d.png"),
        title="CEBRA latent space (test, by stage, 3D)",
    )

    # 3D plots: X = neuron 1 (PC1), Y = neuron 2 (PC2), Z = elapsed time
    # within each recording. Each subject is one trajectory overlaid.
    proj_train_2d = project_to_2d(emb_train_p)
    proj_test_2d = project_to_2d(emb_test_p)
    plot_stride = int(config.get("plot_epoch_stride", 1))
    epoch_seconds = float(config.get("epoch_seconds", 30.0))
    plot_embedding_2d_time(
        proj_train_2d, y_train_p, sids_train_p,
        save_path=os.path.join(out_dir, "embedding_train_2d_time.png"),
        title="CEBRA latent space (train, 2 neurons + time, by stage)",
        draw_lines=False,
        epoch_stride=plot_stride,
        epoch_seconds=epoch_seconds,
    )
    plot_embedding_2d_time(
        proj_test_2d, y_test_p, sids_test_p,
        save_path=os.path.join(out_dir, "embedding_test_2d_time.png"),
        title="CEBRA latent space (test, 2 neurons + time, by stage)",
        draw_lines=False,
        epoch_stride=plot_stride,
        epoch_seconds=epoch_seconds,
    )

    return {
        "emb_train": emb_train, "y_train": y_train, "sids_train": sids_train,
        # Inner train (what CEBRA was actually fit on).
        "emb_inner": emb_inner, "y_inner": y_inner, "sids_inner": sids_inner,
        # Held-out val (subjects CEBRA never saw); used by pick_k.
        "emb_val": emb_val, "y_val": y_val, "sids_val": sids_val,
        # Held-out test (the real evaluation set).
        "emb_test": emb_test, "y_test": y_test, "sids_test": sids_test,
        "model": model,
    }
