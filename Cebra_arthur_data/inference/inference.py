"""Run the saved two-stage model (CEBRA + classifier) on new, label-free EDFs.

For every recording it produces two hypnograms:
  1. plain ``argmax`` — the most probable stage at each epoch;
  2. confidence-thresholded — epochs whose max class probability is below
     ``confidence_threshold`` are blanked out ("the model is not sure here").

Run from the directory that contains the package (same as training)::

    python -m Cebra_arthur_data.inference.inference --input /path/to/new_edfs
    python -m Cebra_arthur_data.inference.inference --input one_recording.edf

IMPORTANT: inference must use the SAME ``config.txt`` that produced the saved
model (channels, use_features, context_window, bidirectional_context, bandpass,
resample_sfreq, epoch_seconds). Those knobs set the per-epoch feature dimension;
CEBRA's ``transform`` will reject an input whose flattened width differs from the
one it was trained on.

Artifacts read from ``--model-dir`` (default = config ``output_dir``):
  - ``cebra_model.pt``      — the trained CEBRA (1st model), required.
  - ``classifier.joblib``   — the trained classifier (2nd model). If absent, it
    is refit from ``embeddings.npz`` (cheap, deterministic) and then saved.

Outputs (into ``--output``, default ``<output_dir>/inference``), per recording:
  - ``<stem>_hypnogram.png``    — argmax (top) vs confident-only (bottom)
  - ``<stem>_proba.png``        — per-stage probability over time
  - ``<stem>_predictions.csv``  — per-epoch predictions + confidence
"""

from __future__ import annotations

import argparse
import csv
import glob
import os

import matplotlib

matplotlib.use("Agg")  # headless server: render to file, never to a display

import numpy as np

from ..metrics.hypnogram import plot_hypnogram, plot_predicted_proba
from ..model.Cebra import embed, load_cebra
from ..pipeline.classification import _build_classifier
from ..pipeline.config import load_config
from ..preprocessing.dataloader import process_edf_for_inference
from ..utils import INT_TO_STAGE, get_logger, seed_everything

logger = get_logger(__name__)

# Sentinel for "below threshold / not scored". plot_hypnograms maps any label
# absent from INT_TO_STAGE to a gap, and we leave it blank in the CSV.
UNCERTAIN = -1


def _load_classifier(model_dir: str, config: dict):
    """Return the fitted 2nd-stage classifier.

    Prefers ``classifier.joblib`` (written by training). Falls back to refitting
    from ``embeddings.npz`` so inference works on older artifacts without
    retraining CEBRA, then caches the refit for next time.
    """
    import joblib

    clf_path = os.path.join(model_dir, "classifier.joblib")
    if os.path.exists(clf_path):
        logger.info("[inference] loading classifier from %s", clf_path)
        return joblib.load(clf_path)

    emb_path = os.path.join(model_dir, "embeddings.npz")
    if not os.path.exists(emb_path):
        raise FileNotFoundError(
            f"Neither {clf_path} nor {emb_path} found. Train the model first "
            "(python -m Cebra_arthur_data.pipeline.run)."
        )
    logger.info(
        "[inference] %s missing; refitting classifier from %s",
        os.path.basename(clf_path), emb_path,
    )
    data = np.load(emb_path, allow_pickle=True)
    name = config.get("classifier", "knn")
    clf, descr = _build_classifier(
        name, config,
        data["emb_train"], data["y_train"], data["sids_train"],
        None, None,
    )
    joblib.dump(clf, clf_path)
    logger.info("[inference] refit %s and cached to %s", descr, clf_path)
    return clf


def _discover_edfs(input_path: str) -> list[str]:
    if os.path.isdir(input_path):
        edfs = sorted(glob.glob(os.path.join(input_path, "*.edf")))
        if not edfs:
            raise FileNotFoundError(f"No .edf files found in {input_path}")
        return edfs
    if os.path.isfile(input_path):
        return [input_path]
    raise FileNotFoundError(f"--input path does not exist: {input_path}")


def _write_hypnogram_csv(
    path: str,
    y: np.ndarray,
    conf: np.ndarray,
    epoch_seconds: float,
) -> None:
    """One row per epoch: epoch, time_s, stage_int, stage, confidence.

    For the thresholded series, uncertain epochs carry ``stage_int = -1`` and a
    blank ``stage`` (the model was not confident enough to commit a stage).
    """
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "time_s", "stage_int", "stage", "confidence"])
        for i, (lab, c) in enumerate(zip(y, conf)):
            li = int(lab)
            w.writerow([
                i,
                int(round(i * epoch_seconds)),
                li,
                INT_TO_STAGE.get(li, ""),  # "" for UNCERTAIN (-1) / unknown
                f"{float(c):.4f}",
            ])


def run_inference(
    edf_path: str,
    model,
    clf,
    config: dict,
    out_dir: str,
    threshold: float,
) -> None:
    """Predict + plot one recording."""
    X, sid = process_edf_for_inference(
        edf_path,
        channels=config["channels"],
        use_raw=config.get("use_raw", False),
        use_features=config.get("use_features", True),
        per_subject_zscore=config.get("per_subject_zscore", True),
        raw_feature_balance=config.get("raw_feature_balance", False),
        context_window=config.get("context_window", 0),
        bidirectional_context=config.get("bidirectional_context", False),
        l_freq=config.get("bandpass_l_freq", 0.3),
        h_freq=config.get("bandpass_h_freq", 35.0),
        sfreq=config.get("resample_sfreq", 128.0),
        epoch_seconds=config.get("epoch_seconds", 30.0),
        fallback_channels=config.get("fallback_channels"),
    )
    logger.info("[inference] %s -> X %s", sid, X.shape)

    emb = embed(model, X)
    proba = clf.predict_proba(emb)
    classes = np.asarray(clf.classes_)

    conf = proba.max(axis=1)
    y_argmax = classes[proba.argmax(axis=1)]
    y_thr = y_argmax.copy()
    y_thr[conf < threshold] = UNCERTAIN

    coverage = float(np.mean(conf >= threshold))
    logger.info(
        "[inference] %s: %d epochs, confident (>=%.2f) coverage %.3f",
        sid, len(y_argmax), threshold, coverage,
    )

    epoch_seconds = config.get("epoch_seconds", 30.0)

    # ---- plot 1 + csv 1: plain argmax (every epoch gets a stage) -----------
    plot_hypnogram(
        y_argmax,
        save_path=os.path.join(out_dir, f"{sid}_argmax_hypnogram.png"),
        title="Predicted hypnogram — argmax",
        epoch_seconds=int(epoch_seconds),
        subject_id=sid,
        color="tab:orange",
    )
    _write_hypnogram_csv(
        os.path.join(out_dir, f"{sid}_argmax.csv"),
        y_argmax, conf, epoch_seconds,
    )

    # ---- plot 2 + csv 2: confidence-gated (uncertain epochs blank) ---------
    plot_hypnogram(
        y_thr,
        save_path=os.path.join(out_dir, f"{sid}_thresholded_hypnogram.png"),
        title=f"Predicted hypnogram — confident>={threshold:.2f} (gaps = unsure)",
        epoch_seconds=int(epoch_seconds),
        subject_id=sid,
        color="tab:green",
    )
    _write_hypnogram_csv(
        os.path.join(out_dir, f"{sid}_thresholded.csv"),
        y_thr, conf, epoch_seconds,
    )

    # ---- bonus: per-stage probability over time ----------------------------
    plot_predicted_proba(
        proba, list(classes),
        save_path=os.path.join(out_dir, f"{sid}_proba.png"),
        title="Predicted sleep-stage probabilities",
        epoch_seconds=int(epoch_seconds),
        subject_id=sid,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", required=True,
        help="A single .edf file or a directory containing *.edf recordings.",
    )
    parser.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "..", "pipeline", "config.txt"),
        help="Config file used for training (default: pipeline/config.txt).",
    )
    parser.add_argument(
        "--model-dir", default=None,
        help="Dir holding cebra_model.pt / classifier.joblib (default: output_dir).",
    )
    parser.add_argument(
        "--output", default=None,
        help="Where to write predictions (default: <output_dir>/inference).",
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="Confidence threshold (default: config confidence_threshold).",
    )
    parser.add_argument(
        "--channels", default=None,
        help=(
            "Comma-separated channel name(s) to read from the new EDFs, "
            "overriding config['channels']. Use this when the new recordings "
            "name their channel differently than the training data "
            "(e.g. --channels Fp1-Fp2). Must keep the SAME number of channels "
            "the model was trained on."
        ),
    )
    args = parser.parse_args()

    config = load_config(args.config)
    seed_everything(int(config.get("seed", 42)))

    if args.channels:
        override = [c.strip() for c in args.channels.split(",") if c.strip()]
        if len(override) != len(config["channels"]):
            logger.warning(
                "[inference] --channels has %d name(s) but the model was trained "
                "on %d channel(s) (%s); embedding dim will likely mismatch.",
                len(override), len(config["channels"]), config["channels"],
            )
        logger.info("[inference] overriding channels %s -> %s",
                    config["channels"], override)
        config["channels"] = override

    model_dir = args.model_dir or config["output_dir"]
    out_dir = args.output or os.path.join(config["output_dir"], "inference")
    os.makedirs(out_dir, exist_ok=True)
    threshold = (
        args.threshold if args.threshold is not None
        else float(config.get("confidence_threshold", 0.7))
    )

    logger.info(
        "[inference] model_dir=%s output=%s threshold=%.2f",
        model_dir, out_dir, threshold,
    )

    model = load_cebra(os.path.join(model_dir, "cebra_model.pt"))
    clf = _load_classifier(model_dir, config)

    edfs = _discover_edfs(args.input)
    logger.info("[inference] %d recording(s) to score", len(edfs))
    for edf_path in edfs:
        try:
            run_inference(edf_path, model, clf, config, out_dir, threshold)
        except Exception:  # one bad EDF shouldn't abort the whole batch
            logger.exception("[inference] failed on %s", edf_path)

    logger.info("[inference] DONE. outputs in %s", out_dir)


if __name__ == "__main__":
    main()
