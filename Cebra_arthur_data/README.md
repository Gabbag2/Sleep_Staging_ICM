# Cebra_arthur_data

Sleep-staging pipeline that learns a [CEBRA](https://cebra.ai/) embedding of
EEG epochs from a clinical **cohort** (subject ids like `C1_001_PSG1`) and
classifies the embeddings into the 5-class AASM sleep stages
(`W`, `N1`, `N2`, `N3`, `REM`).

End-to-end: raw EDF + hypnogram `.txt` → per-subject preprocessing cache →
32 spectral/temporal features per channel → CEBRA (supervised-discrete) →
classifier (KNN / LogReg / RandomForest / XGBoost) → metrics, confusion
matrix, latent-space plots and per-subject hypnograms. A separate
`inference/` entry point runs the **saved** model on new, unlabelled EDFs.

## Highlights

- **Causal or bidirectional temporal context** stitched per subject —
  context never bridges recordings.
- **Channel-aware loader**: configurable channel list with per-channel
  fallback before zero-fill.
- **Four classifiers** swappable via a single config key, each with
  optional CV tuning on the held-out val subjects. The fitted classifier is
  saved to `outputs/classifier.joblib` for reuse at inference.
- **Confidence-thresholded accuracy** — score only the epochs the model is
  sure about, with a coverage report (`confidence_threshold` in the config).
- **Inference on new EDFs** — argmax + confidence-gated hypnograms, CSVs and
  a probability plot per recording.
- Reproducibility: `seed_everything` covers Python / NumPy / PyTorch / cuDNN.

## Quick start

```bash
# from the repo root (parent of Cebra_arthur_data/)
python -m Cebra_arthur_data.pipeline.run
# or with a custom config:
python -m Cebra_arthur_data.pipeline.run --config Cebra_arthur_data/pipeline/config.txt
```

SLURM submission scripts are included: [run.sbatch](run.sbatch) (training),
[inference.sbatch](inference.sbatch) (score new EDFs),
[matrix.sbatch](matrix.sbatch) (U-Sleep vs us confusion matrix).

### Requirements

- Python 3.10+ (tested with 3.10 and 3.12)
- `numpy`, `scipy`, `pandas`, `scikit-learn`, `xgboost`, `mne`, `matplotlib`,
  `joblib`
- `torch` (CUDA recommended for CEBRA training)
- `cebra` and `umap-learn` (imported lazily — only required if you actually
  train CEBRA or generate UMAP projections)

## Configuration

Every knob lives in [`pipeline/config.txt`](pipeline/config.txt) (flat INI,
parsed by [`pipeline/config.py`](pipeline/config.py) with
`ast.literal_eval`). Key settings:

| key | meaning |
| --- | --- |
| `data_dir` | flat folder of `<id>.edf` + `PSG4_Hypnogram_Export_<id>.txt` |
| `channels` | comma-separated list, e.g. `Fp1` or `F3, F4` |
| `fallback_channels` | `missing: replacement` pairs applied before zero-fill |
| `bandpass_l_freq`, `bandpass_h_freq`, `resample_sfreq`, `epoch_seconds` | preprocessing (cache-invalidating) |
| `use_raw`, `use_features`, `raw_feature_balance` | input streams |
| `per_subject_zscore` | kill recording-level scale shift |
| `context_window`, `bidirectional_context` | temporal context stitched per subject |
| `test_size`, `val_size` | subject-wise split fractions |
| `confidence_threshold` | epochs below this max-prob are excluded from the confidence-thresholded metric / blanked in the inference thresholded hypnogram |
| `classifier` | one of `knn`, `logreg`, `rf`, `xgb` |
| `[cebra]` | architecture / batch / lr / output dim / iterations / distance / temperature |
| `[knn]` / `[logreg]` / `[rf]` / `[xgb]` | per-classifier hyperparameters and CV tuning grid |

`n_jobs = auto` honours `$SLURM_CPUS_PER_TASK` and otherwise falls back to
`-1` (all cores). `data_dir`, `output_dir`, `cache_dir` are resolved
relative to `config.txt` when they aren't absolute, so the config is
portable.

## Repository layout

```
Cebra_arthur_data/
├── utils.py                    # seed, logger, STAGE_TO_INT, INT_TO_STAGE, select_channels
├── preprocessing/
│   ├── preprocessing.py        # load_edf (MNE include= trick), filter, resample, z-score
│   ├── features.py             # 32 features / channel (FEATURE_NAMES)
│   ├── cache.py                # per-subject .npz cache, hashed by config + mtimes
│   └── dataloader.py           # EDF + hypnogram pairing, build_dataset, subject-wise split,
│                               #   _epochs_to_X, process_edf_for_inference
├── model/
│   ├── Cebra.py                # build / train / embed / save / load
│   ├── knn.py                  # cosine KNN + k tuning
│   ├── logistic_regression.py  # multinomial LBFGS + C tuning
│   ├── random_forest.py        # balanced RF + depth tuning
│   └── Xg_boost.py             # XGBoost + sample-weight balancing
├── metrics/
│   ├── metrics.py              # accuracy, balanced, F1, kappa, CM, per-class + confidence-thresholded
│   ├── visualisation.py        # 3D PCA/UMAP, confusion matrix, latent-vs-time
│   └── hypnogram.py            # plot_hypnogram / plot_hypnograms / plot_predicted_proba
├── pipeline/
│   ├── config.py               # load_config(path) -> dict
│   ├── config.txt              # default knobs
│   ├── latent_space.py         # data → split → CEBRA → embeddings → plots
│   ├── classification.py       # classifier → metrics → save report + CM + classifier.joblib
│   └── run.py                  # orchestrator + --config CLI
├── inference/
│   ├── inference.py            # score new EDFs with the saved model
│   └── u-sleep-vs-me.py        # confusion matrix vs a U-Sleep hypnogram (standalone)
├── run.sbatch                  # SLURM: training
├── inference.sbatch            # SLURM: inference
├── matrix.sbatch               # SLURM: U-Sleep comparison
├── cache/                      # per-subject preprocessing cache (gitignored)
└── outputs/                    # plots, embeddings.npz, cebra_model.pt, classifier.joblib, metrics.json, inference/
```

## Data contract (cohort)

- Flat `data_dir/` with one `<id>.edf` and one
  `PSG4_Hypnogram_Export_<id>.txt` per recording (`<id>` like `C1_001_PSG1`).
- Hypnogram `.txt`: one stage token per line, mapped by
  `utils.STAGE_TO_INT = {W:0, "1":1, "2":2, "3":3, "4":3 (N4→N3), R:4}`;
  anything unknown is dropped (`-1`). 5-class AASM output.
- Preprocessing (`bandpass`, `resample`, `epoch_seconds`) is baked into the
  per-subject cache key, so changing it invalidates the cache automatically.

## Inference on new EDFs

Run the saved two-stage model (CEBRA + classifier) on recordings that have
**no** annotations:

```bash
python -m Cebra_arthur_data.inference.inference --input <file_or_dir> \
    [--channels Fp1-Fp2] [--threshold 0.7]
# cluster: edit INPUT / CHANNELS in inference.sbatch, then `sbatch inference.sbatch`
```

- Reads `outputs/cebra_model.pt` and `outputs/classifier.joblib` (the latter is
  refit from `embeddings.npz` if absent — no CEBRA retrain).
- **Use the same `config.txt` as training** — channels/features/context set the
  embedding width. `--channels` overrides the channel name per run (new EDFs
  often use a different montage name, e.g. a bipolar `Fp1-Fp2`); keep the same
  channel count.
- Per recording, into `outputs/inference/`:
  - `<stem>_argmax_hypnogram.png` + `<stem>_argmax.csv` — every epoch labelled.
  - `<stem>_thresholded_hypnogram.png` + `<stem>_thresholded.csv` — epochs below
    `confidence_threshold` blanked (gap in the plot, `stage_int = -1` in the CSV).
  - `<stem>_proba.png` — per-stage probability over time.

### Compare against a U-Sleep hypnogram

[`inference/u-sleep-vs-me.py`](inference/u-sleep-vs-me.py) plots the confusion
matrix (+ agreement and Cohen's κ) between a U-Sleep soft hypnogram
(`*_hypnogram_raw.npy`) and our `*_predictions.csv`, aligning both to 30 s
epochs. Run it directly (hyphenated name → not a module) or via
`sbatch matrix.sbatch` after editing the two paths. If U-Sleep's per-class
counts look wrong, fix `USLEEP_COL_TO_INT` at the top of the script.

## Outputs

Generated under `outputs/`:

- `cebra_model.pt` — trained CEBRA model (load with `load_cebra`).
- `classifier.joblib` — fitted 2nd-stage classifier (load with `joblib.load`).
- `embeddings.npz` — `emb_{train,test}`, `y_{train,test}`, `sids_{train,test}`.
- `embedding_{train,test}_3d.png` — latent space coloured by stage.
- `embedding_{train,test}_2d_time.png` — latent (PC1/PC2) vs. time-within-recording.
- `confusion_matrix.png` — normalised CM (test set).
- `metrics.json` — accuracy, balanced accuracy, macro/weighted F1, Cohen's κ,
  per-class precision/recall/F1, full sklearn report, CM, and the
  `confidence_thresholded` block (accuracy + coverage on confident epochs).
- `val_<sid>_proba.png`, `val_<sid>_hypnogram.png` — one pair per held-out
  val subject when `val_size > 0` (capped by `val_plot_max_subjects`).
- `inference/` — per-EDF hypnograms, CSVs and probability plots (see above).

## Design notes

- **CEBRA mode**: supervised-discrete on stage labels (`conditional =
  discrete`), cosine distance. Inputs are flattened `(N, C, T) →
  (N, C·T)` inside `model/Cebra.py::_flatten` before `.fit`/`.transform`.
- **Default architecture** is `offset1-model` (simple MLP). In feature
  mode this is the right choice — features are already a compact
  representation, a CNN would be overkill.
- **Temporal context** is concatenated along the last axis per subject
  only. Causal mode pads the start (`[t-w, …, t]`); bidirectional pads
  both ends (`[t-w, …, t, …, t+w]`) and breaks causality (offline only).
- **Shared transform**: `dataloader._epochs_to_X` builds the CEBRA input
  (raw/feature concat → per-subject z-score → balance → context) and is reused
  by inference, so training and inference are byte-for-byte identical.

## Known limitations

- Raw flattened EEG → MLP is a weak feature extractor; per-band power
  features converge faster and generalise better. The defaults reflect
  that (`use_features = True`, `use_raw = False`).
- N1 recall is the usual bottleneck. Bidirectional temporal context helps
  somewhat but class imbalance and scoring noise remain.
- Inference is only valid when the new EDFs are preprocessed with the **same**
  config as training; feeding a different montage (e.g. bipolar vs referential)
  is dimensionally fine but may be somewhat off-distribution.
```
