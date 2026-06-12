# Cebra_explainable

**Explainable sleep staging on SHHS with CEBRA / xCEBRA.**

This package learns a contrastive latent space of 30 s polysomnography epochs,
classifies sleep stages on top of that embedding, and — with the **xCEBRA**
backend — produces *attribution maps* that show which spectral/time-domain
features and which temporal lags drive each stage. It runs end to end from raw
SHHS EDF recordings to metrics, embedding plots and explainability figures, all
controlled by a single text config file.

- **Embedding**: CEBRA (supervised-discrete contrastive) or xCEBRA
  (multi-objective contrastive solver + Jacobian regulariser).
- **Classification**: KNN, logistic regression, random forest, or XGBoost on the
  embedding.
- **Explainability**: Jacobian-based attribution (the xCEBRA "Inverted Neuron
  Gradient") aggregated per stage, per latent neuron, per channel and per
  temporal lag.

> xCEBRA: Schneider et al., *Time-resolved attribution of latent
> representations with identifiability guarantees*, AISTATS 2025. The Jacobian
> regulariser is what makes the encoder admit attribution maps with
> identifiability guarantees — the high-level sklearn `CEBRA` estimator does not
> expose it, which is why the explainable path uses its own solver.

---

## How it works

```
SHHS EDF + NSRR XML
        │  preprocessing/  (per-modality bandpass → resample → z-score)
        ▼
   32 features / channel  +  past temporal context        preprocessing/features.py
        │  (per-subject .npz cache, two-pass + memory-safe) preprocessing/cache.py
        ▼
   CEBRA / xCEBRA embedding   (N, output_dimension)        model/xcebra.py, model/Cebra.py
        │
        ├──► classifier (knn / logreg / rf / xgb)  ──►  metrics + hypnograms
        │                                               pipeline/classification.py
        │
        └──► xCEBRA attribution  ──►  stage×feature / neuron×input / lag maps
                                      pipeline/explain.py, explain/
```

The orchestrator [pipeline/run.py](pipeline/run.py) chains three stages:

1. **`run_latent_space`** — build the dataset (or fill its cache), split by
   subject, train the embedder, embed every split, save the model + embedding
   plots.
2. **`run_classification`** — tune (optionally) and fit the chosen classifier on
   the embedding, evaluate on the held-out **test** subjects, write metrics,
   confusion matrix and per-subject hypnograms / probability curves for the
   held-out **val** subjects.
3. **`run_explain`** — (xCEBRA only) compute attribution maps over a capped
   sample of test epochs and write the figures + `attribution.npz`.

---

## Directory layout

```
Cebra_explainable/
├── pipeline/
│   ├── run.py             # end-to-end orchestrator (entry point)
│   ├── config.py          # parse the INI-style config.txt → dict
│   ├── config.txt          # all knobs live here (default config)
│   ├── config2.txt, config1_2.txt   # alternative presets
│   ├── latent_space.py    # data → embedder → embeddings (+ plots)
│   ├── classification.py  # embeddings → classifier → metrics
│   └── explain.py         # trained xCEBRA bundle → attribution figures
├── preprocessing/
│   ├── preprocessing.py   # EDF load, per-modality bandpass, resample, z-score
│   ├── features.py        # 32 spectral + time-domain features per channel/epoch
│   ├── dataloader.py      # EDF/XML → (X, y, subject_ids); caching + splits
│   └── cache.py           # per-subject .npz cache, config-hashed key
├── model/
│   ├── xcebra.py          # xCEBRA solver: train / embed / save / load (explainable)
│   ├── Cebra.py           # high-level sklearn CEBRA estimator wrapper
│   ├── knn.py, logistic_regression.py, random_forest.py, Xg_boost.py
├── explain/
│   ├── attribution.py     # Jacobian attribution + per-stage/neuron/lag aggregations
│   └── plots.py           # attribution heatmaps & lag profile
├── metrics/
│   ├── metrics.py         # accuracy / balanced acc / kappa / per-class F1
│   ├── visualisation.py   # embedding 2D+time / 3D scatter, confusion matrix
│   └── hypnogram.py       # per-subject hypnogram + predicted-probability plots
├── tests/
│   └── test_modality_filtering.py   # per-modality bandpass sanity checks (no data needed)
├── utils.py               # logging, seeding, channel selection, stage labels
└── run.sbatch             # SLURM launcher (GPU, conda env sleepfm_env)
```

---

## Data

The dataloader expects the SHHS / NSRR layout under `data_dir`:

```
data_dir/edfs/shhs1/shhs1-<id>.edf
data_dir/edfs/shhs2/shhs2-<id>.edf
data_dir/annotations-events-nsrr/shhs1/shhs1-<id>-nsrr.xml
data_dir/annotations-events-nsrr/shhs2/shhs2-<id>-nsrr.xml
```

Each EDF is paired with its `*-nsrr.xml` hypnogram. `Stages|Stages` scored events
are expanded into per-epoch labels and mapped to **5-class AASM** stages:

| label | stage | SHHS codes |
|------:|:------|:-----------|
| 0 | W (wake)  | 0 |
| 1 | N1        | 1 |
| 2 | N2        | 2 |
| 3 | N3        | 3, 4 (N4 merged into N3) |
| 4 | REM       | 5 |

Unscored / unknown epochs (`-1`) are dropped. To keep EDF I/O memory-safe, only
the requested channels (plus fallbacks) are read — MNE's `include=` avoids the
multi-GB allocation that parsing the full file would cause.

---

## Install & environment

The code targets the cluster conda env **`sleepfm_env`**, which provides:

- `cebra` (with the xCEBRA multi-objective solver, `JacobianReg`, and
  `cebra.attribution`),
- `cvxpy` and `captum` — required dependencies of `cebra.attribution`,
- `torch` (CUDA), `mne`, `scikit-learn`, `scipy`, `numpy`, `joblib`,
  `matplotlib`, and optionally `umap-learn` / `xgboost`.

```bash
conda activate sleepfm_env
```

> The package is imported as `Cebra_explainable`, so run everything from the
> **parent directory** (the one that *contains* `Cebra_explainable/`) — or
> ensure that directory is on `PYTHONPATH`.

---

## Quickstart

From the directory containing `Cebra_explainable/`:

```bash
# Use the default config (pipeline/config.txt)
python -m Cebra_explainable.pipeline.run

# Or point at a different config
python -m Cebra_explainable.pipeline.run --config Cebra_explainable/pipeline/config2.txt
```

On a SLURM cluster (GPU node, 12 CPUs, 64 GB), submit the batch script:

```bash
sbatch Cebra_explainable/run.sbatch
```

`run.sbatch` loads miniforge, activates `sleepfm_env`, prints the Torch/CUDA/CVXPY
versions as a sanity check, then runs the pipeline.

Outputs are written to `output_dir` (default `../outputs`, resolved relative to
the config file).

---

## Configuration

All behaviour is driven by [pipeline/config.txt](pipeline/config.txt), an
INI-style file parsed by [pipeline/config.py](pipeline/config.py):

- `key = value` lines; values are parsed with `ast.literal_eval`, so
  `True`, `0.3`, `None`, `(3, 6, 9)` work without quoting.
- `[section]` headers group classifier / backend blocks; pre-section keys are
  top-level.
- `channels` is comma-split into a list. `fallback_channels` and
  `channel_modalities` use a `name: value` comma-separated format.
- `n_jobs = auto` honours `$SLURM_CPUS_PER_TASK`, else `-1`.
- `data_dir`, `output_dir`, `cache_dir` are resolved **relative to the config
  file** when not absolute, so a config is portable.

### Key knobs

| Key | Meaning |
|-----|---------|
| `channels` | Channels to use, in order (default `EEG, EEG(sec)`). Missing channels are substituted via `fallback_channels`, else zero-filled. |
| `use_raw` / `use_features` | Input streams: raw epoched signal, 32 features/channel, or both concatenated. At least one must be `True`. |
| `bandpass_*` / `eog_*` / `emg_bandpass_*` | Per-modality bandpass. EMG keeps high-frequency muscle-tone power (10–60 Hz) that the 35 Hz EEG low-pass would remove. |
| `per_subject_zscore` | Standardise each feature within each subject (kills inter-subject scale shift). |
| `context_window` | Past-only temporal context (epochs `t-w … t`). `bidirectional_context=True` makes it symmetric (offline only — breaks causality). |
| `max_subjects` | Cap subjects (`-1`/`0` = all). Each cap gets its own cache namespace. |
| `test_size` / `val_size` | Subject-wise split fractions. A real `val_size>0` is required for honest hyperparameter tuning (see below). |
| `classifier` | `knn` / `logreg` / `rf` / `xgb`. Only the matching `[…]` block is read. |
| `model_backend` | `cebra` (sklearn estimator) or `xcebra` (explainable; enables attribution). |

### Embedding backend blocks

- **`[cebra]`** — high-level supervised-discrete CEBRA estimator.
- **`[xcebra]`** — multi-objective solver. Two contrastive objectives:
  a **stage** objective on `stage_slice` of the embedding (label-conditioned,
  `time_delta` sampling) and a **time** objective on `time_slice` for temporal
  consistency. The Jacobian-regulariser weight ramps `reg_start_weight →
  reg_end_weight` over `[reg_on_frac, reg_off_frac]` of `num_steps`.
- **`[attribution]`** — only runs for `model_backend = xcebra` with
  `run_attribution = True`. `method = jacobian-based-batched` is the xCEBRA
  Inverted Neuron Gradient; `attribution_max_samples` caps epochs fed to the
  Jacobian (cost scales with `N × output_dim × input_dim`).

The default config trains **xcebra + logreg** with `EEG, EEG(sec)`, features
only, `context_window = 2`, and attribution enabled.

---

## Features

For each channel and 30 s epoch, [preprocessing/features.py](preprocessing/features.py)
extracts **32 features** (`FEATURE_NAMES`):

- **9 absolute** + **9 relative** bandpowers (`slow_delta, fast_delta, delta,
  theta, alpha, slow_spindle, fast_spindle, sigma, beta`; log1p-compressed),
- **3 ratios** (`delta/alpha, theta/alpha, delta/beta`),
- **spectral shape**: spectral entropy, SEF95, spectral median,
- **time-domain**: std, rms, skewness, excess kurtosis, zero-crossing rate,
  Petrosian fractal dimension, Hjorth mobility & complexity.

With temporal context the input vector is laid out as
`for channel: for lag: for feature`, so
`input_dim = n_channels × n_lags × 32`. This single layout is the contract that
the attribution code uses to fold the per-input Jacobian back into interpretable
`(stage, feature)`, `(channel, stage, feature)` and `(stage, lag)` maps.

---

## Caching (memory-safe at SHHS scale)

`cache_dir` enables a per-subject `.npz` cache keyed by a SHA1 hash of **every**
preprocessing parameter plus each EDF/XML mtime, so any change forces a rebuild
and a re-saved file invalidates automatically. The pipeline then uses a two-pass
flow:

1. **Pass 1** — workers preprocess each subject and write its cache file,
   returning only the subject id (the parent never holds the arrays).
   Interrupted runs resume — finished subjects short-circuit.
2. **Pass 2** — split at the unique-subject level, then materialise one split at
   a time into a preallocated array, embed it, and free it. Peak RAM ≈ the
   largest single split, not the whole dataset.

Without `cache_dir` the pipeline falls back to a legacy single-array path
(peak RAM ~2.5× the dataset) — only safe for small subject counts.

---

## Honest evaluation

Hyperparameter tuning (`pick_k` / `pick_C` / `pick_rf` / `pick_xgb`) supports
three CV modes, in decreasing order of honesty:

1. **Held-out val** (set `val_size > 0`): the embedder never saw these
   subjects — the only mode whose CV score tracks the final test score.
2. **GroupKFold** on subject ids: folds never share a subject, but the embedder
   was trained on all of them → optimistic by ~0.10–0.20.
3. **StratifiedKFold** (fallback): epoch-wise, fully leaky — baseline only.

The final reported numbers are always on the held-out **test** subjects.

---

## Outputs

Written to `output_dir`:

| File | Stage | Contents |
|------|-------|----------|
| `xcebra_model.pt` / `cebra_model.pt` | latent | Trained encoder weights + config (enough to re-attribute). |
| `embeddings.npz` | latent | `emb_train/test`, labels, subject ids. |
| `embedding_{train,test}_3d.png` | latent | 3D scatter of the latent space, coloured by stage. |
| `embedding_{train,test}_2d_time.png` | latent | 2 neurons (PC1/PC2) × time-within-night, per-subject trajectories. |
| `cebra_loss.png` | latent | InfoNCE loss curve (cebra backend only). |
| `metrics.json` | classify | Accuracy, balanced accuracy, macro/weighted F1, Cohen's κ, per-class P/R/F1, confusion matrix, full report. |
| `confusion_matrix.png` | classify | Row-normalised confusion matrix. |
| `val_<sid>_hypnogram.png` / `val_<sid>_proba.png` | classify | True vs predicted hypnogram and per-stage probability curves for sampled held-out val subjects. |
| `attribution.npz` | explain | Raw attribution arrays + axis labels. |
| `attribution_stage_feature*.png` | explain | Feature × stage heatmaps: `rows` (within-stage), `contrast` (z across stages), `interaction` (double-centred). |
| `attribution_stage_feature_<channel>_*.png` | explain | Same, broken down per channel. |
| `attribution_neuron_feature.png` | explain | Latent neuron × input dimension, lag blocks delimited. |
| `attribution_lag.png` | explain | Attribution mass per temporal lag, overall and per stage. |

> The `attribution*.npz` / `attribution_*.png` files checked into this directory
> are example outputs from a previous run.

---

## Tests

The modality-filtering test needs no data:

```bash
python -m Cebra_explainable.tests.test_modality_filtering
```

It builds a synthetic EEG+EMG signal and verifies the per-modality bandpass
keeps 50 Hz on EMG (10–60 Hz band) but removes it on EEG (0.3–35 Hz), plus the
cache-key collapse logic that keeps existing caches valid when only one band is
in use.

---

## Notes & caveats

- The **time** objective treats the concatenated epoch sequence as one timeline,
  so positive pairs can bridge subject boundaries. With a small `time_offset`
  this is negligible; set `time_offset = 0` to disable the time objective for
  strict per-subject time.
- Attribution requires the `xcebra` backend — the sklearn `CEBRA` estimator has
  no Jacobian-regularised encoder to attribute.
- `save_xcebra` stores the encoder + config (enough to re-attribute), but
  embedding via `solver.transform` requires a live training run; re-train to
  embed new data from a checkpoint.
- The pipeline runs in `sleepfm_env`; `cebra.attribution` needs `cvxpy` and
  `captum` present in that env.
