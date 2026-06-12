# Cebra_other_features

Sleep-staging pipeline that learns a [CEBRA](https://cebra.ai/) embedding of
EEG epochs from the [SHHS](https://sleepdata.org/datasets/shhs) dataset and
classifies the embeddings into the 5-class AASM sleep stages
(`W`, `N1`, `N2`, `N3`, `REM`).

End-to-end: raw EDF + NSRR XML annotations → per-subject preprocessing cache
→ per-modality spectral/temporal features per channel (32 broadband base,
EOG +7 = 39, EMG +10 = 42) → CEBRA (supervised-discrete) → classifier
(KNN / LogReg / RandomForest / XGBoost) → metrics, confusion matrix,
latent-space plots and per-subject hypnograms.

## Highlights

- **Causal or bidirectional temporal context** stitched per subject —
  context never bridges recordings.
- **Channel-aware loader**: configurable channel list with per-channel
  fallback (`EEG(sec) → EEG`, `EOG(L) → EOG(R)` ...) before zero-fill.
- **Four classifiers** swappable via a single config key, each with
  optional CV tuning on the held-out val subjects.
- Reproducibility: `seed_everything` covers Python / NumPy / PyTorch / cuDNN.

## Quick start

```bash
# from the repo root (parent of Cebra_other_features/)
python -m Cebra_other_features.pipeline.run
# or with a custom config:
python -m Cebra_other_features.pipeline.run --config Cebra_other_features/pipeline/config.txt
```

The package uses relative imports, so the module name in the run command must
match this folder's name (`Cebra_other_features`). The bundled SLURM script runs
`Cebra.pipeline.run` because the folder is checked out as `Cebra/` on the cluster.

A SLURM submission script is included ([run.sbatch](run.sbatch)) for
GPU-cluster runs.

### Requirements

- Python 3.10+ (tested with 3.10 and 3.12)
- `numpy`, `scipy`, `pandas`, `scikit-learn`, `xgboost`, `mne`, `matplotlib`
- `torch` (CUDA recommended for CEBRA training)
- `cebra` and `umap-learn` (imported lazily — only required if you actually
  train CEBRA or generate UMAP projections)

## Configuration

Every knob lives in [`pipeline/config.txt`](pipeline/config.txt) (flat INI,
parsed by [`pipeline/config.py`](pipeline/config.py) with
`ast.literal_eval`). Key settings:

| key | meaning |
| --- | --- |
| `data_dir` | root of the SHHS distribution (`polysomnography/`) |
| `channels` | comma-separated list, e.g. `EEG, EEG(sec), EOG(L), EOG(R), EMG` |
| `fallback_channels` | `missing: replacement` pairs applied before zero-fill |
| `bandpass_l_freq`, `bandpass_h_freq`, `resample_sfreq`, `epoch_seconds` | preprocessing (cache-invalidating) |
| `use_raw`, `use_features`, `raw_feature_balance` | input streams |
| `per_subject_zscore` | kill recording-level scale shift |
| `context_window`, `bidirectional_context` | temporal context stitched per subject |
| `test_size`, `val_size` | subject-wise split fractions |
| `classifier` | one of `knn`, `logreg`, `rf`, `xgb` |
| `[cebra]` | architecture / batch / lr / output dim / iterations / distance / temperature |
| `[knn]` / `[logreg]` / `[rf]` / `[xgb]` | per-classifier hyperparameters and CV tuning grid |

`n_jobs = auto` honours `$SLURM_CPUS_PER_TASK` and otherwise falls back to
`-1` (all cores). `data_dir`, `output_dir`, `cache_dir` are resolved
relative to `config.txt` when they aren't absolute, so the config is
portable.

## Repository layout

```
Cebra_other_features/
├── utils.py                    # seed, logger, INT_TO_STAGE, select_channels
├── preprocessing/
│   ├── preprocessing.py        # load_edf (MNE include= trick), per-modality filter, resample, z-score
│   ├── features.py             # per-modality features: EEG 32 base, EOG 39, EMG 42
│   ├── modalities.py           # channel->modality, per-modality bands, feature dispatch + pad
│   ├── cache.py                # per-subject .npz cache, hashed by config + EDF mtimes
│   └── dataloader.py           # SHHS EDF + NSRR XML pairing, build_dataset, subject-wise split
├── model/
│   ├── Cebra.py                # build / train / embed / save / load
│   ├── knn.py                  # cosine KNN + k tuning
│   ├── logistic_regression.py  # multinomial LBFGS + C tuning
│   ├── random_forest.py        # balanced RF + depth tuning
│   └── Xg_boost.py             # XGBoost + sample-weight balancing
├── metrics/
│   ├── metrics.py              # accuracy, balanced, macro/weighted F1, kappa, CM, per-class
│   ├── visualisation.py        # 3D PCA/UMAP, 2-neurons+time, CEBRA loss curve, confusion matrix
│   └── hypnogram.py            # per-subject probability + hypnogram plots
├── pipeline/
│   ├── config.py               # load_config(path) -> dict
│   ├── config.txt              # default knobs
│   ├── latent_space.py         # data → split → CEBRA → embeddings → plots
│   ├── classification.py       # classifier → metrics → save report + CM
│   └── run.py                  # orchestrator + --config CLI
└── run.sbatch                  # SLURM job (GPU)
```

The per-subject preprocessing cache and run outputs are written to `cache_dir`
and `output_dir` from the config (defaults `D:\cache` and `D:\outputs`), not
inside the package.

## Data contract

- Source: NSRR SHHS distribution
  (`polysomnography/edfs/shhs{1,2}/shhs{1,2}-<id>.edf` and
  `polysomnography/annotations-events-nsrr/shhs{1,2}/shhs{1,2}-<id>-nsrr.xml`).
- Only `<ScoredEvent>` blocks with `<EventType>Stages|Stages</EventType>`
  are read. `<Start>` and `<Duration>` are in seconds and may span multiple
  30 s epochs.
- Stage mapping: `0→W, 1→N1, 2→N2, 3→N3, 4→N3 (N4 merged), 5→REM`.
  Anything else (`Unscored`, `9`, …) is dropped (`-1`).
- SHHS2 swaps a couple of non-neural channel names (`PR`, `AIRFLOW`),
  but the EEG / EOG / EMG names match SHHS1, so a single `channels` list
  covers both visits.

## Outputs

Generated under `output_dir` (default `D:\outputs`):

- `cebra_model.pt` — trained CEBRA model (load with `load_cebra`).
- `embeddings.npz` — `emb_{train,test}`, `y_{train,test}`, `sids_{train,test}`.
- `cebra_loss.png` — CEBRA InfoNCE training-loss curve.
- `embedding_{train,test}_3d.png` — latent space coloured by stage.
- `embedding_{train,test}_2d_time.png` — 2 latent neurons (PC1/PC2) vs.
  time-within-recording, one trajectory per subject.
- `confusion_matrix.png` — normalised CM (test set).
- `metrics.json` — accuracy, balanced accuracy, macro/weighted F1,
  Cohen's κ, per-class precision/recall/F1, full sklearn report, CM.
- `val_<sid>_proba.png`, `val_<sid>_hypnogram.png` — one pair per held-out
  val subject when `val_size > 0` (capped by `val_plot_max_subjects`).

Illustrative test-set metrics on a 20-subject SHHS slice with the default
config (`EEG`, features-only, `context_window = 2`, causal, XGBoost
300 trees / depth 6 / lr 0.1):

| | acc | bal. acc | macro F1 | weighted F1 | κ |
|---|---:|---:|---:|---:|---:|
| test | 0.703 | 0.577 | 0.565 | 0.707 | 0.582 |

Per-class F1: `W 0.84 · N1 0.13 · N2 0.70 · N3 0.64 · REM 0.52` — N1 is
the usual bottleneck on SHHS.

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
- **Per-subject z-score** is applied in `dataloader._process_one_edf` right
  after feature extraction (column-wise per `(channel, feature)`), before
  subjects are concatenated. Each test subject is z-scored against its own
  stats — no leakage.

## Known limitations

- Raw flattened EEG → MLP is a weak feature extractor; per-band power
  features converge faster and generalise better. The defaults reflect
  that (`use_features = True`, `use_raw = False`).
- N1 recall is low — the canonical SHHS pain point. Bidirectional
  temporal context helps somewhat but the underlying class imbalance and
  scoring noise remain.
- Subject shift across the ~8 400 SHHS nights is small relative to the
  subject count, but per-subject z-score is still on by default to kill
  recording-level drift.
