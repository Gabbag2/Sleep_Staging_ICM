# Cebra_EEG
Sleep-staging pipeline that learns a [CEBRA](https://cebra.ai/) embedding of
EEG epochs from the [SHHS](https://sleepdata.org/datasets/shhs) dataset and
classifies the embeddings into the 5-class AASM sleep stages
(`W`, `N1`, `N2`, `N3`, `REM`).

End-to-end: raw EDF + NSRR XML annotations → per-subject preprocessing cache
→ 32 spectral/temporal features per channel → CEBRA (supervised-discrete)
→ classifier (KNN / LogReg / RandomForest / XGBoost) → metrics, confusion
matrix, latent-space plots and per-subject hypnograms.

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
# from the repo root (parent of Cebra_EEG/)
python -m Cebra_EEG.pipeline.run
```

A SLURM submission script is included ([run.sbatch](run.sbatch)) for
GPU-cluster runs.

### Requirements

- Python 3.10+ (tested with 3.10 and 3.12)
- `numpy`, `scipy`, `pandas`, `scikit-learn`, `xgboost`, `mne`, `matplotlib`
- `torch` (CUDA recommended for CEBRA training)
- `cebra` and `umap-learn` (imported lazily — only required if you actually
  train CEBRA or generate UMAP projections)

## Configuration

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
Cebra_EEG/
├── utils.py                    # seed, logger, INT_TO_STAGE, select_channels
├── preprocessing/
│   ├── preprocessing.py        # load_edf (MNE include= trick), filter, resample, z-score
│   ├── features.py             # 32 features / channel
│   ├── cache.py                # per-subject .npz cache, hashed by config + mtimes
│   └── dataloader.py           # SHHS EDF + NSRR XML pairing, build_dataset, subject-wise split
├── model/
│   ├── Cebra.py                # build / train / embed / save / load
│   ├── knn.py                  # cosine KNN + k tuning
│   ├── logistic_regression.py  # multinomial LBFGS + C tuning
│   ├── random_forest.py        # balanced RF + depth tuning
│   └── Xg_boost.py             # XGBoost + sample-weight balancing
├── metrics/
│   ├── metrics.py              # accuracy, balanced, macro/weighted F1, kappa, CM, per-class
│   ├── visualisation.py        # 3D PCA/UMAP, confusion matrix, latent-vs-time
│   └── hypnogram.py            # per-subject probability + hypnogram plots
├── pipeline/
│   ├── config.py               # load_config(path) -> dict
│   ├── config.txt              # default knobs
│   ├── latent_space.py         # data → split → CEBRA → embeddings → plots
│   ├── classification.py       # classifier → metrics → save report + CM
│   └── run.py                  # orchestrator + --config CLI
├── run.sbatch                  # SLURM job (GPU)
├── cache/                      # per-subject preprocessing cache (gitignored)
└── outputs/                    # plots, embeddings.npz, cebra_model.pt, metrics.json
```

## Outputs

Generated under `outputs/`:

- `cebra_model.pt` — trained CEBRA model (load with `load_cebra`).
- `embeddings.npz` — `emb_{train,test}`, `y_{train,test}`, `sids_{train,test}`.
- `embedding_{train,test}_3d.png` — latent space coloured by stage.
- `embedding_{train,test}_1d_time.png` — latent vs. time-within-recording.
- `confusion_matrix.png` — normalised CM (test set).
- `metrics.json` — accuracy, balanced accuracy, macro/weighted F1,
  Cohen's κ, per-class precision/recall/F1, full sklearn report, CM.

Example metrics on SHHS with the default
config (`EEG, EEG(sec)`, features-only, `context_window = 2`, bidirectional = False, logreg):

| | acc | bal. acc | macro F1 | weighted F1 | κ |
|---|---:|---:|---:|---:|---:|
| test | 0.78 | 0.75 | 0.7 | 0.8 | 0.7 |

Per-class F1: `W 0.90 · N1 0.30 · N2 0.77 · N3 0.73 · REM 0.77` — N1 is
the usual bottleneck on SHHS.

## Design notes

- **Temporal context** is concatenated along the last axis per subject
  only. Causal mode pads the start (`[t-w, …, t]`); bidirectional pads
  both ends (`[t-w, …, t, …, t+w]`) and breaks causality (offline only).

