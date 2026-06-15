# Cebra_shhs_oom2

Sleep-staging pipeline that learns a [CEBRA](https://cebra.ai/) embedding of
EEG epochs from the [SHHS](https://sleepdata.org/datasets/shhs) dataset and
classifies the embeddings into the 5-class AASM sleep stages
(`W`, `N1`, `N2`, `N3`, `REM`).

End-to-end: raw EDF + NSRR XML annotations → per-subject preprocessing cache
→ 32 spectral/temporal features per channel → CEBRA (supervised-discrete)
→ classifier (KNN / LogReg / RandomForest / XGBoost) → metrics, confusion
matrix, latent-space plots and per-subject hypnograms.

## Highlights

- **Causal or bidirectional temporal context**: score using past epochs only,
  or also look into the future (offline scoring).
- **Context window**: choose how many neighbouring epochs to stack. Useful for
  transition stages — the input becomes the features for `(t-w … t … t+w)`.
- **Channel-aware loader**: configurable channel list with per-channel
  fallback (`EEG(sec) → EEG`, `EOG(L) → EOG(R)` ...) before zero-fill.
- **Four classifiers** swappable via a single config key, each with
  optional CV tuning on the held-out val subjects.
- Reproducibility: `seed_everything` covers Python / NumPy / PyTorch / cuDNN.

## Quick start

```bash
# from the repo root (parent of Cebra_shhs_oom2/)
python -m Cebra_shhs_oom2.pipeline.run
# or with a custom config:
python -m Cebra_shhs_oom2.pipeline.run --config Cebra_shhs_oom2/pipeline/config.txt
```

A SLURM submission script is included ([run.sbatch](run.sbatch)) for
GPU-cluster runs.

### Requirements

- Python 3.10+
- `numpy`, `scipy`, `pandas`, `scikit-learn`, `xgboost`, `mne`, `matplotlib`
- `torch` (CUDA recommended for CEBRA training)
- `cebra` and `umap-learn`

## Configuration

Every knob lives in [`pipeline/config.txt`](pipeline/config.txt) (parsed by
[`pipeline/config.py`](pipeline/config.py) with `ast.literal_eval`). Key
settings:

| key | meaning |
| --- | --- |
| `data_dir` | root of the SHHS distribution (`polysomnography/`) |
| `channels` | channels used, e.g. `channels = EEG, EEG(sec)` |
| `fallback_channels` | `missing: replacement` pairs applied before zero-fill |
| `bandpass_l_freq`, `bandpass_h_freq`, `resample_sfreq`, `epoch_seconds` | preprocessing (cache-invalidating) |
| `use_raw` | also feed the raw signal in addition to features (`False` recommended) |
| `use_features` | feed the engineered features (`True` recommended) |
| `raw_feature_balance` | when both streams are on, rescale them so the raw block doesn't dominate |
| `per_subject_zscore` | normalise each feature within each subject independently — kills recording-level scale shift |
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
Cebra_shhs_oom2/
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
- `val_<sid>_proba.png`, `val_<sid>_hypnogram.png` — one pair per held-out
  val subject when `val_size > 0` (capped by `val_plot_max_subjects`).

Example test-set metrics on a 20-subject SHHS slice with the default
config (`EEG, EEG(sec), EOG(L), EOG(R), EMG`, features-only, `context_window = 2`, bidirectional, logreg):

| | acc | bal. acc | macro F1 | weighted F1 | κ |
|---|---:|---:|---:|---:|---:|
| test | 0.82 | 0.8 | 0.74 | 0.83 | 0.75 |

Per-class F1: `W 0.92 · N1 0.37 · N2 0.80 · N3 0.75 · REM 0.86` — N1 is
the usual bottleneck on SHHS.

## Design notes

- **CEBRA mode**: supervised-discrete on stage labels (`conditional =
  discrete`), cosine distance.

- **32 features per channel** ([`preprocessing/features.py`](preprocessing/features.py)):
  9 absolute + 9 relative bandpowers (slow/fast delta, delta, theta, alpha,
  slow/fast spindle, sigma, beta), 3 power ratios (δ/α, θ/α, δ/β), spectral
  entropy, spectral edge (95 %) and median frequency, plus time-domain std,
  rms, skewness, kurtosis, zero-crossing rate, Petrosian FD and the two Hjorth
  parameters.

- **Temporal context** is concatenated along the last axis per subject
  only. Causal mode pads the start (`[t-w, …, t]`); bidirectional pads
  both ends (`[t-w, …, t, …, t+w]`) and breaks causality (offline only).
- **Per-subject z-score** is applied in `dataloader.build_dataset` right
  after feature extraction, before subjects are concatenated. Each test
  subject is z-scored against its own stats — no leakage.

## Known limitations

- Training and inference are fast, but feature extraction is slow, and the
  per-subject cache needs a lot of storage. Enabling `use_raw = True` on top of
  that is impractical (the raw blocks blow up the cache).

- For other limitations and possible improvements, see the main [README](../README.md). :)