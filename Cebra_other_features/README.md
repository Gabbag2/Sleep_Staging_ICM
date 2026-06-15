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

- **Causal or bidirectional temporal context**: score using past epochs only,
  or also look into the future (offline scoring).
- **Context window**: choose how many neighbouring epochs to stack. Useful for
  transition stages — the input becomes the features for `(t-w … t … t+w)`.
- **Channel-aware loader**: configurable channel list with per-channel
  fallback (`EEG(sec) → EEG`, `EOG(L) → EOG(R)` ...) before zero-fill.
- **Four classifiers** swappable via a single config key, each with
  optional CV tuning on the held-out val subjects.
- **Per-modality processing**: each channel is filtered and featurised
  according to its modality (EEG / EOG / EMG / ECG) — see
  [Modalities](#modalities-per-channel-filtering--features).
- Reproducibility: `seed_everything` covers Python / NumPy / PyTorch / cuDNN.

## Quick start

```bash
# from the repo root (parent of Cebra_other_features/)
python -m Cebra_other_features.pipeline.run
# or with a custom config:
python -m Cebra_other_features.pipeline.run --config Cebra_other_features/pipeline/config.txt
```
A SLURM submission script is included ([run.sbatch](run.sbatch)) for
GPU-cluster runs.

### Requirements

- Python 3.10+ (tested with 3.10 and 3.12)
- `numpy`, `scipy`, `pandas`, `scikit-learn`, `xgboost`, `mne`, `matplotlib`
- `torch` (CUDA recommended for CEBRA training)
- `cebra` and `umap-learn`
## Configuration

Every knob lives in [`pipeline/config.txt`](pipeline/config.txt) (flat INI,
parsed by [`pipeline/config.py`](pipeline/config.py) with
`ast.literal_eval`). Key settings:

| key | meaning |
| --- | --- |
| `data_dir` | root of the SHHS distribution (`polysomnography/`) |
| `channels` | channels used, e.g. `channels = EEG, EEG(sec)` |
| `fallback_channels` | `missing: replacement` pairs applied before zero-fill |
| `channel_modalities` | optional `channel: modality` overrides (`eeg`/`eog`/`emg`/`ecg`); inferred from the channel name otherwise |
| `modality_bands` | optional `modality: low-high` bandpass overrides in Hz, e.g. `emg: 20-60` |
| `bandpass_l_freq`, `bandpass_h_freq` | the **EEG** bandpass (Hz); also the default for any channel whose modality has no band of its own — see [Modalities](#modalities-per-channel-filtering--features) |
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

## Modalities (per-channel filtering & features)

This pipeline does **not** treat every channel as EEG. Each channel is assigned a
**modality** — one of `eeg | eog | emg | ecg` — and the modality decides two
things: the **bandpass** applied to that channel and the **feature set**
extracted from it. All of this logic lives in
[`preprocessing/modalities.py`](preprocessing/modalities.py).

**How the modality is chosen.** By default it is inferred from the channel name
(case-insensitive substring match: `eog → eog`, `emg → emg`, `ecg`/`ekg → ecg`,
`eeg → eeg`), which already covers the SHHS names (`EEG`, `EEG(sec)`, `EOG(L)`,
`EOG(R)`, `EMG`). Anything unrecognised falls back to `eeg` with a one-time
warning, so a typo never silently changes a band. Override per channel with
`channel_modalities` in `config.txt`
(e.g. `channel_modalities = EMG: emg, EOG(L): eog`).

### Bandpass per modality

Each modality is filtered to the band that fits its signal. Channels are grouped
by their resolved band and MNE is called once per distinct band
([`bandpass_filter_by_modality`](preprocessing/preprocessing.py)). An EEG-only
recording is therefore a single filter call over all channels — identical to the
old single-band behaviour.

| modality | default band (Hz) | why this band |
| --- | --- | --- |
| `eeg` | 0.3 – 35 | full sleep-EEG content (δ … β); comes from `bandpass_l/h_freq` |
| `eog` | 0.3 – 35 | keep the EEG-band content the eye electrode picks up |
| `emg` | 10 – 60 | chin muscle tone; the 10 Hz high-pass removes EEG/EOG bleed |
| `ecg` | 0.5 – 40 | preserve the QRS complex / heart rate |

### Features per modality

Every channel gets the **32-feature broadband base** (these descriptors are
generally informative on any biosignal, so no channel should lose them). EOG and
EMG then **append** modality-specific extras on top:

| modality | features | = base + extras |
| --- | --- | --- |
| `eeg` | 32 | 32 base |
| `eog` | 39 | 32 + 7 eye-movement |
| `emg` | 42 | 32 + 10 muscle-tone |
| `ecg` | 32 | falls back to the EEG extractor |

**Base (32, every channel)** — from the Welch PSD (4 s segments) and the
time-domain signal: 9 absolute + 9 relative bandpowers (slow/fast δ, δ, θ, α,
slow/fast spindle, σ, β), 3 power ratios (δ/α, θ/α, δ/β), spectral entropy,
spectral edge (SEF95) and median frequency, then std, rms, skewness, kurtosis,
zero-crossing rate, Petrosian fractal dimension and the two Hjorth parameters
(mobility, complexity).

**EOG extras (+7)** — eye-movement specifics the base misses: mean movement
velocity, sub-band powers 0.3–1 Hz and 1–2 Hz, a slow-band dominance ratio
(0.3–2 Hz over 0.3–30 Hz), signal range, 95th-percentile amplitude, and the rate
of large deflections (REMs in REM sleep, blinks in wake).

**EMG extras (+10)** — chin-tone measures concentrated in the 30–60 Hz band the
base bands (≤ 30 Hz) can't see: absolute powers 30–45 / 45–60 / 30–60 Hz,
relative powers 30–60 and 20–60 Hz (each over 10–60 Hz), log-variance,
rectified-envelope mean and std, derivative RMS, and the spectral edge up to
60 Hz.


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

## Outputs

Generated under `output_dir` (default `D:\outputs`):

- `cebra_model.pt` — trained CEBRA model (load with `load_cebra`).
- `embeddings.npz` — `emb_{train,test}`, `y_{train,test}`, `sids_{train,test}`.
- `embedding_{train,test}_3d.png` — latent space coloured by stage.
- `embedding_{train,test}_2d_time.png` — 2 latent neurons (PC1/PC2) vs.
  time-within-recording, one trajectory per subject.
- `confusion_matrix.png` — normalised CM (test set).
- `metrics.json` — accuracy, balanced accuracy, macro/weighted F1,
  Cohen's κ, per-class precision/recall/F1, full sklearn report, CM.
- `val_<sid>_proba.png`, `val_<sid>_hypnogram.png` — one pair per held-out
  val subject when `val_size > 0` (capped by `val_plot_max_subjects`).

Illustrative test-set metrics on a 20-subject SHHS slice with all five channels
(`EEG, EEG(sec), EOG(L), EOG(R), EMG`, features-only, `context_window = 2`,
causal, logreg):

| | acc | bal. acc | macro F1 | weighted F1 | κ |
|---|---:|---:|---:|---:|---:|
| test | 0.82 | 0.80 | 0.743 | 0.83 | 0.753 |

Per-class F1: `W 0.92 · N1 0.38 · N2 0.80 · N3 0.75 · REM 0.86` — N1 is
the usual bottleneck on SHHS.

## Design notes

- **CEBRA mode**: supervised-discrete on stage labels (`conditional =
  discrete`), cosine distance.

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
