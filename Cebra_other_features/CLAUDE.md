# Cebra_final — SHHS sleep-staging pipeline (CEBRA + classifier)

Self-contained pipeline that trains a CEBRA representation on labelled EEG
sleep epochs from the **SHHS** dataset and classifies them on top of the
embeddings (KNN / LogReg / RF / XGBoost).
**Stay strictly inside `Cebra_final/`** — never modify code outside this folder.

## Run
```bash
cd c:\Users\gabri\Desktop\stage_sommeil\algo
python -m Cebra_final.pipeline.run
# or explicitly:
python -m Cebra_final.pipeline.run --config Cebra_final/pipeline/config.txt
```
All knobs live in `pipeline/config.txt` (INI-style `key = value`, parsed by
`pipeline/config.py::load_config`). Outputs land in `output_dir` (config,
default `D:\outputs`); the per-subject preprocessing cache lives in `cache_dir`
(default `D:\cache`). The package imports use relative paths, so the run
command's module name must match this folder's name (`Cebra_final`). The
included SLURM script (`run.sbatch`) runs `Cebra.pipeline.run` because the
folder is checked out as `Cebra/` on the cluster.

## Layout
```
Cebra_final/
├── utils.py                    # seed, logger, INT_TO_STAGE, select_channels
├── preprocessing/
│   ├── preprocessing.py        # load_edf (MNE include= trick), per-modality filter, resample, z-score
│   ├── features.py             # 32 broadband base + modality extras: EEG 32, EOG 39, EMG 42
│   ├── modalities.py           # channel->modality, per-modality bands, feature dispatch + pad
│   ├── cache.py                # per-subject .npz cache of _process_one_edf, hashed by params + EDF mtime
│   └── dataloader.py           # SHHS EDF + NSRR XML pairing; build_dataset(...) -> (X, y, subject_ids); subject_wise_split
├── model/
│   ├── Cebra.py                # build_cebra / train_cebra / embed / save / load
│   ├── knn.py                  # fit_knn / pick_k / predict_knn
│   ├── logistic_regression.py  # fit_logreg / pick_C / predict_logreg
│   ├── random_forest.py        # fit_rf / pick_rf / predict_rf
│   └── Xg_boost.py             # fit_xgb / pick_xgb / predict_xgb
├── metrics/
│   ├── metrics.py              # compute_all_metrics (acc, balanced, F1, kappa, CM, per-class)
│   ├── visualisation.py        # project_to_2d/3d, plot_embedding_3d, plot_embedding_2d_time, plot_cebra_loss, plot_confusion_matrix
│   └── hypnogram.py            # plot_predicted_proba + plot_hypnograms (per-subject val plots)
├── pipeline/
│   ├── config.py               # load_config(path) -> dict
│   ├── config.txt              # default knobs
│   ├── latent_space.py         # data → split → CEBRA → embeddings → plots
│   ├── classification.py       # classifier → metrics → save report + CM + val hypnograms
│   └── run.py                  # orchestrator + --config CLI (entry point)
└── run.sbatch                  # SLURM job (GPU); runs Cebra.pipeline.run on the cluster
```

## Data contract
- Source: `D:\shhs_data\shhs\polysomnography\` (NSRR SHHS distribution).
- EDFs under `edfs/shhs1/shhs1-<id>.edf` and `edfs/shhs2/shhs2-<id>.edf` (~8 400 files).
- Annotations under `annotations-events-nsrr/shhs<N>/shhs<N>-<id>-nsrr.xml`.
- Only `<ScoredEvent>` blocks with `<EventType>Stages|Stages</EventType>` are
  read; each event has a `<Start>` (seconds) and a `<Duration>` (seconds, may
  span multiple 30 s epochs). `<EventConcept>` looks like `Stage 2 sleep|2`.
- Stage code mapping (`preprocessing/dataloader.py::SHHS_STAGE_TO_INT`):
  `0→W, 1→N1, 2→N2, 3→N3, 4→N3 (N4 merged), 5→REM`. Anything else
  (Unscored / `9` / ...) → `-1` → dropped. 5-class AASM output.
- Epoch length, resample target, and bandpass cutoffs all come from
  `pipeline/config.txt` (`epoch_seconds`, `resample_sfreq`, `bandpass_l_freq`,
  `bandpass_h_freq`) and are baked into the cache key, so changes invalidate
  the per-subject cache automatically.

## Channels
- **Single source of truth**: `channels = ...` in `pipeline/config.txt`
  (comma-separated list parsed by `config.py`). Default is `EEG` only.
  Every function that needs the list (`load_edf`, `preprocess_recording`,
  `build_dataset`) takes `channels` as a required argument.
- The selector (`utils.select_channels`) reorders a recording's data into the
  requested order. If a requested channel is missing it first consults
  `fallback_channels` from `pipeline/config.txt` (e.g.
  `EEG(sec): EEG`); only if no fallback signal is available does it
  zero-fill (and warn). The input shape passed to CEBRA is always
  `(N, len(channels), K)`.
- SHHS EDFs expose channels named `EEG`, `EEG(sec)`, `EOG(L)`, `EOG(R)`, `EMG`
  (plus non-neural channels not used here). SHHS2 swaps a couple of channel
  names (`PR` for `H.R.`, `AIRFLOW` for `NEW AIR`) but the EEG / EOG / EMG
  names match shhs1, so the same `channels` list works for both visits.
- **Per-modality processing** (`preprocessing/modalities.py`): every channel is
  mapped to a modality (`eeg|eog|emg|ecg`) by name (`resolve_modalities`;
  override with `channel_modalities` in `config.txt`). The modality drives both
  the bandpass (`preprocessing.bandpass_filter_by_modality`) and the feature set
  (`FEATURE_EXTRACTORS`). EEG-only runs behave exactly as before.
- **Memory trap**: never call `mne.io.read_raw_edf(path)` without `include=...`.
  The TAL annotation channel forces MNE to allocate ~50 GB.
  `preprocessing.load_edf` enforces `include`.

## Conventions
- All modules use `get_logger(__name__)` from `utils.py`. Prefix log lines with
  the stage in brackets, e.g. `"[dataset] processing %s"`.
- All randomness must go through `seed_everything(seed)` (Python / NumPy /
  PyTorch / cuDNN).
- Splits are **subject-wise** via `subject_wise_split` (`GroupShuffleSplit` on
  `subject_ids`). Never use random epoch-wise splits — they leak subjects.
- Per-channel z-score is applied at the recording level (in `preprocessing.py`).
- `cebra` and `umap` are imported lazily so the package imports cleanly even
  when these are not installed.

## Input streams (per epoch, per channel)
Two independent flags in `build_dataset` / config — at least one must be True:
- `use_raw` → keeps the raw epoched signal block, shape `(C, samples_per_epoch)`.
- `use_features` → per-modality features per channel, right-padded to a common
  width `K = max(features over modalities present)`, shape `(C, K)`. Every
  channel shares a 32-feature broadband base; EOG/EMG add extras (39/42), so
  `K` = 42 with EMG, 39 with EOG, 32 for EEG-only.
- Both True → concatenated along the last axis. Set
  `raw_feature_balance = True` to divide the raw block by
  `sqrt(samples/features)` so neither stream dominates the cosine geometry.

### Temporal context (`context_window`, `bidirectional_context`)
After per-subject z-score and the raw/feature concat, every feature is
**time-lagged**: each epoch `t` gets neighbouring epochs concatenated along
the last axis as additional features. Done **per-subject only** (context
never bridges recordings). Set `context_window = 0` to disable.

- **Causal mode** (`bidirectional_context = False`, default):
  `[feat(t-w), ..., feat(t-1), feat(t)]`. Last-axis dim becomes
  `K * (window+1)`. Replication-padded at the start. Safe for online scoring.
- **Bidirectional mode** (`bidirectional_context = True`):
  `[feat(t-w), ..., feat(t), ..., feat(t+w)]`. Last-axis dim becomes
  `K * (2*window+1)`. Replication-padded at both ends. **Breaks causality** —
  offline scoring only.

## Features (per epoch, per channel)
- Toggle with `use_features = True`. The dataloader replaces each
  `(C, samples_per_epoch)` epoch with a `(C, K)` feature matrix via
  `preprocessing/modalities.py::extract_features_batch`, which dispatches each
  channel to its modality's extractor (`features.py`) and right-pads to the
  common width `K`. Names live in `FEATURE_NAMES_BY_MODALITY`.
- **Every channel gets the 32-feature broadband base** (`_base32`, the EEG set,
  see `FEATURE_NAMES`): 9 abs + 9 rel bandpowers (Welch 4 s; slow/fast δ, δ, θ,
  α, slow/fast spindle, σ, β; rel = band / total 0.5–30 Hz; `log1p`), 3 ratios
  (δ/α, θ/α, δ/β), spectral shape (entropy, edge-95, median), and time-domain
  (std, rms, skewness, kurtosis, zero-crossing rate, Petrosian FD, Hjorth
  mobility + complexity). These are informative on any biosignal, so no channel
  loses them.
- **EOG — 39 = base 32 + 7** (`extract_features_per_channel_eog`): movement
  velocity (`mean|Δx|·sfreq`), `log1p` power 0.3–1 / 1–2 Hz, slow-band dominance
  (P(0.3–2)/P(0.3–30)), range, 95th-pct |x|, large-excursion rate. EOG band
  0.3–35, so the base reads the EEG-like content too.
- **EMG — 42 = base 32 + 10** (`extract_features_per_channel_emg`): the 30–60 Hz
  tone the base bands (≤30 Hz) miss — `log1p` power 30–45 / 45–60 / 30–60, rel
  30–60 and 20–60 (vs 10–60), log-variance, rectified-envelope mean+std, RMS of
  the derivative, SEF95 with `fmax=60`. EMG band 10–60 (capped < Nyquist).
- **ECG** has no dedicated extractor (not fed by default) → falls back to the
  EEG 32 with a one-time warning.
- Per-channel widths differ (32/39/42), so vectors are right-padded with zeros
  to the widest modality present (`K`: 42 with EMG, 39 with EOG, 32 EEG-only).
  Padded columns z-score to ~0 — harmless constant dims for CEBRA.
- **Per-subject z-score** (config flag `per_subject_zscore`, default True)
  is applied in `_process_one_edf` right after feature extraction. It is
  column-wise per `(channel, feature)`, so it works regardless of which
  modality a column came from. No leakage (each subject uses its own stats).

## Classifier on top of CEBRA embeddings
Pick one with `classifier = ...` in `config.txt`. Each block in `config.txt`
(`[knn]`, `[logreg]`, `[rf]`, `[xgb]`) only matters when its classifier is
selected. Tuning is opt-in per classifier; when `val_size > 0` the held-out
val embeddings are used as the tuning set (CEBRA was not trained on those
subjects).

| value | model | balanced N1? | strengths |
|---|---|---|---|
| `knn` | KNeighborsClassifier (cosine) | no | the original baseline |
| `logreg` | LogisticRegression (multinomial, lbfgs) | yes | canonical linear probe |
| `rf` | RandomForestClassifier | yes | non-linear, robust to scaling |
| `xgb` | xgboost.XGBClassifier | yes (sample_weight) | strong gradient boosting baseline |

## CEBRA usage
- Mode: **supervised-discrete** (`conditional = discrete`) using sleep-stage labels.
- Input is flattened from `(N, C, T)` → `(N, C*T)` inside
  `model/Cebra.py::_flatten` before `.fit` / `.transform`.
- Default architecture is `offset1-model` (simple MLP). In feature mode this
  MLP is the right choice — features are already a compact representation;
  do not switch to a CNN architecture in feature mode.

## Outputs (`output_dir`, default `D:\outputs`)
- `cebra_model.pt` — trained CEBRA (load with `load_cebra`).
- `embeddings.npz` — `emb_train`, `y_train`, `sids_train`, `emb_test`, `y_test`, `sids_test`.
- `cebra_loss.png` — CEBRA InfoNCE training-loss curve (`plot_cebra_loss`).
- `embedding_{train,test}_3d.png` — latent space coloured by sleep stage.
- `embedding_{train,test}_2d_time.png` — 3D plot: X = neuron 1 (PC1),
  Y = neuron 2 (PC2), Z = elapsed time within each recording (epoch index × 30 s).
  One projection per split, shared across subjects. Each subject is one
  trajectory overlaid on the same Z range. Coloured by sleep stage.
- All four embedding plots honour `plot_max_subjects` (config): only the first
  N subjects/nights of each split are shown, and PCA/UMAP is fit on just those
  points (`-1`/`0` = all). `embeddings.npz` always keeps the full arrays.
- `metrics.json` — full metric panel.
- `confusion_matrix.png` — normalised CM (test set).
- `val_<sid>_proba.png`, `val_<sid>_hypnogram.png` — one pair per held-out
  **val** subject (subjects CEBRA never saw, used only by the tuner).
  Generated when `val_size > 0` and `sids_val` is threaded through.

## Known limitations / improvement directions
- **Raw flattened EEG → MLP** is a weak feature extractor for sleep staging.
  Per-band power features converge faster and generalise better.
- Subject shift in SHHS is small relative to subject count (~8 400 nights), but
  the per-subject z-score is still on by default to kill recording-level drift.

## Things to never do
- Do not modify code outside `Cebra_final/`.
- Do not load EDFs without `include=` (memory bomb).
- Do not split epoch-wise — only subject-wise.
- Do not import `cebra` or `umap` at module top-level (keep lazy).
- Do not reintroduce a global `CANONICAL_CHANNELS` constant — channels live
  only in `config["channels"]` (loaded from `config.txt`).
