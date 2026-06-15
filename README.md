# CEBRA sleep staging

Sleep staging by learning a [CEBRA](https://cebra.ai/) **contrastive embedding**
of 30 s polysomnography (PSG/EEG) epochs and then classifying that embedding into
the 5 AASM sleep stages — **W, N1, N2, N3, REM**.

It bundles **four sibling experiments**
built around one shared pipeline. Each lives in its own self-contained package
with its own detailed README; they differ in the dataset they target and in the
one idea each is exploring (explainability, per-modality features, inference on
new recordings, …).

```
raw EDF + annotations
        │   preprocessing  (bandpass → resample → z-score)
        ▼
   spectral / temporal features per channel   (+ temporal context, causal or bidirectional)
        │   per-subject .npz cache
        ▼
   CEBRA embedding   (supervised-discrete contrastive)
        │
        └──► classifier (knn / logreg / rf / xgb) ──► metrics + plots + hypnograms
```

## The shared pipeline

All four variants share the same backbone, so this is explained once here and
the per-folder sections below only cover what is *different*:

- **Config-driven** — every knob lives in `pipeline/config.txt` (flat INI,
  parsed with `ast.literal_eval`). `data_dir` / `output_dir` / `cache_dir` are
  resolved relative to the config file, so a config is portable.
- **CEBRA, supervised-discrete** — the embedder is trained on the stage labels
  with cosine distance; the default architecture is a simple MLP
  (`offset1-model`), which is the right choice when the input is already a
  compact feature vector.
- **Four swappable classifiers** on top of the embedding — `knn`, `logreg`,
  `rf`, `xgb` — selected by a single config key, each with optional CV tuning on
  held-out validation subjects.
- **Subject-wise splits** (`GroupShuffleSplit`) — train/val/test never share a
  subject, so reported numbers don't leak across recordings.
- **Temporal context** — each epoch is stacked with its neighbours
  (`context_window`), either causal (past-only, online-safe) or bidirectional
  (past + future, offline only), which helps the transition stages.
- **Per-subject `.npz` cache** keyed by a hash of every preprocessing parameter,
  so changing a setting invalidates the cache automatically and interrupted runs
  resume.
- **Memory-safe EDF loading** — MNE's `include=` reads only the requested
  channels (loading the full file would allocate tens of GB).
- **Reproducibility** — `seed_everything` covers Python / NumPy / PyTorch /
  cuDNN; `cebra` / `umap` are imported lazily.
- **SLURM** — each variant ships a `run.sbatch` for GPU-cluster runs.

### Shared layout

Every variant has the same internal structure:

```
<variant>/
├── preprocessing/   # EDF loading, filtering, 32-feature extraction, per-subject cache, dataloader
├── model/           # CEBRA build/train/embed + the four classifiers
├── metrics/         # metrics, confusion matrix, latent-space & hypnogram plots
├── pipeline/        # config.txt + config.py, latent_space, classification, run.py (entry point)
└── run.sbatch       # SLURM job
```

### Quick start

Run any variant as a module from this directory (the parent of the package):

```bash
python -m <variant>.pipeline.run
# or with an explicit config:
python -m <variant>.pipeline.run --config <variant>/pipeline/config.txt
```

where `<variant>` is one of the four folder names below. Each folder's README
lists its exact requirements; broadly you need `numpy`, `scipy`, `pandas`,
`scikit-learn`, `xgboost`, `mne`, `matplotlib`, `torch`, `cebra`, and
`umap-learn`.

## The four variants

| Folder | Dataset | What's special about it | Extras |
|---|---|---|---|
| [`Cebra_shhs_oom2`](Cebra_shhs_oom2/README.md) | SHHS (EDF + NSRR XML) | The baseline; memory-safe loader tuned for the full ~8 400-night SHHS distribution | — |
| [`Cebra_arthur_data`](Cebra_arthur_data/README.md) | Clinical cohort (EDF + hypnogram `.txt`) | Works on a single EEG channel and more; confidence-thresholded metrics | **Inference** on new unlabelled EDFs; U-Sleep comparison |
| [`Cebra_explainable`](Cebra_explainable/README.md) | SHHS | **xCEBRA** backend with Jacobian-based **attribution** | Explainability maps + figures, tests |
| [`Cebra_other_features`](Cebra_other_features/README.md) | SHHS | **Per-modality** features and bandpass (EEG/EOG/EMG each treated differently) | `preprocessing/modalities.py` |

### Cebra_shhs_oom2 — the SHHS baseline

The reference pipeline, run end-to-end on the [SHHS](https://sleepdata.org/datasets/shhs)
dataset (raw EDF + NSRR XML hypnograms). It is the version that has been pushed
hardest for accuracy and contains the memory-safe loading work needed to handle
SHHS at scale. This is the **best-performing** model so far (see *Results*).
→ [Cebra_shhs_oom2/README.md](Cebra_shhs_oom2/README.md)

### Cebra_arthur_data — cohort data + inference

Adapts the pipeline to a clinical **cohort**. Two things set it apart:

- It can run on a **single EEG channel**, which is what makes it usable on
  recordings with a minimal montage.
- It adds an **`inference/` entry point**: take the saved two-stage model
  (CEBRA + classifier) and score brand-new, **unlabelled** EDFs, producing
  hypnograms, per-epoch CSVs and probability plots — with a confidence threshold
  so only the epochs the model is sure about are scored. It can also compare its
  output against a U-Sleep hypnogram.

→ [Cebra_arthur_data/README.md](Cebra_arthur_data/README.md)

### Cebra_explainable — xCEBRA attribution

Same SHHS task, but swaps CEBRA for **xCEBRA**, whose Jacobian-regularised
encoder admits *attribution maps with identifiability guarantees*. On top of the
usual metrics it produces explainability figures showing **which features and
which temporal lags drive each stage**, aggregated per stage, per latent neuron,
per channel and per lag (the example figures in `Cebra_explainable/` are outputs
from a previous run).

**What still needs doing here**: write up an interpretation of
the Jacobian analyses, and use them to rank features — sum each feature's
attribution, keep the "best" ones, retrain with only those, repeat to converge
on a minimal high-value feature set (and try the same with the *worst* features
to see whether it makes a difference).

→ [Cebra_explainable/README.md](Cebra_explainable/README.md)

### Cebra_other_features — per-modality features

Same SHHS dataset and task as the baseline; the new idea is per-modality
processing.

Instead of treating every channel as EEG, this variant assigns each channel a
**modality** (EEG / EOG / EMG) and gives each its own **bandpass** and its own
**feature set**: a shared 32-feature broadband base for every channel, plus
modality-specific extras — EOG gets 7 (39 total), EMG gets 10 (42 total) to
capture the 30–60 Hz muscle tone the EEG bands miss. The per-modality logic lives
in `preprocessing/modalities.py`.

→ [Cebra_other_features/README.md](Cebra_other_features/README.md)

## Results

The strongest results so far:

- **`Cebra_shhs_oom2`** — ~**0.82** accuracy on SHHS.
- **`Cebra_arthur_data`** — ~**0.7** accuracy on a **single channel**.

For reproducible, fully-specified numbers (per-class F1, balanced accuracy,
Cohen's κ on a fixed 20-subject SHHS slice), see the *Outputs* section of each
sub-README. Across every variant, **N1 recall is the bottleneck** — the usual
sleep-staging pain point driven by class imbalance and inter-scorer noise.

## Roadmap / improvement tracks

Things to carry across all variants, with why each matters:

- [ ] **Confidence intervals + metrics everywhere.** Only `Cebra_arthur_data`
  currently reports a confidence-thresholded metric (accuracy on the epochs the
  model is sure about, with coverage). Generalise that to every variant and add
  **confidence intervals** to the headline metrics so runs
  can be compared honestly.
- [ ] **Bypass feature extraction.** Hand-crafted feature extraction is the slow,
  storage-heavy part of the pipeline (see *Known problems*). Explore feeding the
  **raw epoched signal** (`use_raw`) or a **learned feature extractor** (a CNN
  embedder) so the expensive feature stage can be skipped or replaced. Another
  option is to tokenise the signal (e.g. [NeuroRVQ](https://neurorvq.github.io/)).
- [ ] **Latent-space cluster stability.** Compute a per-stage mean and variance
  on the embeddings (mean resultant length / circular variance, since CEBRA is
  cosine) to quantify how tight and how separable each stage cluster is.
- [ ] **Finetune parameters.** Wider hyperparameter search over both the CEBRA
  encoder (architecture, output dim, temperature, iterations) and the classifier.
- [ ] **Merge per-modality features into the other variants.** Fold the
  `Cebra_other_features` per-modality feature/bandpass idea into the SHHS baseline
  and the explainable/inference variants.
- [ ] **Add explainability everywhere.** Bring the `Cebra_explainable` xCEBRA
  attribution path into the other variants.
- [ ] **Add inference everywhere.** Bring the `Cebra_arthur_data` saved-model
  scoring path (score new unlabelled EDFs → hypnograms) into the other variants.

## Known problems

- **Storage + time.** Feature extraction is slow and the preprocessed dataset is
  large. The per-subject `.npz` cache mitigates this (each subject is computed
  once, runs resume after interruption), but the first pass over a large cohort
  is still expensive — which is the main motivation for the *bypass feature
  extraction* track above.
- **N1 recall.** The lowest per-class score in every variant; bidirectional
  temporal context helps somewhat but class imbalance and scoring noise remain.
