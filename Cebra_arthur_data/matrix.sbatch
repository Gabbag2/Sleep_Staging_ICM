#!/bin/bash
#SBATCH --job-name=cebra_matrix
#SBATCH --output=/network/iss/dreamteam/FM_Sleep/Cebra_arthur_data/logs/%x-%j.out
#SBATCH --error=/network/iss/dreamteam/FM_Sleep/Cebra_arthur_data/logs/%x-%j.err
#SBATCH --chdir=/network/iss/dreamteam/FM_Sleep
#SBATCH --time=00:15:00
#SBATCH --partition=gpu-all
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -e

module load miniforge/24.11.3-0
eval "$(conda shell.bash hook)"
conda activate sleepfm_env

echo "Job started on $(hostname)"
echo "Working directory: $(pwd)"

# ============================================================
# EDIT THESE TWO PATHS, then: sbatch matrix.sbatch
# ============================================================
# 1) U-Sleep soft hypnogram (*_hypnogram_raw.npy)
NPY=/network/iss/dreamteam/FM_Sleep/huru_data/ALC_2026-06-01_Fp1-Fp2_edf_hypnogram_raw.npy

# 2) Our per-epoch predictions CSV (written by the inference run; the script
#    auto-detects the label column, so *_argmax.csv or *_predictions.csv work).
PRED=/network/iss/dreamteam/FM_Sleep/Cebra_arthur_data/outputs/inference/ALC_2026-06-01_Fp1-Fp2_edf_argmax.csv
# ============================================================

# Output PNG is written next to the predictions CSV.
OUTPUT=$(dirname "$PRED")/usleep_vs_me_confusion.png

python "/network/iss/dreamteam/FM_Sleep/Cebra_arthur_data/inference/u-sleep-vs-me.py" \
    --npy "$NPY" --pred "$PRED" --output "$OUTPUT"

echo "Done. Confusion matrix -> $OUTPUT"
