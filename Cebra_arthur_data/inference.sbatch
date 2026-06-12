#!/bin/bash
#SBATCH --job-name=cebra_inference
#SBATCH --output=/network/iss/dreamteam/FM_Sleep/Cebra_arthur_data/logs/%x-%j.out
#SBATCH --error=/network/iss/dreamteam/FM_Sleep/Cebra_arthur_data/logs/%x-%j.err
#SBATCH --chdir=/network/iss/dreamteam/FM_Sleep
#SBATCH --time=01:00:00
#SBATCH --partition=gpu-all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G

set -e

module load miniforge/24.11.3-0
eval "$(conda shell.bash hook)"
conda activate sleepfm_env

echo "Job started on $(hostname)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "Working directory: $(pwd)"

python - <<'PY'
import torch
print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

# Folder of new *.edf recordings to score (or a single .edf file). Edit this.
INPUT=/network/iss/dreamteam/FM_Sleep/huru_data

# Channel name in the NEW EDFs. These recordings name their single frontal
# channel "Fp1-Fp2" (a bipolar derivation) instead of the training name, so we
# override config['channels'] here. Keep the same number of channels as training.
CHANNELS=Fp1-Fp2

python -m Cebra_arthur_data.inference.inference --input "$INPUT" --channels "$CHANNELS"
