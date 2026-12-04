#!/bin/bash
# Train one X-59 LoRA per k (5, 10, 20 real photos). Resumable: finished LoRAs are skipped.
# Submit from the project folder:  sbatch scripts/1_train_loras.sbatch
# Check the GPU partition name with `sinfo` and change -p below if needed.
# [Provided scaffolding: generated with Claude (Anthropic); see ATTRIBUTION.md]
#SBATCH --job-name=lora
#SBATCH -p compsci-gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
source ~/x59-env/bin/activate
for K in $(python -c "from src import config; print(*config.SHOTS)"); do
  python -m src.train_lora --shots "$K"
done
