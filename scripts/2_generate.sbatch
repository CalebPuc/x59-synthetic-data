#!/bin/bash
# Generate X-59 images (plain SD + one set per LoRA), CLIP-filter the LoRA sets, CLIP zero-shot baseline.
# Resumable. Submit after the LoRA job:  sbatch --dependency=afterok:<lora job id> scripts/2_generate.sbatch
# [Provided scaffolding: generated with Claude (Anthropic); see ATTRIBUTION.md]
#SBATCH --job-name=generate
#SBATCH -p compsci-gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
source ~/x59-env/bin/activate
python -m src.generate --method text
for K in $(python -c "from src import config; print(*config.SHOTS)"); do
  python -m src.generate --method lora --shots "$K"
  python -m src.clip_filter --shots "$K"
done
python -m src.clip_filter --zero_shot
python -m src.analyze --image_grid --shots 10
