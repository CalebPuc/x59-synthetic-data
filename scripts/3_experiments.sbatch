#!/bin/bash
# Learning-rate tuning, the 153-run main grid, the ResNet vs ViT comparison, then tables and figures.
# Resumable: if the job hits its time limit, just submit it again.
# Submit after generation:  sbatch --dependency=afterok:<generate job id> scripts/3_experiments.sbatch
# [Provided scaffolding: generated with Claude (Anthropic); see ATTRIBUTION.md]
#SBATCH --job-name=experiments
#SBATCH -p compsci-gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
source ~/x59-env/bin/activate
python -m src.run_experiments --stage tune
python -m src.run_experiments --stage main
python -m src.analyze --confusion k10_none_r0_s0 k10_lora_clip_r5_s0 --errors k10_none_r0_s0 k10_lora_clip_r5_s0
