# Models

- `lora/k5/`, `lora/k10/`, `lora/k20/`: the X-59 LoRA adapters for Stable Diffusion 1.5 (about 3 MB each),
  written by `src/train_lora.py`. Load with `pipe.load_lora_weights("models/lora/k10")`.
- Classifier code: `src/models.py` (ResNet-18 and ViT-B/16). Classifiers are retrained per run and not saved;
  their predictions are in `results/preds/` and metrics in `results/runs.jsonl`.
- Base models (downloaded by `scripts/setup_env.sh`): `runwayml/stable-diffusion-v1-5`,
  `openai/clip-vit-base-patch32`, torchvision ImageNet weights for ResNet-18 and ViT-B/16.
