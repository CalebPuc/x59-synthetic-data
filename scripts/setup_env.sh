#!/bin/bash
# One-time setup: Python environment, Jupyter kernel, FGVC-Aircraft and model downloads.
# Run from the project folder:  bash scripts/setup_env.sh
# (The X-59 photos are downloaded and curated separately: see SETUP.md step 4.)
# [Provided scaffolding: generated with Claude (Anthropic); see ATTRIBUTION.md]
set -e
python3 -m venv ~/x59-env
source ~/x59-env/bin/activate
pip install --upgrade pip
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m ipykernel install --user --name x59 --display-name "X-59 Project"

python - <<'PY'
from huggingface_hub import snapshot_download
from torchvision import datasets, models
from src import config
for s in ("trainval", "test"):      # about 2.7 GB
    d = datasets.FGVCAircraft(root=str(config.FGVC_DIR), split=s, annotation_level="family", download=True)
    print("FGVC", s, len(d), "images")
    missing = [f for f in config.FGVC_FAMILIES if f not in d.classes]
    assert not missing, f"not FGVC families: {missing}"
snapshot_download(config.SD_MODEL_ID,   # only the parts we use (skips ~11 GB of extra checkpoints)
                  allow_patterns=["model_index.json", "*/*.json", "*/*.txt", "*/*.safetensors"],
                  ignore_patterns=["*non_ema*", "*fp16*", "safety_checker/*"])
snapshot_download(config.CLIP_MODEL_ID)
models.resnet18(weights="DEFAULT"); models.vit_b_16(weights="DEFAULT")
import torch; print("CUDA available:", torch.cuda.is_available())
PY
echo "Setup done. Next time just run: source ~/x59-env/bin/activate"
