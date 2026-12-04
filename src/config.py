"""All project settings in one place: paths, classes, prompts, experiment grid.

The task: a 10-class aircraft classifier. Class 0 is the rare class, NASA's X-59
(only k real photos for training). Classes 1-9 are common aircraft families from
FGVC-Aircraft, with plenty of photos each.

[Provided scaffolding: generated with Claude (Anthropic); see ATTRIBUTION.md]
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FGVC_DIR = DATA_DIR / "fgvc"                 # FGVC-Aircraft downloads here (torchvision)
X59_DIR = DATA_DIR / "x59"                   # NASA X-59 photos (see src/x59_data.py)
X59_RAW = X59_DIR / "raw"                    # downloaded images + metadata.csv
X59_MANIFEST = X59_DIR / "manifest.csv"      # final curated list with train_pool/val/test/ood splits
SYN_DIR = DATA_DIR / "synthetic"             # SYN_DIR/<set name>/*.png  (X-59 only)
LORA_DIR = ROOT / "models" / "lora"          # LORA_DIR/k<shots>/pytorch_lora_weights.safetensors
RESULTS_DIR = ROOT / "results"
RUNS_FILE = RESULTS_DIR / "runs.jsonl"       # one line per classifier run
TUNING_FILE = RESULTS_DIR / "tuning.json"    # chosen learning rate (src/run_experiments.py --stage tune)
FIG_DIR = RESULTS_DIR / "figures"

SD_MODEL_ID = "runwayml/stable-diffusion-v1-5"   # same model as HW7
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"   # same model as HW7

# ---------------------------------------------------------------- classes
RARE_NAME = "NASA X-59 quiet supersonic aircraft"
RARE_LABEL = 0
# FGVC-Aircraft "family" names (must match torchvision's FGVCAircraft(annotation_level="family").classes).
# Chosen to include look-alikes: sleek single-seat jets, two trainers/fighters, two business jets.
FGVC_FAMILIES = [
    "F-16", "F/A-18", "Eurofighter Typhoon", "Tornado", "Hawk T1",
    "Gulfstream", "Global Express", "Boeing 737", "Cessna 172",
]
CLASS_NAMES = ["X-59"] + FGVC_FAMILIES          # label i -> name (label 0 = X-59)
NUM_CLASSES = len(CLASS_NAMES)

# FGVC-Aircraft photos carry a 20-pixel copyright banner at the bottom. The X-59 photos don't,
# so a classifier could learn "banner = not X-59". We crop it off every FGVC image.
FGVC_BANNER_PX = 20
# Images per common class, so no family dominates (some families have many variants).
COMMON_TRAIN_PER_CLASS = 60
COMMON_VAL_PER_CLASS = 15
COMMON_TEST_PER_CLASS = 30

# Seed for choosing the k real X-59 training photos. Fixed, so the LoRA and the
# classifier always see the SAME real photos.
DATA_SEED = 1234

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

PROMPT_TEMPLATES = [
    "a photo of a {}, a type of aircraft.",
    "a photo of a {} flying in a clear sky.",
    "a photo of a {} parked on the runway.",
    "a side view photo of a {} jet.",
]

# ---------------------------------------------------------------- experiment grid
SHOTS = [5, 10, 20]                 # real X-59 training photos
RATIOS = [1, 2, 5]              # added X-59 images per real X-59 photo
SEEDS = [0, 1]
# none: real only | oversample: repeat the k real photos (classic augmentation baseline)
# text: plain Stable Diffusion | lora: LoRA-adapted SD | lora_clip: LoRA + CLIP filter
METHODS = ["oversample", "text", "lora", "lora_clip"]
N_GENERATE = 150                    # generated X-59 images per set (CLIP keeps up to 70%)


def class_name(label):
    return CLASS_NAMES[label]


def synthetic_dir(method, shots):
    """Folder of generated X-59 images: text -> SYN_DIR/text, lora -> SYN_DIR/lora_k5,
    lora_clip -> SYN_DIR/lora_clip_k5. Methods without generated images -> None."""
    if method in ("none", "oversample"):
        return None
    if method == "text":
        return SYN_DIR / "text"
    return SYN_DIR / f"{method}_k{shots}"
