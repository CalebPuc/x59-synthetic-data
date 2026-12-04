"""Use CLIP to keep only the generated X-59 images that really look like the X-59,
and measure CLIP's zero-shot accuracy on the real test photos as a reference.

CLIP has probably never seen the X-59, so text like "a photo of the X-59" is a weak
reference. Instead each class is represented by the AVERAGE CLIP IMAGE EMBEDDING of
real photos (a "prototype"): the k real X-59 training photos for the X-59, and real
FGVC training photos for the other 9 aircraft. A generated image is kept only if it is
closest to the X-59 prototype, and the closest ones are kept first.

Usage:
    python -m src.clip_filter --shots 10          # lora_k10 -> lora_clip_k10
    python -m src.clip_filter --zero_shot         # CLIP text zero-shot baseline on real test photos

[Provided scaffolding: generated with Claude (Anthropic); see ATTRIBUTION.md]
[TODO 10 written by: Caleb Pucylowski]
"""
import argparse
import json
import shutil

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from . import config
from .data import fgvc_items, x59_files, x59_train_photos


def select_images(sims, class_pos, keep_frac):
    """Decide which generated images of ONE class to keep.

    Args:
        sims:      torch tensor (N images, C classes): cosine similarity between each
                   generated image and every class's prototype
        class_pos: which column is the class these images were generated for
        keep_frac: fraction of the N images to keep at most (e.g. 0.7)
    Returns:
        list of row indices to keep, best (highest similarity to class_pos) first
    """
    # ---------------------------------------------------------------- TODO 10
    #   1. an image is a candidate only if CLIP's best-matching class (argmax over
    #      the row) IS class_pos; otherwise CLIP thinks it shows a different aircraft
    #   2. sort the candidates by their similarity to class_pos, highest first
    #   3. keep at most int(round(keep_frac * N)) of them
    #   4. return a plain list of ints
    n = sims.shape[0]
    candidates = [i for i in range(n) if sims[i].argmax().item() == class_pos]
    candidates.sort(key=lambda i: sims[i, class_pos].item(), reverse=True)
    max_keep = int(round(keep_frac * n))
    return candidates[:max_keep]


# ======================================================================
# Provided below: CLIP embeddings (same code pattern as HW7 Task 1).
# ======================================================================
class Clip:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(config.CLIP_MODEL_ID).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_ID)

    @torch.no_grad()
    def text_embeddings(self, texts):
        t = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)
        out = self.model.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
        emb = self.model.text_projection(out.pooler_output)
        return (emb / emb.norm(dim=-1, keepdim=True)).cpu()

    @torch.no_grad()
    def image_embeddings(self, images, batch_size=32):
        rows = []
        for s in range(0, len(images), batch_size):
            px = self.processor(images=images[s:s + batch_size], return_tensors="pt").to(self.device)
            out = self.model.vision_model(pixel_values=px["pixel_values"])
            emb = self.model.visual_projection(out.pooler_output)
            rows.append((emb / emb.norm(dim=-1, keepdim=True)).cpu())
        return torch.cat(rows)


def _load(items):
    """PIL images from (path, label, crop_banner) tuples, FGVC banner removed."""
    out = []
    for path, _, crop in items:
        img = Image.open(path).convert("RGB")
        if crop:
            img = img.crop((0, 0, img.width, img.height - config.FGVC_BANNER_PX))
        out.append(img)
    return out


def prototypes(clip, shots, per_class=30):
    """(C, D): normalized mean image embedding per class; row 0 = the k real X-59 photos."""
    rows = [clip.image_embeddings([Image.open(f).convert("RGB") for f in x59_train_photos(shots)]).mean(0)]
    common = fgvc_items("train")
    for label in range(1, config.NUM_CLASSES):
        items = [it for it in common if it[1] == label][:per_class]
        rows.append(clip.image_embeddings(_load(items)).mean(0))
    protos = torch.stack(rows)
    return protos / protos.norm(dim=-1, keepdim=True)


def filter_lora_set(clip, shots, keep_frac):
    src, dst = config.synthetic_dir("lora", shots), config.synthetic_dir("lora_clip", shots)
    files = sorted(src.glob("*.png"))
    sims = clip.image_embeddings([Image.open(f).convert("RGB") for f in files]) @ prototypes(clip, shots).T
    keep = select_images(sims, config.RARE_LABEL, keep_frac)
    shutil.rmtree(dst, ignore_errors=True); dst.mkdir(parents=True)
    for i in keep:
        shutil.copy(files[i], dst / files[i].name)
    closest = sims.argmax(1).tolist()
    rejected_as = {config.class_name(c): closest.count(c) for c in range(1, config.NUM_CLASSES) if closest.count(c)}
    stats = {"generated": len(files), "kept": len(keep), "rejected_closest_to": rejected_as}
    print(f"lora_k{shots}: kept {len(keep)}/{len(files)}; rejected images looked most like {rejected_as}")
    with open(config.RESULTS_DIR / f"clip_filter_k{shots}.json", "w") as f:
        json.dump(stats, f, indent=2)


def zero_shot(clip):
    """CLIP with text prompts only (no training) on the real test photos, as a reference point."""
    names = [config.RARE_NAME] + config.FGVC_FAMILIES
    text = clip.text_embeddings([config.PROMPT_TEMPLATES[0].format(n) for n in names])
    items = fgvc_items("test") + [(p, config.RARE_LABEL, False) for p in x59_files("test")]
    pred = (clip.image_embeddings(_load(items)) @ text.T).argmax(1)
    y = torch.tensor([it[1] for it in items])
    res = {"accuracy": float((pred == y).float().mean()),
           "x59_recall": float((pred[y == config.RARE_LABEL] == config.RARE_LABEL).float().mean()),
           "n_test": len(items)}
    print(f"CLIP zero-shot on real test photos: {res}")
    with open(config.RESULTS_DIR / "clip_zero_shot.json", "w") as f:
        json.dump(res, f, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shots", type=int)
    p.add_argument("--keep_frac", type=float, default=0.7)
    p.add_argument("--zero_shot", action="store_true")
    a = p.parse_args()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    clip = Clip()
    if a.zero_shot:
        zero_shot(clip)
    if a.shots:
        filter_lora_set(clip, a.shots, a.keep_frac)


if __name__ == "__main__":
    main()
