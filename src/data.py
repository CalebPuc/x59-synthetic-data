"""Loading the X-59 photos, the FGVC-Aircraft photos and generated X-59 images.

[Provided scaffolding: generated with Claude (Anthropic); see ATTRIBUTION.md]
[TODO 1 and TODO 2 written by: Caleb Pucylowski]
"""
import csv
import random
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from . import config

NORMALIZE = transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)


def build_transforms(train):
    """Image preprocessing for the classifier.

    Evaluation (provided): resize, center-crop to 224x224, tensor, normalize.
    Training: random augmentation, then tensor + normalize.
    """
    if not train:
        return transforms.Compose([transforms.Resize(256), transforms.CenterCrop(config.IMAGE_SIZE),
                                   transforms.ToTensor(), NORMALIZE])

    # ---------------------------------------------------------------- TODO 1
    # Return a transforms.Compose([...]) for TRAINING images that:
    #   - uses at least 4 augmentation techniques (cropping, flipping, rotation,
    #     brightness/contrast changes, ...). The rubric item asks for 4+.
    #   - produces a 3 x config.IMAGE_SIZE x config.IMAGE_SIZE tensor
    #   - ends with transforms.ToTensor() and then NORMALIZE (in that order)
    # Think: which augmentations keep an aircraft photo realistic? (Planes are rarely
    #   upside down, so no vertical flips.) Should you randomly change the HUE (color)?
    #   Write your reasoning in a comment; it's a design decision for your README.
    # I want to avoid hue jitter color is part of what identifies an aircraft (the X-59's white
    #   NASA paint scheme with red and blue trim, airline liveries). Thus shifting hue
    #   could make one plane look like another. Only brightness, contrast, and
    #   saturation vary to imitate different lighting and cameras.
    # Docs: https://pytorch.org/vision/stable/transforms.html
    return transforms.Compose([transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.6, 1.0)),
                               transforms.RandomHorizontalFlip(), transforms.RandomRotation(15),
                               transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                               transforms.ToTensor(), NORMALIZE])


def sample_k_shot(labels, classes, k, seed):
    """Choose which real photos are used for training.

    Args:
        labels:  list of ints, labels[i] is the class of dataset image i
        classes: list of class indices we care about (here [config.RARE_LABEL])
        k:       number of photos to choose per class
        seed:    random seed

    Returns:
        list of dataset indices containing exactly k images of each class.
    """
    # ---------------------------------------------------------------- TODO 2
    # Requirements (tests/check_todos.py checks all of these):
    #   - exactly k indices per class in `classes`, and no other classes
    #   - the SAME seed must always give the SAME indices (reproducibility!)
    #   - raise ValueError if some class has fewer than k images
    # Hints: create your own generator with random.Random(seed) instead of the
    #   global `random`, collect each class's indices first (sorted), then use
    #   rng.sample(...).
    rng = random.Random(seed)
    results = []
    for class_ob in classes:
        pool = []
        for index, label in enumerate(labels):
            if label == class_ob:
                pool.append(index)
        pool = sorted(pool)
        if len(pool) < k:
            raise ValueError(f"Class {class_ob} has only {len(pool)} images, but k={k} were requested.")
        results.extend(rng.sample(pool, k))
    return results


# ======================================================================
# Provided below: you don't need to change anything past this line.
# ======================================================================
def _seeded_shuffle(items, seed):
    items = sorted(items)
    random.Random(seed).shuffle(items)
    return items


def fgvc_items(split):
    """(path, label, crop_banner) for the 9 common classes. Uses torchvision's FGVCAircraft at
    family level; splits: 'train' uses FGVC trainval, 'val'/'test' split FGVC's test set in two."""
    base = datasets.FGVCAircraft(root=str(config.FGVC_DIR), split="trainval" if split == "train" else "test",
                                 annotation_level="family", download=True)
    missing = [f for f in config.FGVC_FAMILIES if f not in base.classes]
    if missing:
        raise ValueError(f"Not FGVC families: {missing}. Available: {base.classes}")
    items = []
    for new_label, fam in enumerate(config.FGVC_FAMILIES, start=1):
        fam_idx = base.classes.index(fam)
        paths = [str(p) for p, y in zip(base._image_files, base._labels) if y == fam_idx]
        paths = _seeded_shuffle(paths, config.DATA_SEED + new_label)
        if split == "train":
            chosen = paths[:config.COMMON_TRAIN_PER_CLASS]
        elif split == "val":
            chosen = paths[:config.COMMON_VAL_PER_CLASS]
        else:
            chosen = paths[config.COMMON_VAL_PER_CLASS:config.COMMON_VAL_PER_CLASS + config.COMMON_TEST_PER_CLASS]
        items += [(p, new_label, True) for p in chosen]
    return items


def x59_files(split):
    """Sorted X-59 image paths for one manifest split: train_pool, val, test or ood."""
    if not config.X59_MANIFEST.exists():
        raise FileNotFoundError(f"{config.X59_MANIFEST} missing: run the three src.x59_data steps first")
    with open(config.X59_MANIFEST) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    return sorted(str(config.X59_RAW / r["file"]) for r in rows)


def x59_train_photos(shots):
    """The k real X-59 training photos (same ones for the LoRA and the classifier)."""
    pool = x59_files("train_pool")
    idx = sample_k_shot([config.RARE_LABEL] * len(pool), [config.RARE_LABEL], shots, config.DATA_SEED)
    return [pool[i] for i in sorted(idx)]


class ImageList(Dataset):
    """Images from (path, label, crop_banner) tuples. crop_banner removes FGVC's copyright strip."""

    def __init__(self, items, transform):
        self.items, self.transform = list(items), transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y, crop = self.items[i]
        img = Image.open(path).convert("RGB")
        if crop:
            img = img.crop((0, 0, img.width, img.height - config.FGVC_BANNER_PX))
        return self.transform(img), y


def synthetic_items(folder, n, seed):
    files = sorted(Path(folder).glob("*.png"))
    if len(files) < n:
        print(f"WARNING: {folder} has {len(files)} images, wanted {n}")
    return [(str(f), config.RARE_LABEL, False) for f in random.Random(seed).sample(files, min(n, len(files)))]


def build_loaders(shots, method, ratio, seed, batch_size=32, num_workers=4):
    """Train = common-class photos + k real X-59 photos + ratio*k extra X-59 images
    (repeats of the real ones for 'oversample', generated ones for text/lora/lora_clip).
    Validation, test and ood = real photos only (ood = NASA artist renders of the X-59)."""
    rare = [(p, config.RARE_LABEL, False) for p in x59_train_photos(shots)]
    common = fgvc_items("train")
    train_items = common + rare
    n_extra = ratio * shots if method != "none" else 0
    if method == "oversample":
        train_items += (rare * ratio)[:n_extra]
    elif n_extra:
        train_items += synthetic_items(config.synthetic_dir(method, shots), n_extra, seed)

    tf_train, tf_eval = build_transforms(train=True), build_transforms(train=False)
    split_items = {s: fgvc_items(s) + [(p, config.RARE_LABEL, False) for p in x59_files(s)]
                   for s in ("val", "test")}
    loaders = {
        "train": DataLoader(ImageList(train_items, tf_train), batch_size=batch_size, shuffle=True,
                            num_workers=num_workers),
        "val": DataLoader(ImageList(split_items["val"], tf_eval), batch_size=64, num_workers=num_workers),
        "test": DataLoader(ImageList(split_items["test"], tf_eval), batch_size=64, num_workers=num_workers),
    }
    ood = [(p, config.RARE_LABEL, False) for p in x59_files("ood")]
    if ood:
        loaders["ood"] = DataLoader(ImageList(ood, tf_eval), batch_size=64, num_workers=num_workers)
    counts = {"n_train": len(train_items), "n_rare_real": len(rare),
              "n_rare_extra": len(train_items) - len(rare) - len(common), "n_val": len(split_items["val"]), "n_test": len(split_items["test"]),
              "n_ood": len(ood)}
    return loaders, counts
