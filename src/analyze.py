"""Turn results/runs.jsonl into tables and figures for the README and videos.

Outputs (results/ and results/figures/):
  summary.md                 mean ± std over seeds for every condition
  ablation.md                k=10, ratio 5: what each design choice adds (the ablation table)
  arch.md                    ResNet-18 vs ViT-B/16
  tuning.md                  learning-rate search on validation data
  figures/f1_vs_ratio.png    the main result: X-59 F1 vs ratio of extra images, per k
  figures/confusion_<run>.png
  figures/errors_<run>.png   misclassified test photos (error analysis)
  figures/real_vs_synthetic.png   real X-59 photos next to text / LoRA / LoRA+CLIP images
  figures/class_check.png    one photo per class

Usage:
    python -m src.analyze
    python -m src.analyze --confusion k10_none_r0_s0 k10_lora_clip_r5_s0 --errors k10_lora_clip_r5_s0
    python -m src.analyze --image_grid --shots 10
    python -m src.analyze --show_classes

[Provided scaffolding: generated with Claude (Anthropic); see ATTRIBUTION.md]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix

from . import config
from .data import fgvc_items, x59_files, x59_train_photos

METRICS = ["rare_f1", "rare_precision", "rare_recall", "accuracy", "macro_f1", "ood_render_recall"]
METHOD_LABELS = {"none": "real only", "oversample": "repeat real photos", "text": "plain Stable Diffusion",
                 "lora": "LoRA Stable Diffusion", "lora_clip": "LoRA + CLIP filter"}


def load_results():
    rows = []
    for line in open(config.RUNS_FILE):
        r = json.loads(line)
        rows.append({"shots": r["shots"], "method": r["method"], "ratio": r["ratio"], "seed": r["seed"],
                     "arch": r.get("arch", "resnet18"), **{m: r["test"].get(m, np.nan) for m in METRICS}})
    return pd.DataFrame(rows)


def fmt(df, keys):
    g = df.groupby(keys)[METRICS].agg(["mean", "std"])
    table = pd.DataFrame(index=g.index)
    for m in METRICS:
        table[m] = [("–" if np.isnan(a) else f"{a:.3f} ± {0 if np.isnan(s) else s:.3f}") for a, s in g[m].values]
    return g, table.reset_index()


def plot_main(df):
    res = df[df.arch == "resnet18"]
    g = res.groupby(["shots", "method", "ratio"])["rare_f1"].agg(["mean", "std"]).reset_index()
    ks = sorted(g.shots.unique())
    fig, axes = plt.subplots(1, len(ks), figsize=(5 * len(ks), 4), squeeze=False, sharey=True)
    for ax, k in zip(axes[0], ks):
        sub = g[g.shots == k]
        base = sub[sub.method == "none"]
        if len(base):
            ax.axhline(base["mean"].iloc[0], color="gray", ls="--", label=METHOD_LABELS["none"])
        for method in config.METHODS:
            s = sub[sub.method == method].sort_values("ratio")
            if len(s):
                ax.errorbar(s.ratio, s["mean"], yerr=s["std"].fillna(0), marker="o", capsize=3,
                            label=METHOD_LABELS[method])
        ax.set_xscale("log"); ax.set_xticks(config.RATIOS, [str(r) for r in config.RATIOS])
        ax.set_title(f"{k} real X-59 photos"); ax.set_xlabel("extra X-59 images per real photo")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("X-59 F1 on real test photos"); axes[0][0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "f1_vs_ratio.png", dpi=140); plt.close(fig)


def ablation(df, shots=10, ratio=5):
    sub = df[(df.arch == "resnet18") & (df.shots == shots) & ((df.ratio == ratio) | (df.method == "none"))]
    _, t = fmt(sub, ["method"])
    t["method"] = pd.Categorical(t["method"], ["none", "oversample", "text", "lora", "lora_clip"], ordered=True)
    t = t.sort_values("method")
    t.insert(1, "what changes", t["method"].map({
        "none": "baseline: real photos only", "oversample": "+ repeated real photos (classic augmentation)",
        "text": "+ generated images, prompt only", "lora": "+ generator adapted to the real photos (LoRA)",
        "lora_clip": "+ generated images filtered with CLIP"}))
    return t


def test_items():
    """Test images in the same order as the test DataLoader (FGVC first, then X-59)."""
    return fgvc_items("test") + [(p, config.RARE_LABEL, False) for p in x59_files("test")]


def plot_confusion(run_id):
    d = np.load(config.RESULTS_DIR / "preds" / f"{run_id}.npz")
    cm = confusion_matrix(d["y_true"], d["y_pred"], labels=list(range(config.NUM_CLASSES)))
    cm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(config.NUM_CLASSES), config.CLASS_NAMES, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(config.NUM_CLASSES), config.CLASS_NAMES, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(run_id)
    fig.colorbar(im, fraction=0.046); fig.tight_layout()
    fig.savefig(config.FIG_DIR / f"confusion_{run_id}.png", dpi=140); plt.close(fig)


def plot_errors(run_id, max_n=16):
    """Missed X-59 photos and false alarms (other aircraft called X-59)."""
    d = np.load(config.RESULTS_DIR / "preds" / f"{run_id}.npz")
    items = test_items()
    assert len(items) == len(d["y_true"]), "test set changed since this run"
    rare = config.RARE_LABEL
    wrong = [i for i in range(len(items)) if d["y_true"][i] != d["y_pred"][i]
             and rare in (d["y_true"][i], d["y_pred"][i])][:max_n]
    if not wrong:
        print(f"{run_id}: no X-59 errors"); return
    cols = 4
    fig, axes = plt.subplots((len(wrong) + cols - 1) // cols, cols, figsize=(12, 3 * ((len(wrong) + 3) // 4)),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong):
        img = Image.open(items[i][0]).convert("RGB")
        if items[i][2]:
            img = img.crop((0, 0, img.width, img.height - config.FGVC_BANNER_PX))
        ax.imshow(img)
        ax.set_title(f"true {config.class_name(d['y_true'][i])}\npred {config.class_name(d['y_pred'][i])}",
                     fontsize=9)
    fig.suptitle(f"X-59 errors: {run_id}"); fig.tight_layout()
    fig.savefig(config.FIG_DIR / f"errors_{run_id}.png", dpi=110); plt.close(fig)


def image_grid(shots, n=5):
    rows = [("real photos", [Path(p) for p in x59_train_photos(shots)][:n])]
    for method in ["text", "lora", "lora_clip"]:
        folder = config.synthetic_dir(method, shots)
        rows.append((METHOD_LABELS[method], sorted(folder.glob("*.png"))[:n] if folder.exists() else []))
    fig, axes = plt.subplots(len(rows), n, figsize=(2.4 * n, 2.6 * len(rows)), squeeze=False)
    for r, (label, files) in enumerate(rows):
        for c in range(n):
            ax = axes[r][c]; ax.axis("off")
            if c < len(files):
                ax.imshow(Image.open(files[c]).convert("RGB"))
        axes[r][0].set_title(label, loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "real_vs_synthetic.png", dpi=120); plt.close(fig)


def show_classes():
    train = fgvc_items("train")
    files = [x59_files("train_pool")[0]] + [next(p for p, y, _ in train if y == lbl)
                                            for lbl in range(1, config.NUM_CLASSES)]
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.5))
    for ax, lbl, f in zip(axes.flat, range(config.NUM_CLASSES), files):
        ax.imshow(Image.open(f).convert("RGB")); ax.set_title(f"{lbl}: {config.class_name(lbl)}", fontsize=9)
        ax.axis("off")
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "class_check.png", dpi=110); plt.close(fig)
    print("Saved results/figures/class_check.png: check each title matches its photo.")


def write_md(name, df_or_text):
    text = df_or_text if isinstance(df_or_text, str) else df_or_text.to_markdown(index=False)
    (config.RESULTS_DIR / name).write_text(text + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--confusion", nargs="*", default=[])
    p.add_argument("--errors", nargs="*", default=[])
    p.add_argument("--image_grid", action="store_true")
    p.add_argument("--shots", type=int, default=10)
    p.add_argument("--show_classes", action="store_true")
    a = p.parse_args()
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    if a.show_classes:
        show_classes(); return
    if a.image_grid:
        image_grid(a.shots); print("Saved results/figures/real_vs_synthetic.png"); return

    df = load_results()
    _, summary = fmt(df, ["arch", "shots", "method", "ratio"])
    write_md("summary.md", summary)
    print(summary.to_string(index=False))
    if ((df.arch == "resnet18") & (df.shots == 10)).any():
        write_md("ablation.md", ablation(df))
    if (df.arch == "vit_b_16").any():
        sub = df[(df.shots == 10) & (((df.method == "lora_clip") & (df.ratio == 5)) | (df.method == "none"))]
        write_md("arch.md", fmt(sub, ["method", "arch"])[1])
    if config.TUNING_FILE.exists():
        t = json.load(open(config.TUNING_FILE))
        lines = ["| learning rate | mean validation macro-F1 |", "| --- | --- |"]
        lines += [f"| {lr} | {v:.3f} |" for lr, v in t["mean_val_macro_f1_by_lr"].items()]
        write_md("tuning.md", "\n".join(lines) + f"\n\nChosen: {t['chosen_lr']} ({t['note']}).")
    plot_main(df)
    for run_id in a.confusion:
        plot_confusion(run_id)
    for run_id in a.errors:
        plot_errors(run_id)
    print("Saved tables in results/ and figures in results/figures/")


if __name__ == "__main__":
    main()
