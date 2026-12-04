"""Run every experiment, skipping any already finished. Three stages:

  --stage tune   learning-rate search on VALIDATION data (k=10; real-only and lora_clip x5;
                 lr in {1e-4, 3e-4, 1e-3}). Saves the best lr to results/tuning.json.
  --stage main   the full grid with the tuned lr:
                 k in {5, 10, 20} real X-59 photos
                 x [none] + {oversample, text, lora, lora_clip} x ratio {1, 2, 5, 10}
                 x 3 seeds = 153 runs
  --stage arch   ResNet-18 vs ViT-B/16 at k=10 for real-only and lora_clip x5 (3 seeds each)

Usage:
    python -m src.run_experiments --stage tune
    python -m src.run_experiments --stage main [--dry_run]
    python -m src.run_experiments --stage arch

[Provided scaffolding: generated with Claude (Anthropic); see ATTRIBUTION.md]
"""
import argparse
import json

import numpy as np

from . import config
from .train_classifier import make_run_id, run_experiment

TUNE_LRS = [1e-4, 3e-4, 1e-3]
TUNE_CONDITIONS = [(10, "none", 0), (10, "lora_clip", 5)]
TUNE_RUNS = config.RESULTS_DIR / "tuning_runs.jsonl"
DEFAULT_LR = 3e-4


def done_ids(path):
    if not path.exists():
        return set()
    return {json.loads(line)["run_id"] for line in open(path) if line.strip()}


def tuned_lr():
    if config.TUNING_FILE.exists():
        return json.load(open(config.TUNING_FILE))["chosen_lr"]
    print(f"WARNING: no {config.TUNING_FILE}; using lr={DEFAULT_LR}. Run --stage tune first.")
    return DEFAULT_LR


def stage_tune(dry_run):
    done = done_ids(TUNE_RUNS)
    for shots, method, ratio in TUNE_CONDITIONS:
        for lr in TUNE_LRS:
            tag = f"lr{lr:g}"
            if make_run_id(shots, method, ratio, 0, tag=tag) in done or dry_run:
                continue
            run_experiment(shots, method, ratio, 0, lr=lr, tag=tag, runs_file=TUNE_RUNS)
    if dry_run or not TUNE_RUNS.exists():
        return
    rows = [json.loads(line) for line in open(TUNE_RUNS) if line.strip()]
    table = {f"{lr:g}": float(np.mean([r["best_val_macro_f1"] for r in rows if r["lr"] == lr]))
             for lr in TUNE_LRS if any(r["lr"] == lr for r in rows)}
    best = max(table, key=table.get)
    json.dump({"chosen_lr": float(best), "mean_val_macro_f1_by_lr": table,
               "note": "chosen on validation data only; test data never used for this choice"},
              open(config.TUNING_FILE, "w"), indent=2)
    print(f"validation macro-F1 by lr: {table} -> chosen lr {best}")


def main_conditions():
    runs = []
    for shots in config.SHOTS:
        for seed in config.SEEDS:
            runs.append((shots, "none", 0, seed))              # real photos only (baseline)
            for method in config.METHODS:
                for ratio in config.RATIOS:
                    runs.append((shots, method, ratio, seed))
    return runs


def stage_grid(conditions, arch, dry_run):
    lr = tuned_lr()
    done = done_ids(config.RUNS_FILE)
    todo = [c for c in conditions if make_run_id(*c, arch=arch) not in done]
    print(f"{len(todo)} runs to do, {len(conditions) - len(todo)} already done (lr={lr}, arch={arch})")
    for i, (shots, method, ratio, seed) in enumerate(todo, 1):
        print(f"\n=== {i}/{len(todo)}")
        if not dry_run:
            run_experiment(shots, method, ratio, seed, arch=arch, lr=lr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["tune", "main", "arch"], required=True)
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if a.stage == "tune":
        stage_tune(a.dry_run)
    elif a.stage == "main":
        stage_grid(main_conditions(), "resnet18", a.dry_run)
    else:
        conds = [(10, m, r, s) for m, r in [("none", 0), ("lora_clip", 5)] for s in config.SEEDS]
        stage_grid(conds, "vit_b_16", a.dry_run)


if __name__ == "__main__":
    main()
