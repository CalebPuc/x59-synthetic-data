"""Sanity checks on finished experiments. Run from the project folder:

    python -m tests.verify_results

Checks: every planned run finished exactly once; image counts per run match the plan; the test set is the
same for every run; the X-59 photo splits don't overlap; enough generated images existed; metrics are
in range; and a real-only baseline that is clearly better than chance.

[Provided scaffolding: generated with Claude (Anthropic); see ATTRIBUTION.md]
"""
import csv
import json
from collections import Counter

import numpy as np

from src import config
from src.run_experiments import main_conditions
from src.train_classifier import make_run_id

problems, notes = [], []


def check(ok, message):
    (notes if ok else problems).append(("OK   " if ok else "FAIL ") + message)


runs = [json.loads(line) for line in open(config.RUNS_FILE) if line.strip()]
ids = Counter(r["run_id"] for r in runs)
planned = {make_run_id(*c) for c in main_conditions()}
check(not (planned - set(ids)), f"all {len(planned)} planned runs finished "
      f"(missing: {sorted(planned - set(ids))[:5]})")
check(all(n == 1 for n in ids.values()), f"no run recorded twice (duplicates: {[k for k, n in ids.items() if n > 1][:5]})")

bad_counts = [r["run_id"] for r in runs
              if r["n_rare_real"] != r["shots"] or r["n_rare_extra"] != (0 if r["method"] == "none" else r["ratio"] * r["shots"])]
check(not bad_counts, f"each run used k real X-59 photos and ratio x k extra images (wrong: {bad_counts[:5]})")
check(len({(r["n_val"], r["n_test"]) for r in runs}) == 1,
      f"every run used the same validation and test sets ({sorted({(r['n_val'], r['n_test']) for r in runs})})")

rows = list(csv.DictReader(open(config.X59_MANIFEST)))
by_split = {s: {r["file"] for r in rows if r["split"] == s} for s in ("train_pool", "val", "test")}
check(not (by_split["train_pool"] & by_split["test"]) and not (by_split["val"] & by_split["test"])
      and not (by_split["train_pool"] & by_split["val"]), "no X-59 photo appears in two splits")
groups = {}
for r in rows:
    if r["split"] != "ood":
        groups.setdefault(r["group"], set()).add(r["split"])
check(all(len(s) == 1 for s in groups.values()), "no photo shoot is split across train / validation / test")

for method in ("text", "lora", "lora_clip"):
    shots = [max(config.SHOTS)] if method == "text" else config.SHOTS   # one shared text set
    for k in shots:
        folder = config.synthetic_dir(method, k)
        n = len(list(folder.glob("*.png"))) if folder.exists() else 0
        need = max(config.RATIOS) * k
        check(n >= need, f"{folder.name}: {n} generated images (largest run needs {need})")

vals = [v for r in runs for k, v in r["test"].items() if k != "per_class_recall" and isinstance(v, float)]
check(all(0 <= v <= 1 for v in vals) and not any(np.isnan(vals)), "all metrics are between 0 and 1, no NaNs")

base = [r["test"]["accuracy"] for r in runs if r["method"] == "none"]
chance = 1 / config.NUM_CLASSES
check(bool(base) and min(base) > 3 * chance,
      f"real-only baseline accuracy {min(base):.2f}-{max(base):.2f} is far above chance ({chance:.2f})")
seeds = {}
for r in runs:
    seeds.setdefault((r["shots"], r["method"], r["ratio"]), []).append(r["test"]["rare_f1"])
spread = max((max(v) - min(v) for v in seeds.values() if len(v) > 1), default=0)
notes.append(f"INFO largest X-59 F1 difference between seeds of one condition: {spread:.3f} "
             f"(each X-59 test photo is worth about {1 / max(1, len(by_split['test'])):.2f} recall)")
notes.append(f"INFO {len(runs)} runs; X-59 photos: {len(by_split['train_pool'])} train pool, "
             f"{len(by_split['val'])} validation, {len(by_split['test'])} test")

print("\n".join(notes + problems))
print("\nALL CHECKS PASSED" if not problems else f"\n{len(problems)} CHECK(S) FAILED: send the FAIL lines to get help")
