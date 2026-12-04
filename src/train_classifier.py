"""Train and test one classifier for one experimental condition.

A condition = (k real X-59 photos, method for extra X-59 images, ratio, seed, architecture).
Results are appended to results/runs.jsonl.

Training length is counted in optimizer STEPS, not epochs: adding generated
images makes an epoch longer, so epochs would give those runs more updates
and make the comparison unfair.

Usage:
    python -m src.train_classifier --shots 5 --method lora_clip --ratio 5 --seed 0

[Provided scaffolding: generated with Claude (Anthropic); see ATTRIBUTION.md]
[TODO 6 and TODO 7 written by: Caleb Pucylowski]
"""
import argparse
import copy
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from . import config
from .data import build_loaders
from .evaluate import all_metrics, predict
from .models import build_classifier


def train_step(model, batch, optimizer, loss_fn, device):
    """One optimizer update on one batch. Returns the loss as a Python float."""
    # ---------------------------------------------------------------- TODO 6
    # The same 5 steps as every PyTorch training loop you wrote in HW3/HW4:
    #   1. unpack the batch into images x and labels y; move both to `device`
    #   2. forward pass: logits = model(x)
    #   3. loss = loss_fn(logits, y)
    #   4. zero the old gradients, backpropagate, take an optimizer step
    #   5. return loss.item()
    # (model.train() is already called by the loop below.)
    x, y = batch
    x = x.to(device)
    y = y.to(device)
    logits = model(x)
    loss = loss_fn(logits, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


class EarlyStopper:
    """Remembers the best model so far and says when to stop training.

    Usage (already done in the loop below):
        stopper = EarlyStopper(patience=6)
        should_stop = stopper.update(val_acc, model)   # after each validation check
        ...
        model.load_state_dict(stopper.best_state)      # at the end
    """

    def __init__(self, patience):
        self.patience = patience
        self.best_acc = -1.0
        self.best_state = None
        self.bad_checks = 0

    def update(self, val_acc, model):
        # ------------------------------------------------------------ TODO 7
        # If val_acc is better than self.best_acc:
        #     save it as best_acc, save a COPY of the weights in self.best_state
        #     (copy.deepcopy(model.state_dict()); why is a plain reference not enough?),
        #     and reset self.bad_checks to 0
        # Otherwise: add 1 to self.bad_checks
        # Return True if self.bad_checks has reached self.patience (time to stop),
        # else False.
        if val_acc > self.best_acc:
            self.best_acc = val_acc
            self.best_state = copy.deepcopy(model.state_dict())
            self.bad_checks = 0
        else:
            self.bad_checks = self.bad_checks + 1
        return self.bad_checks >= self.patience


# ======================================================================
# Provided below: the experiment loop, logging and plotting.
# ======================================================================
def make_run_id(shots, method, ratio, seed, arch="resnet18", tag=""):
    rid = f"k{shots}_{method}_r{ratio}_s{seed}"
    if arch != "resnet18":
        rid += f"_{arch}"
    return rid + (f"_{tag}" if tag else "")


def save_curves(history, run_id):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5))
    a1.plot(history["step"], history["train_loss"]); a1.set_title("Training loss")
    a2.plot(history["step"], history["val_score"]); a2.set_title("Validation macro-F1")
    for a in (a1, a2):
        a.set_xlabel("step"); a.grid(alpha=0.3)
    fig.suptitle(run_id); fig.tight_layout()
    out = config.RESULTS_DIR / "curves" / f"{run_id}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110); plt.close(fig)


def run_experiment(shots, method="none", ratio=0, seed=0, arch="resnet18", max_steps=600, eval_every=50,
                   patience=6, lr=3e-4, weight_decay=0.05, num_workers=8, tag="", runs_file=None,
                   pretrained=True):
    if method == "none":
        ratio = 0
    run_id = make_run_id(shots, method, ratio, seed, arch, tag)
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_cls = config.NUM_CLASSES

    loaders, counts = build_loaders(shots, method, ratio, seed, num_workers=num_workers)
    print(f"[{run_id}] {counts} on {device}")
    model = build_classifier(arch, n_cls, pretrained=pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps)
    loss_fn = nn.CrossEntropyLoss()
    stopper = EarlyStopper(patience)   # tracks validation macro-F1 (TODO 7 works for any "higher is better" score)

    history = {"step": [], "train_loss": [], "val_score": []}
    recent_losses, step, start = [], 0, time.time()
    while step < max_steps:
        for batch in loaders["train"]:          # loop over the data as many times as needed
            model.train()
            recent_losses.append(train_step(model, batch, optimizer, loss_fn, device))
            scheduler.step()
            step += 1
            if step % eval_every == 0 or step == max_steps:
                y_true, y_pred = predict(model, loaders["val"], device)
                val_score = all_metrics(y_true, y_pred, n_cls)["macro_f1"]
                history["step"].append(step)
                history["train_loss"].append(float(np.mean(recent_losses)))
                history["val_score"].append(val_score)
                recent_losses = []
                if stopper.update(val_score, model):
                    print(f"[{run_id}] early stop at step {step}")
                    step = max_steps
            if step >= max_steps:
                break
    train_seconds = time.time() - start

    model.load_state_dict(stopper.best_state)
    t0 = time.time()
    y_true, y_pred = predict(model, loaders["test"], device)
    infer_ms = 1000 * (time.time() - t0) / max(len(y_true), 1)
    test = all_metrics(y_true, y_pred, n_cls)
    if "ood" in loaders:      # NASA artist renders: how often are they still recognized as the X-59?
        _, ood_pred = predict(model, loaders["ood"], device)
        test["ood_render_recall"] = float(np.mean(ood_pred == config.RARE_LABEL))

    (config.RESULTS_DIR / "preds").mkdir(parents=True, exist_ok=True)
    np.savez(config.RESULTS_DIR / "preds" / f"{run_id}.npz", y_true=y_true, y_pred=y_pred)
    save_curves(history, run_id)
    record = {"run_id": run_id, "shots": shots, "method": method, "ratio": ratio, "seed": seed, "arch": arch,
              "tag": tag, "lr": lr, "weight_decay": weight_decay, **counts, "best_val_macro_f1": stopper.best_acc,
              "steps": history["step"][-1] if history["step"] else 0, "train_seconds": round(train_seconds, 1),
              "test_ms_per_image": round(infer_ms, 2), "test": test}
    with open(runs_file or config.RUNS_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(f"[{run_id}] TEST X-59 F1={test['rare_f1']:.3f} (P={test['rare_precision']:.3f} "
          f"R={test['rare_recall']:.3f})  accuracy={test['accuracy']:.3f}  macro-F1={test['macro_f1']:.3f}")
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shots", type=int, default=10)
    p.add_argument("--method", default="none", choices=["none"] + config.METHODS)
    p.add_argument("--ratio", type=int, default=0, help="extra X-59 images per real X-59 photo")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arch", default="resnet18", choices=["resnet18", "vit_b_16"])
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=3e-4)
    a = p.parse_args()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_experiment(a.shots, a.method, a.ratio, a.seed, a.arch, max_steps=a.max_steps, lr=a.lr)


if __name__ == "__main__":
    main()
