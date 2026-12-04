"""Getting predictions and computing metrics.

[Provided scaffolding: generated with Claude (Anthropic); see ATTRIBUTION.md]
[TODO 4 and TODO 5 written by: Caleb Pucylowski]
"""
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def predict(model, loader, device):
    """Run the model over a whole DataLoader.

    Returns:
        (y_true, y_pred): two 1-D numpy integer arrays of the same length.
    """
    # ---------------------------------------------------------------- TODO 4
    # Like the evaluation loop you wrote in HW4:
    #   - put the model in evaluation mode (why does this matter with dropout?)
    #   - turn off gradient tracking (torch.no_grad())
    #   - for each (x, y) batch: move x to `device`, get logits, take argmax over classes
    #   - collect true labels and predictions; return them as numpy arrays
    #     (e.g. torch.cat(list_of_tensors).cpu().numpy())
    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            preds = logits.argmax(1)
            y_true.append(y)
            y_pred.append(preds.cpu())
    y_true = torch.cat(y_true).cpu().numpy()
    y_pred = torch.cat(y_pred).cpu().numpy()
    return y_true, y_pred


def compute_metrics(y_true, y_pred, num_classes):
    """Three metrics for the evaluation section.

    Returns a dict with keys:
        "accuracy"            fraction of correct predictions
        "macro_f1"            F1 averaged equally over classes
        "per_class_recall"    list of num_classes floats (accuracy within each true class)
        "worst_class_recall"  the smallest value in per_class_recall
    """
    # ---------------------------------------------------------------- TODO 5
    # Use scikit-learn (already imported): accuracy_score, f1_score(average="macro"),
    # recall_score(..., labels=list(range(num_classes)), average=None, zero_division=0).
    # Convert numpy values to plain Python floats with float(...) so they save to JSON.
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    per_class_recall = recall_score(y_true, y_pred, labels=list(range(num_classes)), average=None, zero_division=0)
    worst_class_recall = per_class_recall.min()
    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "per_class_recall": per_class_recall.tolist(),
        "worst_class_recall": float(worst_class_recall)
    }


# ======================================================================
# Provided below: metrics for the rare class (the X-59), the project's headline numbers.
# ======================================================================
def rare_class_metrics(y_true, y_pred, rare_label=0):
    """Precision, recall and F1 of the rare class alone (one-vs-rest)."""
    kw = dict(labels=[rare_label], average=None, zero_division=0)
    return {"rare_precision": float(precision_score(y_true, y_pred, **kw)[0]),
            "rare_recall": float(recall_score(y_true, y_pred, **kw)[0]),
            "rare_f1": float(f1_score(y_true, y_pred, **kw)[0])}


def all_metrics(y_true, y_pred, num_classes, rare_label=0):
    return {**compute_metrics(y_true, y_pred, num_classes), **rare_class_metrics(y_true, y_pred, rare_label)}
