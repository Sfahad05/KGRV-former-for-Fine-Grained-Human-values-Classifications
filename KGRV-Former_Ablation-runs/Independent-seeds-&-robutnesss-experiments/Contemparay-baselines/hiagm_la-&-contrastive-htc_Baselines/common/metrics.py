from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, f1_score,
    classification_report, confusion_matrix
)
from .data_utils import CLASS_NAMES

def leaf_probabilities(logits14: np.ndarray) -> np.ndarray:
    leaf_logits = np.asarray(logits14)[:, 4:14]
    z = leaf_logits - leaf_logits.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)

def evaluate_leaf_logits(logits14: np.ndarray, y_true: np.ndarray):
    probs = leaf_probabilities(logits14)
    y_pred = probs.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(len(CLASS_NAMES)), zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", labels=np.arange(10), zero_division=0)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=np.arange(10), zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=np.arange(10), zero_division=0)),
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            } for i in range(len(CLASS_NAMES))
        },
    }
    return metrics, probs, y_pred

def save_evaluation(output_dir, prefix, row_ids, y_true, logits14):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics, probs, y_pred = evaluate_leaf_logits(logits14, y_true)
    metrics["rows"] = int(len(y_true))
    (output_dir / f"{prefix}_metrics.json").write_text(json.dumps(metrics, indent=2))

    pred = pd.DataFrame({
        "row_index": np.asarray(row_ids, dtype=int),
        "y_true": np.asarray(y_true, dtype=int),
        "y_pred": np.asarray(y_pred, dtype=int),
        "true_label": [CLASS_NAMES[int(i)] for i in y_true],
        "pred_label": [CLASS_NAMES[int(i)] for i in y_pred],
    })
    for i, name in enumerate(CLASS_NAMES):
        pred[f"prob_{name.replace('-', '_').replace(' ', '_')}"] = probs[:, i]
    pred.to_csv(output_dir / f"{prefix}_predictions.csv", index=False)

    report = classification_report(
        y_true, y_pred, labels=np.arange(10), target_names=CLASS_NAMES,
        digits=6, zero_division=0, output_dict=True
    )
    pd.DataFrame(report).T.to_csv(output_dir / f"{prefix}_classification_report.csv")

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(10))
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        output_dir / f"{prefix}_confusion_matrix.csv"
    )
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title(f"{prefix}: test confusion matrix")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(np.arange(10)); ax.set_yticks(np.arange(10))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}_confusion_matrix.png", dpi=180)
    plt.close(fig)
    return metrics
