
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


KGRV_ARCHIVE_MEMBERS = {
    "script": "Model-KGRV-former_WITH_COMPUTE_METRICS.py",
    "checkpoint": "kgrv_former_final_state_dict.pt",
    "summary": "summary.json",
}
CONTROLLED_ARCHIVE_MEMBERS = {
    "script": "controlled_bert_matched_training_WITH_COMPUTE_METRICS.py",
    "checkpoint": "controlled_bert_final_state_dict.pt",
    "summary": "summary.json",
}

CHANNELS = [
    "base_review",
    "relational_graph",
    "semantic_prototype",
    "label_conditioned",
    "higher_order",
]


def log(message: str) -> None:
    print(f"[R2-07/R2-10] {message}", flush=True)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_int_array(values: np.ndarray) -> str:
    arr = np.asarray(values, dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def locate_in_directory(root: Path, filename: str) -> Path:
    direct = root / filename
    if direct.is_file():
        return direct
    matches = list(root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one '{filename}' under {root}; found {len(matches)}."
        )
    return matches[0]


def extract_archive_assets(source: Path, members: Dict[str, str], target_dir: Path) -> Dict[str, Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved: Dict[str, Path] = {}
    if source.is_dir():
        for key, filename in members.items():
            resolved[key] = locate_in_directory(source, filename)
        return resolved

    if not source.is_file():
        raise FileNotFoundError(f"Archive/directory not found: {source}")
    if not zipfile.is_zipfile(source):
        raise ValueError(f"Not a ZIP archive or directory: {source}")

    with zipfile.ZipFile(source, "r") as zf:
        names = zf.namelist()
        for key, filename in members.items():
            matches = [name for name in names if Path(name).name == filename]
            if len(matches) != 1:
                raise FileNotFoundError(
                    f"Expected exactly one '{filename}' inside {source}; found {len(matches)}."
                )
            destination = target_dir / filename
            if not destination.exists() or destination.stat().st_size != zf.getinfo(matches[0]).file_size:
                log(f"Extracting {filename} from {source.name} ...")
                with zf.open(matches[0], "r") as src, destination.open("wb") as dst:
                    while True:
                        block = src.read(8 * 1024 * 1024)
                        if not block:
                            break
                        dst.write(block)
            resolved[key] = destination
    return resolved


def import_python_module(module_name: str, script_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(script_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Python module from {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def torch_load_state_dict(path: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    try:
        obj = torch.load(str(path), map_location=device, weights_only=True)
    except TypeError:  # compatibility with older PyTorch versions
        obj = torch.load(str(path), map_location=device)
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        obj = obj["state_dict"]
    if not isinstance(obj, dict):
        raise TypeError(f"Checkpoint is not a state_dict: {path}")
    return obj


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is not available in this environment.")
    return device


def normalize_dataset(
    data_path: Path,
    label_col_arg: str,
    text_col: str,
    title_col: str,
    label_order: Sequence[str],
    normalize_label_name,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, str, Optional[str]]:
    df = pd.read_csv(data_path)
    if label_col_arg == "auto":
        if "category" in df.columns:
            label_col = "category" 
        elif "Value_category" in df.columns:
            label_col = "Value_category" 
        else:
            raise KeyError(
                "Could not find 'category' or 'Value_category'. "
                f"CSV columns are: {list(df.columns)}"
            )
    else:
        label_col = label_col_arg
    if label_col not in df.columns:
        raise KeyError(f"Label column '{label_col}' is missing. CSV columns: {list(df.columns)}")
    if text_col not in df.columns:
        raise KeyError(f"Text column '{text_col}' is missing. CSV columns: {list(df.columns)}")

    
    normalized = df[label_col].astype(str).map(normalize_label_name)
    observed = set(normalized.unique())
    expected = set(label_order)
    if observed != expected:
        raise ValueError(
            "Dataset label set does not match the checkpoint's label order.\n"
            f"Observed: {sorted(observed)}\nExpected: {list(label_order)}\n"
            "Do not remap or silently drop labels; use the exact dataset version used for training."
        )
    label_map = {name: idx for idx, name in enumerate(label_order)}
    y = normalized.map(label_map).to_numpy(dtype=np.int64)

    x = df[text_col].fillna("none").to_numpy()
    actual_title_col = title_col if title_col in df.columns else None
    return df, x, y, label_col, actual_title_col


def make_split(
    df: pd.DataFrame,
    y: np.ndarray,
    test_size: float,
    seed: int,
    expected_rows: int,
    expected_test_rows: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if expected_rows > 0 and len(df) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows:,} rows from the original 11,140-review dataset, "
            f"but found {len(df):,}. This is likely a different dataset version or filtering state."
        )
    row_ids = np.arange(len(df), dtype=np.int64)
    train_idx, test_idx, _, _ = train_test_split(
        row_ids,
        y,
        test_size=test_size,
        stratify=y,
        random_state=seed,
    )
    if expected_test_rows > 0 and len(test_idx) != expected_test_rows:
        raise ValueError(
            f"Expected {expected_test_rows:,} held-out test rows, got {len(test_idx):,}."
        )
    return np.asarray(train_idx, dtype=np.int64), np.asarray(test_idx, dtype=np.int64)


def verify_training_pool_counts(
    train_idx: np.ndarray,
    y: np.ndarray,
    label_order: Sequence[str],
    kgrv_summary: Dict[str, Any],
) -> Dict[str, Any]:
    expected_classes = (
        kgrv_summary.get("resampling", {})
        .get("final_augmentation", {})
        .get("classes", {})
    )
    if not expected_classes:
        raise RuntimeError("KGRV summary lacks final_augmentation.classes; cannot verify split counts.")
    observed_counts = {name: int(np.sum(y[train_idx] == i)) for i, name in enumerate(label_order)}
    expected_counts = {
        name: int(expected_classes[name]["original"])
        for name in label_order
        if name in expected_classes and "original" in expected_classes[name]
    }
    if set(expected_counts) != set(label_order):
        raise RuntimeError("KGRV summary does not contain all ten training-pool class counts.")
    if observed_counts != expected_counts:
        mismatch = {
            name: {"observed": observed_counts[name], "expected": expected_counts[name]}
            for name in label_order
            if observed_counts[name] != expected_counts[name]
        }
        raise ValueError(
            "Reconstructed training-pool class counts do not match the original run summary. "
            "This usually means the CSV version, row order, label column, or split differs.\n"
            + json.dumps(mismatch, indent=2)
        )
    return {"observed_train_counts": observed_counts, "expected_train_counts": expected_counts, "match": True}


def cuda_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def memory_snapshot(device: torch.device, baseline_allocated_mib: Optional[float] = None) -> Dict[str, Optional[float]]:
    if device.type != "cuda":
        return {
            "baseline_allocated_mib": None,
            "peak_allocated_mib": None,
            "incremental_peak_allocated_mib": None,
            "peak_reserved_mib": None,
        }
    mib = 1024.0 ** 2
    current_baseline = torch.cuda.memory_allocated(device) / mib
    baseline = current_baseline if baseline_allocated_mib is None else float(baseline_allocated_mib)
    peak_alloc = torch.cuda.max_memory_allocated(device) / mib
    peak_reserved = torch.cuda.max_memory_reserved(device) / mib
    return {
        "baseline_allocated_mib": float(baseline),
        "peak_allocated_mib": float(peak_alloc),
        "incremental_peak_allocated_mib": float(max(0.0, peak_alloc - baseline)),
        "peak_reserved_mib": float(peak_reserved),
    }


def reset_peak_memory(device: torch.device) -> Optional[float]:
    if device.type == "cuda":
        cuda_sync(device)
        baseline = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
        torch.cuda.reset_peak_memory_stats(device)
        return float(baseline)
    return None


def load_model(
    module,
    model_class_name: str,
    checkpoint_path: Path,
    device: torch.device,
    model_name: Optional[str],
    expected_params: int,
):
    module.Config.DEVICE = device
    if model_name:
        module.Config.MODEL_NAME = model_name
    module.Config.BATCH_SIZE = 8
    module.Config.MAX_LEN = 128
    model_class = getattr(module, model_class_name)
    log(f"Constructing {model_class_name} on {device} ...")
    try:
        model = model_class().to(device)
    except Exception as exc:
        raise RuntimeError(
            "Could not initialize the BERT backbone/tokenizer. Run this script in the original "
            "experiment environment, or pass --model-name with the same local bert-base-uncased "
            "Hugging Face directory used during training. Original error: " + repr(exc)
        ) from exc
    state = torch_load_state_dict(checkpoint_path, device)
    model.load_state_dict(state, strict=True)
    model.eval()
    total_params = sum(int(p.numel()) for p in model.parameters())
    if total_params != expected_params:
        raise ValueError(
            f"Parameter count mismatch for {model_class_name}: {total_params:,} != {expected_params:,}. "
            "Check that the matching model script and checkpoint are paired."
        )
    log(f"Loaded {model_class_name}: {total_params:,} parameters; checkpoint={checkpoint_path.name}")
    return model


def get_tokenizer(module, model_name: Optional[str]):
    name = model_name or module.Config.MODEL_NAME
    return module.BertTokenizerFast.from_pretrained(name)


def make_test_loader(module, texts: np.ndarray, labels: np.ndarray, tokenizer, batch_size: int):
    module.Config.BATCH_SIZE = int(batch_size)
    dataset = module.TextDataset(texts, labels, tokenizer)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)


def expected_metric_check(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    summary: Dict[str, Any],
    model_name: str,
) -> Dict[str, Any]:
    observed = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    expected = summary.get("test_metrics_final", summary.get("test_metrics", {}))
    comparison = {"model": model_name, "observed": observed, "expected_from_original_run": expected, "absolute_differences": {}}
    for metric in ("accuracy", "macro_f1", "weighted_f1"):
        if metric in expected:
            comparison["absolute_differences"][metric] = abs(observed[metric] - float(expected[metric]))
    max_diff = max(comparison["absolute_differences"].values(), default=0.0)
    comparison["within_1e-4"] = bool(max_diff <= 1e-4)
    comparison["warning"] = None if comparison["within_1e-4"] else (
        "Observed test metrics do not reproduce the original run summary within 1e-4. "
        "Check the exact CSV version/row order, tokenizer cache, source script, and checkpoint."
    )
    return comparison


def predict_labels(module, model, tokenizer, texts: np.ndarray, labels: np.ndarray, device: torch.device) -> np.ndarray:
    loader = make_test_loader(module, texts, labels, tokenizer, batch_size=8)
    preds: List[int] = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            ids = batch["input_ids"].to(device, non_blocking=False)
            mask = batch["attention_mask"].to(device, non_blocking=False)
            out = model(ids, mask, labels=None, epoch_idx=10**6)
            preds.extend(out["logits"].argmax(dim=1).detach().cpu().numpy().astype(np.int64).tolist())
    return np.asarray(preds, dtype=np.int64)


def run_fusion_analysis(
    module,
    model,
    tokenizer,
    df: pd.DataFrame,
    texts: np.ndarray,
    labels: np.ndarray,
    test_idx: np.ndarray,
    label_order: Sequence[str],
    title_col: Optional[str],
    output_dir: Path,
    device: torch.device,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    test_texts = texts[test_idx]
    test_labels = labels[test_idx]
    loader = make_test_loader(module, test_texts, test_labels, tokenizer, batch_size=8)

    all_logits: List[np.ndarray] = []
    all_weights: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []
    all_prob: List[np.ndarray] = []
    all_true: List[np.ndarray] = []
    cursor = 0
    model.eval()
    log("Running KGRV-Former test inference and collecting five-channel fusion weights ...")
    with torch.inference_mode():
        for batch in loader:
            ids = batch["input_ids"].to(device, non_blocking=False)
            mask = batch["attention_mask"].to(device, non_blocking=False)
            yb = batch["labels"].cpu().numpy().astype(np.int64)
            out = model(ids, mask, labels=None, epoch_idx=10**6)
            weights = out.get("dynamic_fusion_weights")
            if weights is None:
                raise RuntimeError(
                    "The loaded KGRV-Former returned no dynamic_fusion_weights. "
                    "Confirm that USE_SAMPLE_DYNAMIC_FUSION=True in the matching source script."
                )
            w = weights.detach().float().cpu().numpy()
            logits = out["logits"].detach().float().cpu().numpy()
            probs = torch.softmax(out["logits"].float(), dim=1).detach().cpu().numpy()
            if w.ndim != 2 or w.shape[1] != 5:
                raise RuntimeError(f"Expected five fusion weights per review; got shape {w.shape}.")
            if not np.all(np.isfinite(w)) or not np.allclose(w.sum(axis=1), 1.0, atol=1e-5):
                raise RuntimeError("Fusion weights are non-finite or do not sum to one.")
            all_weights.append(w)
            all_logits.append(logits)
            all_prob.append(probs)
            all_pred.append(probs.argmax(axis=1).astype(np.int64))
            all_true.append(yb)
            cursor += len(yb)

    weights = np.concatenate(all_weights, axis=0)
    logits = np.concatenate(all_logits, axis=0)
    probs = np.concatenate(all_prob, axis=0)
    y_pred = np.concatenate(all_pred, axis=0)
    y_true = np.concatenate(all_true, axis=0)
    if len(y_true) != len(test_idx):
        raise RuntimeError(f"Inference returned {len(y_true)} rows; expected {len(test_idx)}.")

    top2 = np.sort(probs, axis=1)[:, -2:]
    confidence = probs.max(axis=1)
    margin = top2[:, 1] - top2[:, 0]
    entropy = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)
    correct = y_pred == y_true

    records: Dict[str, Any] = {
        "source_row_index": test_idx,
        "true_label_id": y_true,
        "true_label": [label_order[i] for i in y_true],
        "predicted_label_id": y_pred,
        "predicted_label": [label_order[i] for i in y_pred],
        "correct": correct,
        "prediction_confidence": confidence,
        "top2_probability_margin": margin,
        "prediction_entropy": entropy,
    }
    for j, channel in enumerate(CHANNELS):
        records[f"weight_{channel}"] = weights[:, j]
    for j, label in enumerate(label_order):
        records[f"prob_{label}"] = probs[:, j]
    if title_col:
        records["Title"] = df.iloc[test_idx][title_col].fillna("").astype(str).to_numpy()
    records["Base_Reviews"] = df.iloc[test_idx]["Base_Reviews"].fillna("none").astype(str).to_numpy()
    per_review = pd.DataFrame(records)
    per_review.to_csv(output_dir / "fusion_weights_per_review.csv", index=False, encoding="utf-8-sig")

    weight_cols = [f"weight_{c}" for c in CHANNELS]
    overall_rows = []
    for channel, col in zip(CHANNELS, weight_cols):
        s = per_review[col]
        overall_rows.append({
            "channel": channel,
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)),
            "median": float(s.median()),
            "q25": float(s.quantile(0.25)),
            "q75": float(s.quantile(0.75)),
            "min": float(s.min()),
            "max": float(s.max()),
        })
    overall = pd.DataFrame(overall_rows)
    overall.to_csv(output_dir / "fusion_weights_summary_overall.csv", index=False)

    true_class_rows = []
    for label in label_order:
        sub = per_review[per_review["true_label"] == label]
        row: Dict[str, Any] = {"true_label": label, "n": int(len(sub)), "accuracy": float(sub["correct"].mean()) if len(sub) else None,
                               "mean_confidence": float(sub["prediction_confidence"].mean()) if len(sub) else None}
        for col in weight_cols:
            row[f"{col}_mean"] = float(sub[col].mean()) if len(sub) else None
            row[f"{col}_std"] = float(sub[col].std(ddof=1)) if len(sub) > 1 else None
        true_class_rows.append(row)
    by_true = pd.DataFrame(true_class_rows)
    by_true.to_csv(output_dir / "fusion_weights_by_true_class.csv", index=False)

    pred_class_rows = []
    for label in label_order:
        sub = per_review[per_review["predicted_label"] == label]
        row = {"predicted_label": label, "n": int(len(sub)), "mean_confidence": float(sub["prediction_confidence"].mean()) if len(sub) else None}
        for col in weight_cols:
            row[f"{col}_mean"] = float(sub[col].mean()) if len(sub) else None
        pred_class_rows.append(row)
    pd.DataFrame(pred_class_rows).to_csv(output_dir / "fusion_weights_by_predicted_class.csv", index=False)

    correctness_rows = []
    for status, sub in [("correct", per_review[per_review["correct"]]), ("incorrect", per_review[~per_review["correct"]])]:
        row = {"prediction_group": status, "n": int(len(sub)), "mean_confidence": float(sub["prediction_confidence"].mean()) if len(sub) else None}
        for col in weight_cols:
            row[f"{col}_mean"] = float(sub[col].mean()) if len(sub) else None
            row[f"{col}_std"] = float(sub[col].std(ddof=1)) if len(sub) > 1 else None
        correctness_rows.append(row)
    pd.DataFrame(correctness_rows).to_csv(output_dir / "fusion_weights_correct_vs_incorrect.csv", index=False)

    corr_rows = []
    for channel, col in zip(CHANNELS, weight_cols):
        corr_rows.append({
            "channel": channel,
            "pearson_r_with_confidence": float(per_review[col].corr(per_review["prediction_confidence"], method="pearson")),
            "spearman_rho_with_confidence": float(per_review[col].corr(per_review["prediction_confidence"], method="spearman")),
            "pearson_r_with_correctness": float(per_review[col].corr(per_review["correct"].astype(int), method="pearson")),
            "spearman_rho_with_correctness": float(per_review[col].corr(per_review["correct"].astype(int), method="spearman")),
        })
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(output_dir / "fusion_confidence_correlations.csv", index=False)

    correct_cases = per_review[per_review["correct"]].sort_values("prediction_confidence", ascending=True).head(20)
    error_cases = per_review[~per_review["correct"]].sort_values("prediction_confidence", ascending=False).head(20)
    correct_cases.to_csv(output_dir / "fusion_case_studies_correct_low_confidence.csv", index=False, encoding="utf-8-sig")
    error_cases.to_csv(output_dir / "fusion_case_studies_incorrect_high_confidence.csv", index=False, encoding="utf-8-sig")

    report = classification_report(y_true, y_pred, labels=list(range(len(label_order))), target_names=list(label_order),
                                   output_dict=True, zero_division=0)
    with (output_dir / "classification_report_reproduced.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(label_order))))
    pd.DataFrame(cm, index=label_order, columns=label_order).to_csv(output_dir / "confusion_matrix_reproduced.csv")

    # Figure 1: distribution of five sample-adaptive weights.
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.boxplot([per_review[c].to_numpy() for c in weight_cols], labels=CHANNELS, showfliers=False)
    ax.set_ylabel("Fusion weight")
    ax.set_title("KGRV-Former: test-set distribution of sample-adaptive fusion weights")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "fusion_weight_distribution.png", dpi=220)
    plt.close(fig)

    heat = np.asarray([[per_review.loc[per_review["true_label"] == lab, col].mean() for col in weight_cols]
                       for lab in label_order], dtype=float)
    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(heat, aspect="auto")
    ax.set_xticks(range(len(CHANNELS)), CHANNELS, rotation=20, ha="right")
    ax.set_yticks(range(len(label_order)), label_order)
    ax.set_title("Mean fusion weights by true value category")
    fig.colorbar(im, ax=ax, label="Mean weight")
    fig.tight_layout()
    fig.savefig(output_dir / "fusion_weights_by_true_class_heatmap.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for j, (channel, col) in enumerate(zip(CHANNELS, weight_cols)):
        ax = axes.flat[j]
        ax.scatter(per_review[col], per_review["prediction_confidence"], s=12, alpha=0.35)
        rho = per_review[col].corr(per_review["prediction_confidence"], method="spearman")
        ax.set_title(f"{channel}\nSpearman ρ={rho:.3f}")
        ax.set_xlabel("Channel weight")
        ax.set_ylabel("Top-1 confidence")
        ax.grid(alpha=0.2)
    axes.flat[-1].axis("off")
    fig.suptitle("Fusion-channel weights and prediction confidence")
    fig.tight_layout()
    fig.savefig(output_dir / "fusion_weights_vs_confidence.png", dpi=220)
    plt.close(fig)

    grouped = per_review.groupby("correct")[weight_cols].mean().reindex([True, False])
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x_pos = np.arange(len(CHANNELS))
    width = 0.36
    ax.bar(x_pos - width / 2, grouped.loc[True].to_numpy(), width, label="Correct")
    ax.bar(x_pos + width / 2, grouped.loc[False].to_numpy(), width, label="Incorrect")
    ax.set_xticks(x_pos, CHANNELS, rotation=20, ha="right")
    ax.set_ylabel("Mean fusion weight")
    ax.set_title("Fusion weights by prediction correctness")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "fusion_weights_correct_vs_incorrect.png", dpi=220)
    plt.close(fig)

    metrics = {
        "n_test": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "correct": int(correct.sum()),
        "incorrect": int((~correct).sum()),
        "mean_top1_confidence": float(confidence.mean()),
        "mean_entropy": float(entropy.mean()),
        "mean_fusion_weights": {channel: float(weights[:, i].mean()) for i, channel in enumerate(CHANNELS)},
    }
    with (output_dir / "fusion_analysis_summary.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    log(f"Fusion analysis saved. Test accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['macro_f1']:.4f}.")
    return per_review, metrics


def cache_tokenized_batches(module, texts: np.ndarray, labels: np.ndarray, tokenizer, batch_size: int):
    loader = make_test_loader(module, texts, labels, tokenizer, batch_size=batch_size)
    cached = []
    for batch in loader:
        cached.append((batch["input_ids"].cpu(), batch["attention_mask"].cpu()))
    return cached


@torch.inference_mode()
def benchmark_model_only(
    model,
    cached_batches: List[Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    repeats: int,
    warmup_batches: int,
    model_label: str,
    batch_size: int = 8,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    model.eval()
    baseline_memory = reset_peak_memory(device)
    n_samples = int(sum(ids.shape[0] for ids, _ in cached_batches))
    warm_count = min(max(0, warmup_batches), len(cached_batches))
    for ids_cpu, mask_cpu in cached_batches[:warm_count]:
        ids = ids_cpu.to(device, non_blocking=True)
        mask = mask_cpu.to(device, non_blocking=True)
        model(ids, mask, labels=None, epoch_idx=10**6)
    cuda_sync(device)

    run_rows = []
    for repeat in range(repeats):
        cuda_sync(device)
        start = time.perf_counter()
        for ids_cpu, mask_cpu in cached_batches:
            ids = ids_cpu.to(device, non_blocking=True)
            mask = mask_cpu.to(device, non_blocking=True)
            model(ids, mask, labels=None, epoch_idx=10**6)
        cuda_sync(device)
        elapsed = float(time.perf_counter() - start)
        run_rows.append({
            "model": model_label,
            "mode": "model_only_tokenization_excluded",
            "batch_size": int(batch_size),
            "repeat": repeat + 1,
            "elapsed_seconds": elapsed,
            "latency_ms_per_sample": elapsed * 1000.0 / max(1, n_samples),
            "throughput_samples_per_second": n_samples / max(elapsed, 1e-12),
        })
    elapsed_values = np.asarray([r["elapsed_seconds"] for r in run_rows], dtype=float)
    mean_elapsed = float(elapsed_values.mean())
    mem = memory_snapshot(device, baseline_memory)
    summary = {
        "model": model_label,
        "mode": "model_only_tokenization_excluded",
        "device": str(device),
        "batch_size": int(batch_size),
        "n_test_samples": n_samples,
        "n_batches_per_pass": len(cached_batches),
        "warmup_batches": warm_count,
        "timed_repeats": int(repeats),
        "elapsed_seconds_mean": mean_elapsed,
        "elapsed_seconds_sd": float(elapsed_values.std(ddof=1)) if len(elapsed_values) > 1 else 0.0,
        "elapsed_seconds_median": float(np.median(elapsed_values)),
        "elapsed_seconds_p95": float(np.quantile(elapsed_values, 0.95)),
        "latency_ms_per_sample_mean": mean_elapsed * 1000.0 / max(1, n_samples),
        "latency_ms_per_batch_mean": mean_elapsed * 1000.0 / max(1, len(cached_batches)),
        "throughput_samples_per_second_mean": n_samples / max(mean_elapsed, 1e-12),
        "tokenization_included": False,
        "host_to_device_transfer_included": True,
        **mem,
    }
    return summary, run_rows


@torch.inference_mode()
def benchmark_end_to_end(
    module,
    model,
    tokenizer,
    texts: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
    batch_size: int,
    repeats: int,
    warmup_batches: int,
    model_label: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    model.eval()
    n = len(texts)
    index_batches = [np.arange(i, min(i + batch_size, n)) for i in range(0, n, batch_size)]
    baseline_memory = reset_peak_memory(device)

    def infer_batch(indices: np.ndarray, timed: bool, repeat_id: int = 0, batch_id: int = 0):
        t0 = time.perf_counter()
        raw = [module.clean_text(texts[int(i)]) for i in indices]
        enc = tokenizer(
            raw,
            truncation=True,
            padding="max_length",
            max_length=module.Config.MAX_LEN,
            return_tensors="pt",
        )
        t_after_tokenizer = time.perf_counter()
        ids = enc["input_ids"].to(device, non_blocking=False)
        mask = enc["attention_mask"].to(device, non_blocking=False)
        model(ids, mask, labels=None, epoch_idx=10**6)
        cuda_sync(device)
        t1 = time.perf_counter()
        if not timed:
            return None
        total_ms = (t1 - t0) * 1000.0
        token_ms = (t_after_tokenizer - t0) * 1000.0
        model_stage_ms = (t1 - t_after_tokenizer) * 1000.0
        return {
            "model": model_label,
            "batch_size": int(batch_size),
            "repeat": int(repeat_id),
            "batch_index": int(batch_id),
            "n_samples": int(len(indices)),
            "tokenization_ms": float(token_ms),
            "transfer_forward_sync_ms": float(model_stage_ms),
            "end_to_end_batch_ms": float(total_ms),
            "end_to_end_ms_per_sample": float(total_ms / max(1, len(indices))),
        }

    warm_count = min(max(0, warmup_batches), len(index_batches))
    for i in range(warm_count):
        infer_batch(index_batches[i], timed=False)
    cuda_sync(device)

    run_rows: List[Dict[str, Any]] = []
    batch_rows: List[Dict[str, Any]] = []
    for repeat in range(1, repeats + 1):
        cuda_sync(device)
        pass_start = time.perf_counter()
        this_repeat_batches = []
        for batch_id, indices in enumerate(index_batches, start=1):
            row = infer_batch(indices, timed=True, repeat_id=repeat, batch_id=batch_id)
            batch_rows.append(row)
            this_repeat_batches.append(row)
        cuda_sync(device)
        pass_elapsed = float(time.perf_counter() - pass_start)
        run_rows.append({
            "model": model_label,
            "mode": "end_to_end_raw_text",
            "batch_size": int(batch_size),
            "repeat": repeat,
            "elapsed_seconds": pass_elapsed,
            "latency_ms_per_sample": pass_elapsed * 1000.0 / max(1, n),
            "throughput_samples_per_second": n / max(pass_elapsed, 1e-12),
        })

    elapsed_values = np.asarray([r["elapsed_seconds"] for r in run_rows], dtype=float)
    batch_latencies = np.asarray([r["end_to_end_batch_ms"] for r in batch_rows], dtype=float)
    token_latencies = np.asarray([r["tokenization_ms"] for r in batch_rows], dtype=float)
    model_stage_latencies = np.asarray([r["transfer_forward_sync_ms"] for r in batch_rows], dtype=float)
    mean_elapsed = float(elapsed_values.mean())
    mem = memory_snapshot(device, baseline_memory)
    summary = {
        "model": model_label,
        "mode": "end_to_end_raw_text",
        "device": str(device),
        "batch_size": int(batch_size),
        "n_test_samples": int(n),
        "n_batches_per_pass": int(len(index_batches)),
        "warmup_batches": int(warm_count),
        "timed_repeats": int(repeats),
        "elapsed_seconds_mean": mean_elapsed,
        "elapsed_seconds_sd": float(elapsed_values.std(ddof=1)) if len(elapsed_values) > 1 else 0.0,
        "elapsed_seconds_median": float(np.median(elapsed_values)),
        "elapsed_seconds_p95": float(np.quantile(elapsed_values, 0.95)),
        "latency_ms_per_sample_mean": mean_elapsed * 1000.0 / max(1, n),
        "throughput_samples_per_second_mean": n / max(mean_elapsed, 1e-12),
        "batch_latency_ms_mean": float(batch_latencies.mean()),
        "batch_latency_ms_sd": float(batch_latencies.std(ddof=1)) if len(batch_latencies) > 1 else 0.0,
        "batch_latency_ms_median": float(np.median(batch_latencies)),
        "batch_latency_ms_p95": float(np.quantile(batch_latencies, 0.95)),
        "tokenization_ms_mean_per_batch": float(token_latencies.mean()),
        "transfer_forward_sync_ms_mean_per_batch": float(model_stage_latencies.mean()),
        "tokenization_included": True,
        "text_cleaning_included": True,
        "host_to_device_transfer_included": True,
        "csv_read_included": False,
        "model_loading_included": False,
        **mem,
    }
    return summary, run_rows, batch_rows


def save_benchmark_outputs(output_dir: Path, summaries: List[Dict[str, Any]], run_rows: List[Dict[str, Any]], batch_rows: List[Dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "deployment_benchmark_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    pd.DataFrame(summaries).to_csv(output_dir / "deployment_benchmark_summary.csv", index=False)
    pd.DataFrame(run_rows).to_csv(output_dir / "deployment_benchmark_runs.csv", index=False)
    if batch_rows:
        pd.DataFrame(batch_rows).to_csv(output_dir / "deployment_batch_latency.csv", index=False)

    # Compare end-to-end throughput and per-review latency for each model/batch size.
    e2e = [x for x in summaries if x.get("mode") == "end_to_end_raw_text"]
    if e2e:
        frame = pd.DataFrame(e2e)
        fig, ax = plt.subplots(figsize=(9, 5.5))
        labels = [f"{r['model']}\nB={r['batch_size']}" for r in e2e]
        ax.bar(np.arange(len(e2e)), [r["latency_ms_per_sample_mean"] for r in e2e])
        ax.set_xticks(np.arange(len(e2e)), labels)
        ax.set_ylabel("End-to-end latency (ms/review)")
        ax.set_title("Raw-text inference latency: cleaning + tokenization + transfer + model")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(output_dir / "end_to_end_latency_comparison.png", dpi=220)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.bar(np.arange(len(e2e)), [r["throughput_samples_per_second_mean"] for r in e2e])
        ax.set_xticks(np.arange(len(e2e)), labels)
        ax.set_ylabel("Throughput (reviews/s)")
        ax.set_title("Raw-text inference throughput")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(output_dir / "end_to_end_throughput_comparison.png", dpi=220)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fusion and deployment analysis from existing checkpoints.")
    parser.add_argument("--data-path", default=None, help="Exact original 11,140-row CSV; defaults to DATA_PATH in the supplied KGRV training script.")
    parser.add_argument("--kgrv-archive", default="./Full_KGRV-former_with_compute_metrics.zip", help="Full_KGRV-former_with_compute_metrics.zip OR extracted directory.")
    parser.add_argument("--controlled-archive", default="./controlled_bert.zip", help="controlled_bert.zip OR extracted directory.")
    parser.add_argument("--output-dir", default="./results")
    parser.add_argument("--work-dir", default="./model_files", help="Directory for the two model scripts/checkpoints extracted from ZIPs.")
    parser.add_argument("--device", default="auto", help="auto, cuda, cpu, or cuda:0")
    parser.add_argument("--model-name", default=None, help="Optional local Hugging Face model directory; default is bert-base-uncased from source scripts.")
    parser.add_argument("--label-col", default="auto", help="Default: category; falls back to Value_category only if category is absent.")
    parser.add_argument("--text-col", default="Base_Reviews")
    parser.add_argument("--title-col", default="Title")
    parser.add_argument("--expected-rows", type=int, default=11140, help="Use 0 to disable row-count assertion; default 11140.")
    parser.add_argument("--expected-test-rows", type=int, default=1671, help="Use 0 to disable test-count assertion; default 1671.")
    parser.add_argument("--repeats", type=int, default=10, help="Timed full-test passes for each benchmark setting.")
    parser.add_argument("--warmup-batches", type=int, default=10)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8], help="End-to-end benchmark batch sizes; default: 1 8.")
    parser.add_argument("--skip-fusion", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()

    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1")
    if any(x < 1 for x in args.batch_sizes):
        raise ValueError("All --batch-sizes values must be >= 1")

    output_dir = Path(args.output_dir).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    log(f"Device: {device}")
    log("Resolving model source files and final checkpoints ...")
    kgrv_assets = extract_archive_assets(Path(args.kgrv_archive).expanduser().resolve(), KGRV_ARCHIVE_MEMBERS, work_dir / "kgrv")
    controlled_assets = extract_archive_assets(Path(args.controlled_archive).expanduser().resolve(), CONTROLLED_ARCHIVE_MEMBERS, work_dir / "controlled")

    log("Importing the exact source modules from the supplied archives ...")
    kgrv_module = import_python_module("r2_kgrv_original_module", kgrv_assets["script"])
    controlled_module = import_python_module("r2_controlled_original_module", controlled_assets["script"])

    for key in ("TEST_SIZE", "SEED", "MAX_LEN", "LABEL_ORDER"):
        a = getattr(kgrv_module.Config, key)
        b = getattr(controlled_module.Config, key)
        if a != b:
            raise ValueError(f"KGRV and Controlled BERT source scripts disagree on Config.{key}: {a!r} vs {b!r}")
    if float(kgrv_module.Config.TEST_SIZE) != 0.15 or int(kgrv_module.Config.SEED) != 42 or int(kgrv_module.Config.MAX_LEN) != 128:
        raise ValueError("The supplied source scripts do not match the expected 85/15, seed-42, max-length-128 protocol.")
    if not bool(getattr(kgrv_module.Config, "USE_SAMPLE_DYNAMIC_FUSION", False)):
        raise ValueError("The KGRV source script does not enable sample-adaptive fusion.")
    if int(getattr(kgrv_module.Config, "DYNAMIC_FUSION_CHANNELS", -1)) != 5:
        raise ValueError("The KGRV source script does not define five dynamic fusion channels.")

    kgrv_summary = json.loads(kgrv_assets["summary"].read_text(encoding="utf-8"))
    controlled_summary = json.loads(controlled_assets["summary"].read_text(encoding="utf-8"))
    label_order = list(kgrv_module.Config.LABEL_ORDER)
    data_path = Path(args.data_path or kgrv_module.Config.DATA_PATH).expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Dataset CSV not found: {data_path}. Pass the original file with --data-path."
        )
    kgrv_module.Config.DATA_PATH = str(data_path)
    controlled_module.Config.DATA_PATH = str(data_path)

    log("Reading the original CSV and reconstructing the exact stratified split ...")
    df, texts, labels, label_col, title_col = normalize_dataset(
        data_path, args.label_col, args.text_col, args.title_col, label_order, kgrv_module.normalize_label_name
    )
    train_idx, test_idx = make_split(
        df, labels, float(kgrv_module.Config.TEST_SIZE), int(kgrv_module.Config.SEED),
        args.expected_rows, args.expected_test_rows
    )
    split_check = verify_training_pool_counts(train_idx, labels, label_order, kgrv_summary)
    manifest = {
        "dataset_file": data_path.name,
        "dataset_sha256": sha256_file(data_path),
        "dataset_rows": int(len(df)),
        "text_column_used_by_model": args.text_col,
        "title_column_metadata_only": title_col,
        "label_column": label_col,
        "model_input_uses_title": False,
        "split": "stratified train_test_split on row indices and labels",
        "test_size": float(kgrv_module.Config.TEST_SIZE),
        "random_state": int(kgrv_module.Config.SEED),
        "n_train_pool": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "train_pool_class_counts_match_original_summary": split_check,
        "train_row_indices_sha256": sha256_int_array(train_idx),
        "test_row_indices_sha256": sha256_int_array(test_idx),
        "test_row_indices_in_original_split_order": test_idx.tolist(),
        "label_order": label_order,
        "max_length": int(kgrv_module.Config.MAX_LEN),
        "padding": "max_length",
        "truncation": True,
        "augmentation_or_weighted_sampling_applied_to_test": False,
    }
    with (output_dir / "test_split_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    log(f"Split verified: train pool={len(train_idx):,}; held-out test={len(test_idx):,}; class counts match original run summary.")

    test_texts = texts[test_idx]
    test_labels = labels[test_idx]
    metric_checks = []
    benchmark_summaries: List[Dict[str, Any]] = []
    benchmark_runs: List[Dict[str, Any]] = []
    benchmark_batches: List[Dict[str, Any]] = []

    try:
        import transformers
        transformers_version = transformers.__version__
    except Exception:
        transformers_version = "unavailable"
    env_report = {
        "python": sys.version,
        "torch": torch.__version__,
        "transformers": transformers_version,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "repeats": int(args.repeats),
        "warmup_batches": int(args.warmup_batches),
        "end_to_end_batch_sizes": [int(x) for x in args.batch_sizes],
    }
    with (output_dir / "run_environment.json").open("w", encoding="utf-8") as f:
        json.dump(env_report, f, indent=2)

    kgrv_model = load_model(
        kgrv_module, "ValueAwareGATBERT", kgrv_assets["checkpoint"], device,
        args.model_name, expected_params=112250743
    )
    kgrv_tokenizer = get_tokenizer(kgrv_module, args.model_name)

    if not args.skip_fusion:
        per_review, fusion_metrics = run_fusion_analysis(
            kgrv_module, kgrv_model, kgrv_tokenizer, df, texts, labels, test_idx,
            label_order, title_col, output_dir / "fusion", device
        )
        metric_checks.append(expected_metric_check(
            test_labels, per_review["predicted_label_id"].to_numpy(dtype=np.int64),
            kgrv_summary, "KGRV-Former"
        ))
    elif not args.skip_benchmark:
        kgrv_preds = predict_labels(kgrv_module, kgrv_model, kgrv_tokenizer, test_texts, test_labels, device)
        metric_checks.append(expected_metric_check(test_labels, kgrv_preds, kgrv_summary, "KGRV-Former"))

    if not args.skip_benchmark:
        log("Benchmarking KGRV-Former with the original model-only timing protocol (batch 8) ...")
        kgrv_cached = cache_tokenized_batches(kgrv_module, test_texts, test_labels, kgrv_tokenizer, batch_size=8)
        s, rows = benchmark_model_only(kgrv_model, kgrv_cached, device, args.repeats, args.warmup_batches, "KGRV-Former", batch_size=8)
        benchmark_summaries.append(s)
        benchmark_runs.extend(rows)
        del kgrv_cached

        log("Benchmarking KGRV-Former end-to-end from raw review text ...")
        for bs in args.batch_sizes:
            s, runs, batches = benchmark_end_to_end(
                kgrv_module, kgrv_model, kgrv_tokenizer, test_texts, test_labels,
                device, bs, args.repeats, args.warmup_batches, "KGRV-Former"
            )
            benchmark_summaries.append(s)
            benchmark_runs.extend(runs)
            benchmark_batches.extend(batches)

    del kgrv_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if not args.skip_benchmark:
        controlled_model = load_model(
            controlled_module, "ControlledBERT", controlled_assets["checkpoint"], device,
            args.model_name, expected_params=109598478
        )
        controlled_tokenizer = get_tokenizer(controlled_module, args.model_name)
        log("Checking Controlled BERT predictions against its original test metrics ...")
        controlled_preds = predict_labels(controlled_module, controlled_model, controlled_tokenizer, test_texts, test_labels, device)
        metric_checks.append(expected_metric_check(test_labels, controlled_preds, controlled_summary, "Controlled BERT"))
        pd.DataFrame({
            "source_row_index": test_idx,
            "true_label_id": test_labels,
            "true_label": [label_order[i] for i in test_labels],
            "predicted_label_id": controlled_preds,
            "predicted_label": [label_order[i] for i in controlled_preds],
            "correct": controlled_preds == test_labels,
            "Base_Reviews": df.iloc[test_idx][args.text_col].fillna("none").astype(str).to_numpy(),
        }).to_csv(output_dir / "controlled_bert_test_predictions.csv", index=False, encoding="utf-8-sig")

        log("Benchmarking Controlled BERT with the original model-only timing protocol (batch 8) ...")
        controlled_cached = cache_tokenized_batches(controlled_module, test_texts, test_labels, controlled_tokenizer, batch_size=8)
        s, rows = benchmark_model_only(controlled_model, controlled_cached, device, args.repeats, args.warmup_batches, "Controlled BERT", batch_size=8)
        benchmark_summaries.append(s)
        benchmark_runs.extend(rows)
        del controlled_cached

        log("Benchmarking Controlled BERT end-to-end from raw review text ...")
        for bs in args.batch_sizes:
            s, runs, batches = benchmark_end_to_end(
                controlled_module, controlled_model, controlled_tokenizer, test_texts, test_labels,
                device, bs, args.repeats, args.warmup_batches, "Controlled BERT"
            )
            benchmark_summaries.append(s)
            benchmark_runs.extend(runs)
            benchmark_batches.extend(batches)
        del controlled_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        save_benchmark_outputs(output_dir / "deployment", benchmark_summaries, benchmark_runs, benchmark_batches)

    with (output_dir / "checkpoint_split_reproduction_checks.json").open("w", encoding="utf-8") as f:
        json.dump(metric_checks, f, indent=2)

    log("Finished.")
    log(f"Results directory: {output_dir}")
    for item in metric_checks:
        log(f"{item['model']}: observed={item['observed']} | matches original={item['within_1e-4']}")


if __name__ == "__main__":
    main()
