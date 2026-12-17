
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    f1_score,
)


LABELS = [
    "self direction", "stimulation", "hedonism", "achievement", "power",
    "security", "conformity", "tradition", "benevolence", "universalism",
]
CLASS_IDS = np.arange(10)
MODEL_SPECS = {
    "Controlled BERT": {
        "csv_suffix": "seed42_test_predictions.csv",
        "meta_suffix": "seed42_prediction_export_metadata.json",
    },
    "KGRV-Former": {
        "csv_suffix": "seed42_test_predictions.csv",
        "meta_suffix": "seed42_prediction_export_metadata.json",
    },
    "Standard BERT": {
        "csv_suffix": "standard_bert_seed42_original_predictions.csv",
        "meta_suffix": "standard_bert_seed42_export_metadata.json",
    },
}
PAIRWISE = [
    ("KGRV-Former", "Controlled BERT"),
    ("KGRV-Former", "Standard BERT"),
]


def read_source_suffix(source_path, suffix):
    source_path = Path(source_path).expanduser().resolve()

    if source_path.is_dir():
        matches = [
            p for p in source_path.rglob("*")
            if p.is_file() and p.name.endswith(suffix)
        ]
        if len(matches) != 1:
            found = [str(p.relative_to(source_path)) for p in matches]
            raise RuntimeError(
                f"{source_path}: expected exactly one file ending in "
                f"{suffix!r}; found {found}"
            )
        match = matches[0]
        return match.read_bytes(), str(match.relative_to(source_path))

    if source_path.is_file() and zipfile.is_zipfile(source_path):
        with zipfile.ZipFile(source_path, "r") as zf:
            matches = [
                name for name in zf.namelist()
                if not name.endswith("/") and name.endswith(suffix)
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    f"{source_path}: expected exactly one ZIP member ending in "
                    f"{suffix!r}; found {matches}"
                )
            return zf.read(matches[0]), matches[0]

    raise FileNotFoundError(
        f"Input must be an extracted folder or a ZIP archive: {source_path}"
    )


def load_model_archive(model_name, source_path):
    spec = MODEL_SPECS[model_name]
    csv_bytes, csv_member = read_source_suffix(source_path, spec["csv_suffix"])
    meta_bytes, meta_member = read_source_suffix(source_path, spec["meta_suffix"])
    df = pd.read_csv(io.BytesIO(csv_bytes))
    meta = json.loads(meta_bytes.decode("utf-8"))

    required = {"test_index", "review_hash", "y_true", "y_pred"}
    missing = required.difference(df.columns)
    if missing:
        raise RuntimeError(f"{model_name}: missing CSV columns {sorted(missing)}")

    if "row_id" not in df.columns:
        df["row_id"] = df["test_index"]

    df = df[["row_id", "test_index", "review_hash", "y_true", "y_pred"]].copy()
    for col in ["row_id", "test_index", "y_true", "y_pred"]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(np.int64)
    df["review_hash"] = df["review_hash"].astype(str)

    return df, meta, csv_member, meta_member


def macro_f1_fast(y_true, y_pred, n_classes=10):
    cm = np.bincount(
        y_true * n_classes + y_pred,
        minlength=n_classes * n_classes,
    ).reshape(n_classes, n_classes)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2.0 * tp + fp + fn
    f1 = np.divide(
        2.0 * tp, denom,
        out=np.zeros_like(tp),
        where=denom > 0,
    )
    return float(f1.mean())


def percentile_ci(values):
    lo, hi = np.quantile(np.asarray(values), [0.025, 0.975])
    return float(lo), float(hi)


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        candidate = (m - rank) * p_values[idx]
        running = max(running, candidate)
        adjusted[idx] = min(running, 1.0)
    return adjusted


def paired_stratified_bootstrap(y, pred_dict, n_boot, seed):
    rng = np.random.default_rng(seed)
    class_indices = [
        np.flatnonzero(y == class_id) for class_id in CLASS_IDS
    ]
    model_metrics = {
        name: {"macro_f1": np.empty(n_boot), "accuracy": np.empty(n_boot)}
        for name in pred_dict
    }
    pair_diffs = {
        pair: {
            "macro_f1": np.empty(n_boot),
            "accuracy": np.empty(n_boot),
        }
        for pair in PAIRWISE
    }

    for b in range(n_boot):
        sampled = np.concatenate([
            rng.choice(ix, size=len(ix), replace=True)
            for ix in class_indices
        ])
        yb = y[sampled]
        for name, pred in pred_dict.items():
            pb = pred[sampled]
            model_metrics[name]["macro_f1"][b] = macro_f1_fast(yb, pb)
            model_metrics[name]["accuracy"][b] = np.mean(yb == pb)

        for a, c in PAIRWISE:
            pair_diffs[(a, c)]["macro_f1"][b] = (
                model_metrics[a]["macro_f1"][b]
                - model_metrics[c]["macro_f1"][b]
            )
            pair_diffs[(a, c)]["accuracy"][b] = (
                model_metrics[a]["accuracy"][b]
                - model_metrics[c]["accuracy"][b]
            )

    return model_metrics, pair_diffs


def paired_cluster_bootstrap(y, pred_dict, groups, n_boot, seed):
    rng = np.random.default_rng(seed)
    unique_groups, group_codes = np.unique(groups, return_inverse=True)
    group_rows = [
        np.flatnonzero(group_codes == g)
        for g in range(len(unique_groups))
    ]
    n_groups = len(group_rows)

    pair_diffs = {
        pair: {
            "macro_f1": np.empty(n_boot),
            "accuracy": np.empty(n_boot),
        }
        for pair in PAIRWISE
    }
    for b in range(n_boot):
        chosen_groups = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([group_rows[g] for g in chosen_groups])
        yb = y[idx]
        sampled_metrics = {}
        for name, pred in pred_dict.items():
            pb = pred[idx]
            sampled_metrics[name] = {
                "macro_f1": macro_f1_fast(yb, pb),
                "accuracy": float(np.mean(yb == pb)),
            }
        for a, c in PAIRWISE:
            pair_diffs[(a, c)]["macro_f1"][b] = (
                sampled_metrics[a]["macro_f1"]
                - sampled_metrics[c]["macro_f1"]
            )
            pair_diffs[(a, c)]["accuracy"][b] = (
                sampled_metrics[a]["accuracy"]
                - sampled_metrics[c]["accuracy"]
            )
    return pair_diffs


def paired_approx_randomization(y, pred_a, pred_b, groups=None,
                                n_perm=100_000, seed=20261204):
    rng = np.random.default_rng(seed)
    observed = macro_f1_fast(y, pred_a) - macro_f1_fast(y, pred_b)

    if groups is None:
        unit_codes = np.arange(len(y))
    else:
        _, unit_codes = np.unique(groups, return_inverse=True)
    n_units = int(unit_codes.max()) + 1

    extreme = 0
    for _ in range(n_perm):
        swap_units = rng.integers(0, 2, size=n_units).astype(bool)
        swap = swap_units[unit_codes]
        perm_a = np.where(swap, pred_b, pred_a)
        perm_b = np.where(swap, pred_a, pred_b)
        delta = macro_f1_fast(y, perm_a) - macro_f1_fast(y, perm_b)
        if abs(delta) >= abs(observed) - 1e-15:
            extreme += 1

    return {
        "observed_difference": float(observed),
        "extreme_permutations": int(extreme),
        "permutations": int(n_perm),
        "p_raw": float((extreme + 1) / (n_perm + 1)),
    }


def cluster_accuracy_randomization(y, pred_a, pred_b, groups,
                                   n_perm=100_000, seed=20261244):
    unique_groups, codes = np.unique(groups, return_inverse=True)
    n_groups = len(unique_groups)
    correct_a = (pred_a == y).astype(np.int64)
    correct_b = (pred_b == y).astype(np.int64)
    group_differences = np.bincount(
        codes, weights=(correct_a - correct_b), minlength=n_groups
    )
    observed = float(group_differences.sum() / len(y))

    rng = np.random.default_rng(seed)
    extreme = 0
    batch_size = 2000
    done = 0
    while done < n_perm:
        size = min(batch_size, n_perm - done)
        signs = rng.choice(
            np.array([-1, 1], dtype=np.int8),
            size=(size, n_groups),
        )
        perm_differences = (
            signs * group_differences[None, :]
        ).sum(axis=1) / len(y)
        extreme += int(np.sum(
            np.abs(perm_differences) >= abs(observed) - 1e-15
        ))
        done += size

    return {
        "observed_difference": observed,
        "extreme_permutations": int(extreme),
        "permutations": int(n_perm),
        "p_raw": float((extreme + 1) / (n_perm + 1)),
    }


def exact_mcnemar(y, pred_a, pred_b):
    correct_a = pred_a == y
    correct_b = pred_b == y
    a_only = int(np.sum(correct_a & ~correct_b))
    b_only = int(np.sum(~correct_a & correct_b))
    n_discordant = a_only + b_only
    p = (
        float(binomtest(min(a_only, b_only), n=n_discordant,
                        p=0.5, alternative="two-sided").pvalue)
        if n_discordant else 1.0
    )
    return {
        "model_a_only_correct": a_only,
        "model_b_only_correct": b_only,
        "discordant_pairs": n_discordant,
        "p_raw": p,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controlled-path", "--controlled-zip", dest="controlled_path", required=True,
                        help="Extracted Controlled BERT folder OR its ZIP archive")
    parser.add_argument("--kgrv-path", "--kgrv-zip", dest="kgrv_path", required=True,
                        help="Extracted KGRV-Former folder OR its ZIP archive")
    parser.add_argument("--standard-path", "--standard-zip", dest="standard_path", required=True,
                        help="Extracted Standard BERT folder OR its ZIP archive")
    parser.add_argument("--output-dir", default="seed42_paired_statistics")
    parser.add_argument("--bootstrap", type=int, default=20000)
    parser.add_argument("--permutations", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()

    input_paths = {
        "Controlled BERT": Path(args.controlled_path),
        "KGRV-Former": Path(args.kgrv_path),
        "Standard BERT": Path(args.standard_path),
    }
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data, metadata, source_members = {}, {}, {}
    for name, path in input_paths.items():
        data[name], metadata[name], csv_member, meta_member = load_model_archive(name, path)
        source_members[name] = {
            "input_path": str(path.resolve()),
            "input_type": "directory" if path.is_dir() else "zip",
            "prediction_csv": csv_member,
            "metadata_json": meta_member,
        }

    for name, meta in metadata.items():
        if int(meta.get("seed", -1)) != 42:
            raise RuntimeError(f"{name}: metadata does not identify seed 42.")
        if int(meta.get("n_test", -1)) != 1671:
            raise RuntimeError(f"{name}: metadata n_test is not 1,671.")

    base = data["KGRV-Former"]
    for name, df in data.items():
        if len(df) != 1671:
            raise RuntimeError(f"{name}: expected 1,671 rows; found {len(df)}.")
        if df.isna().any().any():
            raise RuntimeError(f"{name}: missing values in prediction file.")
        if not df["test_index"].is_unique:
            raise RuntimeError(f"{name}: duplicate test_index values.")
        if not df["row_id"].is_unique:
            raise RuntimeError(f"{name}: duplicate row_id values.")
        if not np.array_equal(base["test_index"].to_numpy(), df["test_index"].to_numpy()):
            raise RuntimeError(f"{name}: test_index order does not match KGRV-Former.")
        if not np.array_equal(base["row_id"].to_numpy(), df["row_id"].to_numpy()):
            raise RuntimeError(f"{name}: row_id order does not match KGRV-Former.")
        if not np.array_equal(base["review_hash"].to_numpy(), df["review_hash"].to_numpy()):
            raise RuntimeError(f"{name}: review_hash order does not match KGRV-Former.")
        if not np.array_equal(base["y_true"].to_numpy(), df["y_true"].to_numpy()):
            raise RuntimeError(f"{name}: y_true order does not match KGRV-Former.")
        if not set(df["y_pred"].unique()).issubset(set(CLASS_IDS)):
            raise RuntimeError(f"{name}: predictions contain invalid class IDs.")

        meta_hash = meta.get("test_index_sha256_in_evaluation_order")
        actual_hash = hashlib.sha256(
            np.ascontiguousarray(df["test_index"].to_numpy(), dtype=np.int64).tobytes()
        ).hexdigest()
        if meta_hash and meta_hash != actual_hash:
            raise RuntimeError(f"{name}: metadata test-index SHA-256 mismatch.")

    normalized_orders = {
        name: [str(x).replace("_", " ") for x in meta.get("label_order", [])]
        for name, meta in metadata.items()
    }
    if len({tuple(x) for x in normalized_orders.values()}) != 1:
        raise RuntimeError("The three input sources do not use the same label order.")

    y = base["y_true"].to_numpy(dtype=np.int64)
    groups = base["review_hash"].to_numpy()
    pred = {
        name: df["y_pred"].to_numpy(dtype=np.int64)
        for name, df in data.items()
    }

    model_boot, paired_boot = paired_stratified_bootstrap(
        y, pred, args.bootstrap, args.seed
    )
    metrics_rows = []
    class_rows = []
    for name in ["Standard BERT", "Controlled BERT", "KGRV-Former"]:
        p = pred[name]
        precision, recall, f1, support = precision_recall_fscore_support(
            y, p, labels=CLASS_IDS, zero_division=0
        )
        metrics_rows.append({
            "model": name,
            "n_test": len(y),
            "correct": int(np.sum(y == p)),
            "accuracy": float(accuracy_score(y, p)),
            "accuracy_ci95_low": percentile_ci(model_boot[name]["accuracy"])[0],
            "accuracy_ci95_high": percentile_ci(model_boot[name]["accuracy"])[1],
            "macro_f1": float(f1_score(y, p, labels=CLASS_IDS,
                                       average="macro", zero_division=0)),
            "macro_f1_ci95_low": percentile_ci(model_boot[name]["macro_f1"])[0],
            "macro_f1_ci95_high": percentile_ci(model_boot[name]["macro_f1"])[1],
            "weighted_f1": float(f1_score(y, p, labels=CLASS_IDS,
                                          average="weighted", zero_division=0)),
        })
        for i, label in enumerate(LABELS):
            class_rows.append({
                "model": name,
                "class_id": i,
                "class": label,
                "precision": precision[i],
                "recall": recall[i],
                "f1": f1[i],
                "support": int(support[i]),
            })

    cluster_boot = paired_cluster_bootstrap(
        y, pred, groups, args.bootstrap, args.seed + 1
    )
    comparison_rows = []
    raw_macro_p, raw_accuracy_p = [], []
    temp = {}
    for pair_idx, (a, b) in enumerate(PAIRWISE):
        perm_row = paired_approx_randomization(
            y, pred[a], pred[b], groups=None,
            n_perm=args.permutations, seed=args.seed + 10 + pair_idx
        )
        perm_cluster = paired_approx_randomization(
            y, pred[a], pred[b], groups=groups,
            n_perm=args.permutations, seed=args.seed + 20 + pair_idx
        )
        cluster_acc_perm = cluster_accuracy_randomization(
            y, pred[a], pred[b], groups,
            n_perm=args.permutations, seed=args.seed + 30 + pair_idx
        )
        mcnemar = exact_mcnemar(y, pred[a], pred[b])

        boot = paired_boot[(a, b)]
        cboot = cluster_boot[(a, b)]
        macro_diff = macro_f1_fast(y, pred[a]) - macro_f1_fast(y, pred[b])
        accuracy_diff = float(np.mean(pred[a] == y) - np.mean(pred[b] == y))

        raw_macro_p.append(perm_row["p_raw"])
        raw_accuracy_p.append(mcnemar["p_raw"])
        temp[(a, b)] = {
            "perm_row": perm_row,
            "perm_cluster": perm_cluster,
            "cluster_acc_perm": cluster_acc_perm,
            "mcnemar": mcnemar,
            "boot": boot,
            "cluster_boot": cboot,
            "macro_diff": macro_diff,
            "accuracy_diff": accuracy_diff,
        }

    macro_holm = holm_adjust(raw_macro_p)
    accuracy_holm = holm_adjust(raw_accuracy_p)
    cluster_macro_holm = holm_adjust([
        temp[p]["perm_cluster"]["p_raw"] for p in PAIRWISE
    ])
    cluster_accuracy_holm = holm_adjust([
        temp[p]["cluster_acc_perm"]["p_raw"] for p in PAIRWISE
    ])

    for i, (a, b) in enumerate(PAIRWISE):
        t = temp[(a, b)]
        boot, cboot = t["boot"], t["cluster_boot"]
        f1_ci = percentile_ci(boot["macro_f1"])
        acc_ci = percentile_ci(boot["accuracy"])
        cf1_ci = percentile_ci(cboot["macro_f1"])
        cacc_ci = percentile_ci(cboot["accuracy"])
        comparison_rows.append({
            "comparison": f"{a} vs {b}",
            "macro_f1_difference_A_minus_B": t["macro_diff"],
            "macro_f1_difference_pp": t["macro_diff"] * 100,
            "paired_stratified_bootstrap_ci95_low_pp": f1_ci[0] * 100,
            "paired_stratified_bootstrap_ci95_high_pp": f1_ci[1] * 100,
            "approx_randomization_p_raw": t["perm_row"]["p_raw"],
            "approx_randomization_p_holm": float(macro_holm[i]),
            "accuracy_difference_A_minus_B": t["accuracy_diff"],
            "accuracy_difference_pp": t["accuracy_diff"] * 100,
            "paired_stratified_accuracy_ci95_low_pp": acc_ci[0] * 100,
            "paired_stratified_accuracy_ci95_high_pp": acc_ci[1] * 100,
            "mcnemar_exact_p_raw": t["mcnemar"]["p_raw"],
            "mcnemar_exact_p_holm": float(accuracy_holm[i]),
            "A_only_correct": t["mcnemar"]["model_a_only_correct"],
            "B_only_correct": t["mcnemar"]["model_b_only_correct"],
            "discordant_pairs": t["mcnemar"]["discordant_pairs"],
            "cluster_bootstrap_macro_ci95_low_pp": cf1_ci[0] * 100,
            "cluster_bootstrap_macro_ci95_high_pp": cf1_ci[1] * 100,
            "cluster_macro_randomization_p_raw": t["perm_cluster"]["p_raw"],
            "cluster_macro_randomization_p_holm": float(cluster_macro_holm[i]),
            "cluster_bootstrap_accuracy_ci95_low_pp": cacc_ci[0] * 100,
            "cluster_bootstrap_accuracy_ci95_high_pp": cacc_ci[1] * 100,
            "cluster_accuracy_randomization_p_raw": t["cluster_acc_perm"]["p_raw"],
            "cluster_accuracy_randomization_p_holm": float(cluster_accuracy_holm[i]),
        })

    alignment_rows = []
    for name, df in data.items():
        alignment_rows.append({
            "model": name,
            "rows": len(df),
            "unique_test_index": int(df["test_index"].nunique()),
            "unique_row_id": int(df["row_id"].nunique()),
            "missing_cells": int(df.isna().sum().sum()),
            "same_test_index_order_as_KGRV": bool(np.array_equal(
                base["test_index"].to_numpy(), df["test_index"].to_numpy())),
            "same_review_hash_order_as_KGRV": bool(np.array_equal(
                base["review_hash"].to_numpy(), df["review_hash"].to_numpy())),
            "same_y_true_order_as_KGRV": bool(np.array_equal(
                base["y_true"].to_numpy(), df["y_true"].to_numpy())),
            "unique_review_hashes": int(df["review_hash"].nunique()),
            "rows_in_repeated_hash_groups": int(
                df["review_hash"].duplicated(keep=False).sum()
            ),
            "metadata_test_index_hash": metadata[name].get(
                "test_index_sha256_in_evaluation_order"
            ),
        })

    merged = base[["row_id", "test_index", "review_hash", "y_true"]].copy()
    for name in ["Standard BERT", "Controlled BERT", "KGRV-Former"]:
        merged[name.replace(" ", "_").replace("-", "_") + "_y_pred"] = pred[name]
    group_records = []
    for review_hash, grp in merged.groupby("review_hash", sort=False):
        if len(grp) > 1:
            labels = sorted(set(map(int, grp["y_true"])))
            record = {
                "review_hash": review_hash,
                "n_rows": len(grp),
                "n_distinct_true_labels": len(labels),
                "true_label_ids": ";".join(map(str, labels)),
                "true_label_names": ";".join(LABELS[x] for x in labels),
                "test_indices": ";".join(map(str, grp["test_index"].tolist())),
                "row_ids": ";".join(map(str, grp["row_id"].tolist())),
            }
            for name in ["Standard_BERT", "Controlled_BERT", "KGRV_Former"]:
                col = name + "_y_pred"
                record[name + "_predictions"] = ";".join(
                    map(str, grp[col].tolist())
                )
                record[name + "_prediction_unique_count"] = int(grp[col].nunique())
            group_records.append(record)

    duplicate_groups = pd.DataFrame(group_records)
    duplicate_rows = merged[
        merged["review_hash"].isin(
            duplicate_groups["review_hash"] if len(duplicate_groups) else []
        )
    ].copy()

    audit = {
        "seed": 42,
        "test_size": len(y),
        "models": list(data.keys()),
        "test_index_hashes_match": len({
            meta.get("test_index_sha256_in_evaluation_order")
            for meta in metadata.values()
        }) == 1,
        "ordered_test_indices_identical": True,
        "ordered_review_hashes_identical": True,
        "ordered_true_labels_identical": True,
        "unique_test_indices": int(base["test_index"].nunique()),
        "unique_review_hashes": int(base["review_hash"].nunique()),
        "duplicate_review_hash_groups": int(len(duplicate_groups)),
        "rows_in_duplicate_hash_groups": int(len(duplicate_rows)),
        "duplicate_hash_groups_with_conflicting_true_labels": int(
            (duplicate_groups["n_distinct_true_labels"] > 1).sum()
        ) if len(duplicate_groups) else 0,
        "duplicate_text_prediction_consistency": {
            col: int(duplicate_groups[col].eq(1).sum())
            for col in [
                "Standard_BERT_prediction_unique_count",
                "Controlled_BERT_prediction_unique_count",
                "KGRV_Former_prediction_unique_count",
            ]
        } if len(duplicate_groups) else {},
        "source_members": source_members,
    }

    metrics_df = pd.DataFrame(metrics_rows)
    comparisons_df = pd.DataFrame(comparison_rows)
    class_df = pd.DataFrame(class_rows)
    alignment_df = pd.DataFrame(alignment_rows)

    metrics_df.to_csv(out_dir / "seed42_model_metrics.csv", index=False)
    comparisons_df.to_csv(out_dir / "seed42_paired_statistical_tests.csv", index=False)
    class_df.to_csv(out_dir / "seed42_classwise_metrics.csv", index=False)
    alignment_df.to_csv(out_dir / "seed42_alignment_audit.csv", index=False)
    duplicate_groups.to_csv(out_dir / "seed42_duplicate_hash_groups.csv", index=False)
    duplicate_rows.to_csv(out_dir / "seed42_duplicate_hash_rows.csv", index=False)
    merged.to_csv(out_dir / "seed42_aligned_predictions_all_models.csv", index=False)

    with open(out_dir / "seed42_alignment_and_duplicate_audit.json", "w") as f:
        json.dump(audit, f, indent=2)

    result_json = {
        "analysis": {
            "seed": 42,
            "n_test": len(y),
            "primary_metric": "macro-F1",
            "secondary_metric": "accuracy",
            "paired_approximate_randomization_permutations": args.permutations,
            "paired_bootstrap_resamples": args.bootstrap,
            "cluster_sensitivity_bootstrap_resamples": args.bootstrap,
            "cluster_sensitivity_permutations": args.permutations,
            "confidence_interval": "percentile 95% (2.5th, 97.5th)",
            "holm_correction": (
                "Applied separately across the two KGRV-Former pairwise "
                "comparisons for macro-F1 and accuracy."
            ),
            "random_seeds": {
                "bootstrap": args.seed,
                "permutation": args.seed + 10,
            },
        },
        "model_metrics": metrics_rows,
        "paired_comparisons": comparison_rows,
        "data_audit": audit,
    }
    with open(out_dir / "seed42_statistical_results.json", "w") as f:
        json.dump(result_json, f, indent=2)


    lookup = {r["model"]: r for r in metrics_rows}
    comp_lookup = {r["comparison"]: r for r in comparison_rows}
    r_cc = comp_lookup["KGRV-Former vs Controlled BERT"]
    r_cs = comp_lookup["KGRV-Former vs Standard BERT"]
   
    for name in ["Standard BERT", "Controlled BERT", "KGRV-Former"]:
        r = lookup[name]
        report += (
            f"| {name} | {r['accuracy']*100:.2f}% "
            f"[{r['accuracy_ci95_low']*100:.2f}, {r['accuracy_ci95_high']*100:.2f}] | "
            f"{r['macro_f1']*100:.2f}% "
            f"[{r['macro_f1_ci95_low']*100:.2f}, {r['macro_f1_ci95_high']*100:.2f}] | "
            f"{r['weighted_f1']*100:.2f}% |\\n"
        )

    (out_dir / "seed42_statistical_analysis_report.md").write_text(report, encoding="utf-8")

    xlsx_path = out_dir / "seed42_paired_statistical_analysis.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        metrics_df.to_excel(writer, sheet_name="Model_Metrics", index=False)
        comparisons_df.to_excel(writer, sheet_name="Paired_Tests", index=False)
        alignment_df.to_excel(writer, sheet_name="Alignment_Audit", index=False)
        class_df.to_excel(writer, sheet_name="Classwise_Metrics", index=False)
        duplicate_groups.to_excel(writer, sheet_name="Duplicate_Hash_Groups", index=False)
        duplicate_rows.to_excel(writer, sheet_name="Duplicate_Hash_Rows", index=False)
        merged.to_excel(writer, sheet_name="Aligned_Predictions", index=False)

        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for col_cells in ws.columns:
                max_len = max(
                    (len(str(cell.value)) if cell.value is not None else 0)
                    for cell in col_cells
                )
                ws.column_dimensions[col_cells[0].column_letter].width = min(
                    max(max_len + 2, 12), 48
                )

    print("Analysis completed.")
    print(f"Output directory: {out_dir.resolve()}")
    print(metrics_df.to_string(index=False))
    print(comparisons_df[[
        "comparison", "macro_f1_difference_pp",
        "paired_stratified_bootstrap_ci95_low_pp",
        "paired_stratified_bootstrap_ci95_high_pp",
        "approx_randomization_p_raw", "approx_randomization_p_holm",
        "accuracy_difference_pp", "mcnemar_exact_p_raw",
        "mcnemar_exact_p_holm"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
