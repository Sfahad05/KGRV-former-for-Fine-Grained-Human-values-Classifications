from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

EXPECTED_ROWS = 11140
BASELINE_TEST_SIZE = 0.15  # 1,671 rows, matching the existing KGRV-Former test-set size
BASELINE_VAL_FRACTION = 0.20
SPLIT_SHUFFLE_SEED = 7
SPLIT_RANDOM_STATE = 0

CLASS_NAMES = [
    "self-direction", "conformity", "hedonism", "benevolence", "stimulation",
    "security", "achievement", "power", "universalism", "tradition",
]
PARENT_NAMES = [
    "openness to change", "self-enhancement", "conservation", "self-transcendence"
]
NODE_NAMES = PARENT_NAMES + CLASS_NAMES
PARENT_ID = {name: i for i, name in enumerate(PARENT_NAMES)}
LEAF_ID = {name: len(PARENT_NAMES) + i for i, name in enumerate(CLASS_NAMES)}
LABEL_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
ID_TO_LABEL = {i: name for name, i in LABEL_TO_ID.items()}


HIERARCHY_EDGES = [
    (0, 4, 1.0),   # openness -> self-direction
    (0, 8, 1.0),   # openness -> stimulation
    (0, 6, 0.5),   # openness -> hedonism
    (1, 6, 0.5),   # self-enhancement -> hedonism
    (1, 10, 1.0),  # self-enhancement -> achievement
    (1, 11, 1.0),  # self-enhancement -> power
    (2, 9, 1.0),   # conservation -> security
    (2, 5, 1.0),   # conservation -> conformity
    (2, 13, 1.0),  # conservation -> tradition
    (3, 7, 1.0),   # self-transcendence -> benevolence
    (3, 12, 1.0),  # self-transcendence -> universalism
]


def normalize_label(value: object) -> str:
    s = str(value).strip().lower().replace("_", " ")
    s = " ".join(s.split())
    if s == "self direction":
        s = "self-direction"
    return s


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(data_path: str | Path):
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    df = pd.read_csv(data_path)
    required = {"category", "Base_Reviews"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected the original {EXPECTED_ROWS}-row AmazonHVV dataset, found {len(df)} rows. "
            "Do not substitute the duplicate-audited dataset."
        )
    labels = np.asarray([normalize_label(x) for x in df["category"].tolist()], dtype=object)
    unknown = sorted(set(labels) - set(CLASS_NAMES))
    absent = sorted(set(CLASS_NAMES) - set(labels))
    if unknown or absent:
        raise ValueError(f"Unexpected label mapping. Unknown={unknown}; absent={absent}")
    texts = df["Base_Reviews"].fillna("none").astype(str).tolist()
    return df, texts, labels


def build_hierarchical_targets(labels: List[str] | np.ndarray) -> np.ndarray:
   
    parent_for_leaf = {
        "self-direction": [0],
        "stimulation": [0],
        "achievement": [1],
        "power": [1],
        "hedonism": [0, 1],
        "security": [2],
        "conformity": [2],
        "tradition": [2],
        "benevolence": [3],
        "universalism": [3],
    }
    y = np.zeros((len(labels), len(NODE_NAMES)), dtype=np.float32)
    for i, raw in enumerate(labels):
        label = normalize_label(raw)
        if label not in LEAF_ID:
            raise ValueError(f"Unknown label: {raw!r}")
        y[i, LEAF_ID[label]] = 1.0
        for parent_id in parent_for_leaf[label]:
            y[i, parent_id] = 1.0
    return y


def build_baseline_split_indices(
    n_rows: int,
    test_size: float = BASELINE_TEST_SIZE,
    validation_fraction: float = BASELINE_VAL_FRACTION,
):
    ids = list(range(int(n_rows)))
    rng = np.random.RandomState(SPLIT_SHUFFLE_SEED)
    rng.shuffle(ids)
    shuffled_ids = np.asarray(ids, dtype=np.int64)

    train_val, test = train_test_split(
        shuffled_ids,
        test_size=float(test_size),
        random_state=SPLIT_RANDOM_STATE,
    )
    train, validation = train_test_split(
        train_val,
        test_size=float(validation_fraction),
        random_state=SPLIT_RANDOM_STATE,
    )
    return (
        np.asarray(train, dtype=np.int64),
        np.asarray(validation, dtype=np.int64),
        np.asarray(test, dtype=np.int64),
    )


def get_or_create_baseline_split_manifest(
    data_path: str | Path,
    manifest_path: str | Path,
    test_size: float = BASELINE_TEST_SIZE,
    validation_fraction: float = BASELINE_VAL_FRACTION,
) -> Dict[str, np.ndarray]:
    df, texts, labels = load_dataset(data_path)
    train, validation, test = build_baseline_split_indices(
        len(df), test_size=test_size, validation_fraction=validation_fraction
    )

    # Keep split membership and original upstream order in a portable manifest.
    split_name = np.full(len(df), "train", dtype=object)
    split_order = np.full(len(df), -1, dtype=np.int64)
    for name, ids in (("train", train), ("validation", validation), ("test", test)):
        split_name[ids] = name
        split_order[ids] = np.arange(len(ids), dtype=np.int64)

    manifest = pd.DataFrame({
        "row_index": np.arange(len(df), dtype=np.int64),
        "split": split_name,
        "split_order": split_order,
        "category": labels,
    })
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    if manifest_path.exists():
        old = pd.read_csv(manifest_path)
        cols = ["row_index", "split", "split_order", "category"]
        old = old[cols].sort_values("row_index").reset_index(drop=True)
        new = manifest[cols].sort_values("row_index").reset_index(drop=True)
        if not old.equals(new):
            raise ValueError(
                f"Existing baseline split manifest does not reproduce the configured "
                f"upstream-style split: {manifest_path}. Preserve it and inspect the dataset "
                "hash/order before regenerating."
            )
    else:
        manifest.to_csv(manifest_path, index=False)

    metadata = {
        "dataset_file_name": Path(data_path).name,
        "dataset_sha256": sha256_file(data_path),
        "rows": int(len(df)),
        "split_method": "original WOS preprocessing sequence used by HiAGM and Contrastive-HTC",
        "shuffle_seed": SPLIT_SHUFFLE_SEED,
        "train_test_split_random_state": SPLIT_RANDOM_STATE,
        "test_fraction": float(test_size),
        "validation_fraction_of_remaining_train_pool": float(validation_fraction),
        "stratification": None,
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "test_size_reason": "Adjusted from upstream WOS 0.20 to 0.15 to match the 1,671-row KGRV-Former held-out set.",
        "same_test_row_ids_as_kgrv_former": False,
        "duplicate_removal": False,
        "text_column": "Base_Reviews",
        "title_concatenated": False,
        "class_names": CLASS_NAMES,
        "node_names": NODE_NAMES,
        "hedonism_parent_targets": "Both parent targets are 1.0; graph edge priors remain 0.5/0.5.",
    }
    meta_path = manifest_path.with_suffix(".json")
    if meta_path.exists():
        old_meta = json.loads(meta_path.read_text())
        if old_meta.get("dataset_sha256") != metadata["dataset_sha256"]:
            raise ValueError("Dataset SHA256 differs from the dataset used for this split manifest.")
        if old_meta.get("test_rows") != metadata["test_rows"]:
            raise ValueError("Existing split metadata has a different test-set size.")
    else:
        meta_path.write_text(json.dumps(metadata, indent=2))

    return {
        "df": df,
        "texts": texts,
        "labels": labels,
        "y_leaf": np.asarray([LABEL_TO_ID[x] for x in labels], dtype=np.int64),
        "y_hier": build_hierarchical_targets(labels),
        "train": train,
        "validation": validation,
        "test": test,
        "manifest_path": manifest_path,
        "metadata_path": meta_path,
        "dataset_sha256": metadata["dataset_sha256"],
        "metadata": metadata,
    }
