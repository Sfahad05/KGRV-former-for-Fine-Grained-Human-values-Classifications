from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common.data_utils import (
    get_or_create_baseline_split_manifest,
    CLASS_NAMES,
)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare the original WOS-style baseline split, with a 1,671-row test set."
    )
    parser.add_argument("--data_path", default=str(ROOT / "data" / "AmazonHVV.csv"))
    parser.add_argument(
        "--manifest_path",
        default=str(ROOT / "shared" / "baseline_split_original_wos_protocol_test15.csv"),
    )
    args = parser.parse_args()

    split = get_or_create_baseline_split_manifest(
        args.data_path,
        args.manifest_path,
    )
    print("AmazonHVV dataset and baseline-specific split verified.")
    print(f"Rows: {len(split['texts'])}")
    print(f"Training: {len(split['train'])}")
    print(f"Validation: {len(split['validation'])}")
    print(f"Held-out test: {len(split['test'])}")
    print("Split method: original WOS shuffle/split sequence from both repositories")
    print("Shuffle seed: 7; train_test_split random_state: 0; stratification: none")
    print("Test fraction: 0.15 (adjusted only to match KGRV-Former test-set size)")
    print("\nTest class support:")
    print(
        pd.Series(split["labels"][split["test"]])
        .value_counts()
        .reindex(CLASS_NAMES, fill_value=0)
    )
    print(f"\nManifest: {Path(args.manifest_path).resolve()}")
    print(f"Dataset SHA256: {split['dataset_sha256']}")
    print("NOTE: test-set size matches KGRV-Former (1,671), but row IDs are baseline-specific.")


if __name__ == "__main__":
    main()
