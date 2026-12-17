from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data_utils import get_or_create_baseline_split_manifest
from common.metrics import save_evaluation
from contrastive_htc.train import (
    set_original_hgclr_seed,
    build_model,
    make_loader,
    predict,
)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the validation-selected original HGCLR checkpoints on the held-out set."
    )
    parser.add_argument("--data_path", type=str, default=str(ROOT / "data" / "AmazonHVV.csv"))
    parser.add_argument("--model_name", type=str, default="bert-base-uncased")
    parser.add_argument("--output_dir", type=str, default=str(ROOT / "outputs" / "contrastive_htc"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--lambda_contrastive", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--tau", type=float, default=1.0)
    args = parser.parse_args()
    if args.max_length != 512:
        raise ValueError("The faithful Contrastive-HTC test adapter uses max_length=512.")

    out = Path(args.output_dir)
    if not out.exists():
        raise FileNotFoundError(f"Training output directory does not exist: {out}")

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")

    set_original_hgclr_seed(args.seed)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    split = get_or_create_baseline_split_manifest(
        args.data_path,
        ROOT / "shared" / "baseline_split_original_wos_protocol_test15.csv",
    )

    from contrastive_htc.train import encode_amazon_reviews
    input_ids, attention_mask = encode_amazon_reviews(
        split["texts"], tokenizer, max_length=args.max_length
    )
    test_loader = make_loader(
        split["test"], input_ids, attention_mask, split["y_hier"],
        args.batch_size, True, workers=args.num_workers,
    )

    model = build_model(args, tokenizer).to(device)
    results = {}

    for checkpoint_name in ("macro", "micro"):
        checkpoint_path = out / f"checkpoint_best_{checkpoint_name}.pt"
        if not checkpoint_path.exists():
            continue
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        model.load_state_dict(checkpoint["param"])
        row_ids, logits = predict(model, test_loader, device)
        metrics = save_evaluation(
            out,
            f"contrastive_htc_best_{checkpoint_name}",
            row_ids,
            split["y_leaf"][row_ids],
            logits,
        )
        results[checkpoint_name] = {
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "validation_best_score": float(checkpoint["best_score"]),
            "test_metrics": metrics,
        }

    if not results:
        raise FileNotFoundError(
            "No validation-selected checkpoint found. Run contrastive_htc/train.py first."
        )

    shutil.copy2(split["manifest_path"], out / "baseline_split_manifest.csv")
    (out / "test_results.json").write_text(
        json.dumps(
            {
                "test_rows": int(len(split["test"])),
                "dataset_sha256": split["dataset_sha256"],
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("[HGCLR TEST]", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
