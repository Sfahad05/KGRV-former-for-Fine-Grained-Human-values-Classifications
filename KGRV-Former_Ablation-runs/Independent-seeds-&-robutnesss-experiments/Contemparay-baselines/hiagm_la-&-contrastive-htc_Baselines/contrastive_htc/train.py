from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data_utils import (
    get_or_create_baseline_split_manifest,
    CLASS_NAMES,
    NODE_NAMES,
)
from common.metrics import evaluate_leaf_logits
from contrastive_htc.model import ContrastiveHTCModel
from contrastive_htc.upstream_optim import Adam, ScheduledOptim
from contrastive_htc.text_preprocess import clean_contrastive_text


def set_original_hgclr_seed(seed: int = 3):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class HGCLDataset(Dataset):
    def __init__(self, row_ids, input_ids, attention_mask, hierarchy_targets):
        self.row_ids = np.asarray(row_ids, dtype=np.int64)
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.targets = torch.as_tensor(hierarchy_targets, dtype=torch.float32)

    def __len__(self):
        return len(self.row_ids)

    def __getitem__(self, item):
        rid = int(self.row_ids[item])
        return (
            rid,
            self.input_ids[rid],
            self.attention_mask[rid],
            self.targets[rid],
        )


def encode_amazon_reviews(texts, tokenizer, max_length=512):
    pad_id = int(tokenizer.pad_token_id)
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    all_ids = np.full((len(texts), max_length), pad_id, dtype=np.int64)

    for i, text in enumerate(texts):
        cleaned = clean_contrastive_text(text)
        ids = tokenizer.encode(
            cleaned,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
        )
        ids = ids[: max_length - 2]
        if not ids:
            ids = [cls_id, sep_id]
        all_ids[i, :len(ids)] = np.asarray(ids, dtype=np.int64)

    input_ids = torch.as_tensor(all_ids, dtype=torch.long)
    attention_mask = (input_ids != pad_id).long()
    return input_ids, attention_mask


def make_loader(
    row_ids,
    input_ids,
    attention_mask,
    targets,
    batch_size,
    shuffle,
    workers=0,
):
    dataset = HGCLDataset(row_ids, input_ids, attention_mask, targets)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        drop_last=False,
    )


def build_model(args, tokenizer):
    return ContrastiveHTCModel(
        model_name=args.model_name,
        tokenizer=tokenizer,
        num_labels=len(NODE_NAMES),
        contrastive_lambda=args.lambda_contrastive,
        threshold=args.threshold,
        tau=args.tau,
    )


def build_optimizer(model, args):
    inner = Adam(model.parameters(), lr=args.lr)
    return ScheduledOptim(
        inner,
        args.lr,
        n_warmup_steps=args.warmup_steps,
    )


def train_epoch(model, loader, optimizer, device, update=1):
    model.train()
    losses, cls_losses, con_losses = [], [], []
    optimizer.zero_grad()
    pending = 0

    for batch_index, (_row_ids, input_ids, attention_mask, targets) in enumerate(loader):
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        output = model(input_ids, attention_mask, hierarchy_targets=targets)
        loss = output["loss"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite HGCLR loss: {loss.item()}")

        (loss / update).backward()
        pending += 1
        if pending == update or batch_index == len(loader) - 1:
            optimizer.step()
            optimizer.zero_grad()
            pending = 0

        losses.append(float(loss.detach().cpu()))
        cls_losses.append(float(output["classification_loss"].cpu()))
        con_losses.append(float(output["contrastive_loss"].cpu()))

    return (
        float(np.mean(losses)),
        float(np.mean(cls_losses)),
        float(np.mean(con_losses)),
    )


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits_all, ids_all = [], []
    for row_ids, input_ids, attention_mask, _targets in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        output = model(input_ids, attention_mask, hierarchy_targets=None)
        logits_all.append(output["logits"].float().cpu().numpy())
        ids_all.append(row_ids.numpy())
    return np.concatenate(ids_all), np.concatenate(logits_all)


def evaluate_loader(model, loader, data, device):
    row_ids, logits = predict(model, loader, device)
    metrics, _probs, _pred = evaluate_leaf_logits(
        logits, data["y_leaf"][row_ids]
    )
    metrics["micro_f1"] = metrics["accuracy"]
    return metrics


def save_upstream_checkpoint(path, model, optimizer, score, best_score, args, epoch):
    torch.save(
        {
            "param": model.state_dict(),
            "optim": optimizer.state_dict(),
            "sche": None,
            "score": float(score),
            "args": vars(args),
            "best_score": float(best_score),
            "epoch": int(epoch),
        },
        path,
    )


def prepare_run(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    split = get_or_create_baseline_split_manifest(
        args.data_path,
        ROOT / "shared" / "baseline_split_original_wos_protocol_test15.csv",
    )
    input_ids, attention_mask = encode_amazon_reviews(
        split["texts"], tokenizer, max_length=args.max_length
    )
    return tokenizer, split, input_ids, attention_mask


def main():
    parser = argparse.ArgumentParser(
        description="Original Contrastive-HTC/HGCLR adapted to AmazonHVV."
    )
    parser.add_argument("--data_path", type=str, default=str(ROOT / "data" / "AmazonHVV.csv"))
    parser.add_argument("--model_name", type=str, default="bert-base-uncased")
    parser.add_argument("--output_dir", type=str, default=str(ROOT / "outputs" / "contrastive_htc"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_epochs", type=int, default=1000)
    parser.add_argument("--early_stop", type=int, default=6)
    parser.add_argument("--warmup_steps", type=int, default=2000)
    parser.add_argument("--update", type=int, default=1)
    parser.add_argument("--lambda_contrastive", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.max_length != 512:
        raise ValueError("The faithful Contrastive-HTC configuration uses max_length=512.")
    if args.batch_size != 12:
        print("[HGCLR] WARNING: batch size differs from the original repository default (12).")
    if args.update < 1:
        raise ValueError("--update must be at least 1.")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    macro_ckpt = out / "checkpoint_best_macro.pt"
    micro_ckpt = out / "checkpoint_best_micro.pt"
    if (macro_ckpt.exists() or micro_ckpt.exists()) and not args.overwrite:
        raise FileExistsError(
            f"HGCLR checkpoint already exists in {out}. Use --overwrite only for an intentional rerun."
        )

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    if device.type == "cuda":
        print("[HGCLR] GPU:", torch.cuda.get_device_name(device))
        print("[HGCLR] GPU memory GiB:", round(torch.cuda.get_device_properties(device).total_memory / 2**30, 2))

    split = get_or_create_baseline_split_manifest(
        args.data_path,
        ROOT / "shared" / "baseline_split_original_wos_protocol_test15.csv",
    )
    print(
        f"[HGCLR] rows={len(split['texts'])} train={len(split['train'])} "
        f"validation={len(split['validation'])} test={len(split['test'])}; "
        f"model_seed={args.seed}; split_shuffle_seed=7; split_random_state=0"
    )
    if args.dry_run:
        print("[HGCLR] Dataset and baseline split checks passed. Tokenizer/model download and training skipped.")
        return

    set_original_hgclr_seed(args.seed)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    input_ids, attention_mask = encode_amazon_reviews(
        split["texts"], tokenizer, max_length=args.max_length
    )
    print(
        f"[HGCLR] Tokenized tensor shape={tuple(input_ids.shape)}; "
        f"active tokens={int(attention_mask.sum())}"
    )

    model = build_model(args, tokenizer).to(device)
    train_loader = make_loader(
        split["train"], input_ids, attention_mask, split["y_hier"],
        args.batch_size, True, workers=args.num_workers,
    )
    val_loader = make_loader(
        split["validation"], input_ids, attention_mask, split["y_hier"],
        args.batch_size, True, workers=args.num_workers,
    )

    optimizer = build_optimizer(model, args)
    best_macro = 0.0
    best_micro = 0.0
    early_stop_count = 0
    history = []
    started = time.time()

    for epoch in range(args.max_epochs):
        epoch_start = time.time()
        loss, cls_loss, con_loss = train_epoch(
            model, train_loader, optimizer, device, update=args.update
        )
        val_metrics = evaluate_loader(model, val_loader, split, device)
        macro_f1 = val_metrics["macro_f1"]
        micro_f1 = val_metrics["micro_f1"]

        row = {
            "epoch": epoch,
            "train_loss": loss,
            "classification_loss": cls_loss,
            "contrastive_loss": con_loss,
            "val_macro_f1": macro_f1,
            "val_micro_f1": micro_f1,
            "val_accuracy": val_metrics["accuracy"],
            "learning_rate": optimizer.lr,
            "seconds": time.time() - epoch_start,
        }
        history.append(row)
        print(
            f"[HGCLR] epoch={epoch:03d} loss={loss:.5f} "
            f"cls={cls_loss:.5f} ntxent={con_loss:.5f} "
            f"val_macro={macro_f1:.5f} val_micro={micro_f1:.5f}"
        )

        early_stop_count += 1
        if macro_f1 > best_macro:
            best_macro = macro_f1
            save_upstream_checkpoint(
                macro_ckpt, model, optimizer, macro_f1, best_macro, args, epoch
            )
            early_stop_count = 0
        if micro_f1 > best_micro:
            best_micro = micro_f1
            save_upstream_checkpoint(
                micro_ckpt, model, optimizer, micro_f1, best_micro, args, epoch
            )
            early_stop_count = 0

        if early_stop_count >= args.early_stop:
            print(f"[HGCLR] early stopping after {args.early_stop} non-improving epochs.")
            break

    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    if not macro_ckpt.exists() and not micro_ckpt.exists():
        raise RuntimeError("HGCLR did not save a validation-selected checkpoint.")

    shutil_manifest = Path(split["manifest_path"])
    import shutil
    shutil.copy2(shutil_manifest, out / "baseline_split_manifest.csv")
    (out / "run_config.json").write_text(
        json.dumps(
            {
                "model": "Original Contrastive-HTC/HGCLR, AmazonHVV dataset adaptation",
                "seed": args.seed,
                "split_protocol": split["metadata"],
                "train_rows": int(len(split["train"])),
                "validation_rows": int(len(split["validation"])),
                "test_rows": int(len(split["test"])),
                "architecture": {
                    "encoder": args.model_name,
                    "graph_encoder": "Graphormer",
                    "graph_layers": 1,
                    "graph_nodes": NODE_NAMES,
                    "label_to_token_cross_attention_heads": 8,
                    "hierarchy_guided_token_selection": "Gumbel-softmax",
                    "second_bert_view": True,
                    "classification_objective": "BCEWithLogitsLoss over 14 hierarchical nodes, both views",
                    "contrastive_objective": "original NT-Xent, temperature 1.0",
                    "contrastive_lambda": args.lambda_contrastive,
                    "gumbel_temperature": args.tau,
                    "token_threshold": args.threshold,
                    "dag_adaptation": "nearest common ancestor shortest paths; virtual root is not an output node",
                },
                "training": {
                    "optimizer": "repository custom Adam + ScheduledOptim",
                    "learning_rate": args.lr,
                    "batch_size": args.batch_size,
                    "max_length": args.max_length,
                    "warmup_steps": args.warmup_steps,
                    "max_epochs": args.max_epochs,
                    "early_stop": args.early_stop,
                    "gradient_accumulation_steps": args.update,
                    "final_refit": False,
                    "checkpoint_selection": "separate best validation Macro-F1 and Micro-F1",
                    "test_evaluated_during_training": False,
                },
                "dataset_sha256": split["dataset_sha256"],
                "best_validation_macro_f1": best_macro,
                "best_validation_micro_f1": best_micro,
                "epochs_completed": len(history),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("[HGCLR] Training completed. Outputs:", out.resolve())
    print("[HGCLR] Best validation macro/micro:", best_macro, best_micro)
    print("[HGCLR] Elapsed hours:", round((time.time() - started) / 3600, 3))
    print("[HGCLR] Run testing separately with: python contrastive_htc/test.py --device cuda")


if __name__ == "__main__":
    main()
