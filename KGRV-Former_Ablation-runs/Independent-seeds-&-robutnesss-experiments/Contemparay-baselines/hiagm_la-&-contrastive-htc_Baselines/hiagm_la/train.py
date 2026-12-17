from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data_utils import (
    get_or_create_baseline_split_manifest,
    CLASS_NAMES,
    NODE_NAMES,
)
from common.metrics import evaluate_leaf_logits, save_evaluation
from hiagm_la.model import (
    OriginalHiAGMLAModel,
    build_adjacency,
    recursive_regularization,
)
from hiagm_la.text_preprocess import tokenize_hiagm


def set_original_hiagm_seed(seed: int = 2019):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


class HiAGMDataset(Dataset):
    def __init__(self, row_ids, token_ids, targets, max_length):
        self.row_ids = np.asarray(row_ids, dtype=np.int64)
        self.token_ids = token_ids
        self.targets = targets
        self.max_length = int(max_length)

    def __len__(self):
        return len(self.row_ids)

    def __getitem__(self, item):
        rid = int(self.row_ids[item])
        ids = self.token_ids[rid][:self.max_length]
        if not ids:
            ids = [1]
        return rid, ids, self.targets[rid]


def collate_hiagm(batch, max_length, pad_idx):
    row_ids, seqs, targets = zip(*batch)
    lengths = torch.tensor(
        [min(len(s), max_length) for s in seqs], dtype=torch.long
    )
    x = torch.full(
        (len(seqs), max_length), int(pad_idx), dtype=torch.long
    )
    for i, seq in enumerate(seqs):
        seq = seq[:max_length]
        x[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
    y = torch.tensor(np.stack(targets), dtype=torch.float32)
    return torch.tensor(row_ids, dtype=torch.long), x, lengths, y


def build_vocab_and_glove(
    texts,
    glove_path,
    output_dir,
    min_freq=5,
    max_vocab=50000,
    dim=300,
):
  
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = output_dir / "vocabulary.json"
    matrix_path = output_dir / "glove_embedding_matrix.npy"
    glove_path = Path(glove_path)
    if not glove_path.exists():
        raise FileNotFoundError(
            f"GloVe file not found: {glove_path}\n"
            "Download it with: bash hiagm_la/download_glove.sh resources"
        )

    tokenized = [tokenize_hiagm(text) for text in texts]
    counter = Counter()

    print("[HiAGM] Scanning pretrained GloVe vocabulary...")
    with open(glove_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) == 2:
                continue
            if len(parts) == dim + 1:
                counter[parts[0]] += min_freq + 1

    print("[HiAGM] Counting tokens across train/validation/test text...")
    for tokens in tokenized:
        counter.update(tokens)

    eligible = Counter({
        token: frequency
        for token, frequency in counter.items()
        if frequency >= min_freq and token not in {"<PADDING>", "<OOV>"}
    })
    selected = eligible.most_common(max_vocab)

    vocab = {token: idx for idx, (token, _freq) in enumerate(selected)}
    pad_idx = len(vocab)
    oov_idx = pad_idx + 1
    vocab["<PADDING>"] = pad_idx
    vocab["<OOV>"] = oov_idx

    _embedding_init_rng_compat = nn.Embedding(
        len(vocab), dim, padding_idx=pad_idx
    )
    del _embedding_init_rng_compat
    embedding_matrix = torch.empty((len(vocab), dim), dtype=torch.float32)
    nn.init.uniform_(embedding_matrix, -0.25, 0.25)
    embedding_matrix[pad_idx].zero_()

    wanted = set(vocab.keys())
    found = 0
    print(f"[HiAGM] Loading GloVe vectors for {len(vocab)-2:,} vocabulary items...")
    with open(glove_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) != dim + 1:
                continue
            word = parts[0]
            idx = vocab.get(word)
            if idx is None or word not in wanted:
                continue
            try:
                vector = np.asarray(parts[1:], dtype=np.float32)
            except ValueError:
                continue
            if vector.shape == (dim,):
                embedding_matrix[idx] = torch.from_numpy(vector)
                found += 1

    embedding_matrix[pad_idx].zero_()
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    np.save(matrix_path, embedding_matrix.cpu().numpy())
    token_ids = [
        [vocab.get(token, oov_idx) for token in tokens] or [oov_idx]
        for tokens in tokenized
    ]
    print(
        f"[HiAGM] Vocabulary={len(vocab):,} (including two special tokens); "
        f"GloVe coverage={found:,}/{len(vocab)-2:,}"
    )
    return vocab, embedding_matrix, token_ids, pad_idx, oov_idx


def make_loader(
    row_ids,
    token_ids,
    targets,
    max_length,
    pad_idx,
    batch_size,
    shuffle,
    workers=10,
):
    dataset = HiAGMDataset(row_ids, token_ids, targets, max_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=lambda batch: collate_hiagm(batch, max_length, pad_idx),
        drop_last=False,
    )


def run_train_epoch(model, loader, optimizer, criterion, device, penalty):
    model.train()
    losses = []
    for _row_ids, x, lengths, targets in loader:
        x = x.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits = model(x, lengths)
        loss = criterion(logits, targets) + recursive_regularization(
            model.hiagm.linear.weight, penalty=penalty
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite HiAGM loss: {loss.item()}")
        loss.backward()

        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits_all, ids_all = [], []
    for row_ids, x, lengths, _targets in loader:
        x = x.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)
        logits = model(x, lengths)
        logits_all.append(logits.detach().cpu().numpy())
        ids_all.append(row_ids.numpy())
    return np.concatenate(ids_all), np.concatenate(logits_all)


def evaluate_loader(model, loader, data, device):
    row_ids, logits = predict(model, loader, device)
    metrics, _probs, _pred = evaluate_leaf_logits(
        logits, data["y_leaf"][row_ids]
    )

    metrics["micro_f1"] = metrics["accuracy"]
    return metrics


def save_upstream_style_checkpoint(path, epoch, model, optimizer, best_performance, config):
    torch.save(
        {
            "epoch": int(epoch),
            "model_type": "HiAGM-LA",
            "state_dict": model.state_dict(),
            "best_performance": list(best_performance),
            "optimizer": optimizer.state_dict(),
            "config": dict(config),
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Original HiAGM-LA adapted to AmazonHVV single-dominant-value classification."
    )
    parser.add_argument("--data_path", type=str, default=str(ROOT / "data" / "AmazonHVV.csv"))
    parser.add_argument("--glove_path", type=str, default=str(ROOT / "resources" / "glove.6B.300d.txt"))
    parser.add_argument("--output_dir", type=str, default=str(ROOT / "outputs" / "original_hiagm_la"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=2019)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--min_freq", type=int, default=5)
    parser.add_argument("--max_vocab", type=int, default=50000)
    parser.add_argument("--top_k", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_epochs", type=int, default=200)
    parser.add_argument("--early_stopping", type=int, default=200)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--lr_decay", type=float, default=1.0)
    parser.add_argument("--recursive_penalty", type=float, default=1e-6)
    parser.add_argument("--num_workers", type=int, default=10)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.top_k != 1:
        raise ValueError("This reproduction is locked to the original HiAGM-LA Top-K=1 configuration.")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    macro_ckpt = out / "best_macro_HiAGM-LA.pt"
    micro_ckpt = out / "best_micro_HiAGM-LA.pt"
    if (macro_ckpt.exists() or micro_ckpt.exists()) and not args.overwrite:
        raise FileExistsError(
            f"HiAGM checkpoint already exists in {out}. Use --overwrite only for an intentional rerun."
        )

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    if device.type == "cuda":
        print("[HiAGM] GPU:", torch.cuda.get_device_name(device))

    split = get_or_create_baseline_split_manifest(
        args.data_path,
        ROOT / "shared" / "baseline_split_original_wos_protocol_test15.csv",
    )
    print(
        f"[HiAGM] rows={len(split['texts'])} train={len(split['train'])} "
        f"validation={len(split['validation'])} test={len(split['test'])}; "
        f"model_seed={args.seed}; split_shuffle_seed=7; split_random_state=0"
    )
    if args.dry_run:
        if not Path(args.glove_path).exists():
            print(f"[HiAGM] GloVe file missing: {args.glove_path}")
            print("Download it with: bash hiagm_la/download_glove.sh resources")
        else:
            print("[HiAGM] Dataset, baseline split and GloVe path checks passed. No training started.")
        return

    set_original_hiagm_seed(args.seed)
    vocab, embedding_matrix, token_ids, pad_idx, oov_idx = build_vocab_and_glove(
        split["texts"],
        args.glove_path,
        out / "artifacts",
        min_freq=args.min_freq,
        max_vocab=args.max_vocab,
        dim=300,
    )
    in_matrix, out_matrix = build_adjacency()
    model = OriginalHiAGMLAModel(
        embedding_matrix, in_matrix, out_matrix, pad_idx=pad_idx, top_k=args.top_k
    ).to(device)

    train_loader = make_loader(
        split["train"], token_ids, split["y_hier"], args.max_length, pad_idx,
        args.batch_size, True, workers=args.num_workers,
    )
    train_eval_loader = make_loader(
        split["train"], token_ids, split["y_hier"], args.max_length, pad_idx,
        args.eval_batch_size, True, workers=args.num_workers,
    )
    val_loader = make_loader(
        split["validation"], token_ids, split["y_hier"], args.max_length, pad_idx,
        args.eval_batch_size, True, workers=args.num_workers,
    )
    test_loader = make_loader(
        split["test"], token_ids, split["y_hier"], args.max_length, pad_idx,
        args.eval_batch_size, True, workers=args.num_workers,
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_micro = 0.0
    best_macro = 0.0
    best_performance = [best_micro, best_macro]
    wait = 0
    history = []
    start_time = time.time()

    for epoch in range(args.max_epochs):
        epoch_start = time.time()
        train_loss = run_train_epoch(
            model, train_loader, optimizer, criterion, device, args.recursive_penalty
        )
        train_metrics = evaluate_loader(model, train_eval_loader, split, device)
        val_metrics = evaluate_loader(model, val_loader, split, device)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_macro_f1": train_metrics["macro_f1"],
            "train_micro_f1": train_metrics["micro_f1"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_micro_f1": val_metrics["micro_f1"],
            "val_accuracy": val_metrics["accuracy"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - epoch_start,
        }
        history.append(row)
        print(
            f"[HiAGM] epoch={epoch:03d} loss={train_loss:.5f} "
            f"train_macro={row['train_macro_f1']:.5f} "
            f"val_macro={row['val_macro_f1']:.5f} "
            f"val_micro={row['val_micro_f1']:.5f}"
        )

        if not (val_metrics["micro_f1"] >= best_micro or val_metrics["macro_f1"] >= best_macro):
            wait += 1
            if wait % args.lr_patience == 0:
                for group in optimizer.param_groups:
                    group["lr"] = args.lr * args.lr_decay
            if wait == args.early_stopping:
                print(f"[HiAGM] early stopping after {wait} non-improving epochs.")
                break

        if val_metrics["micro_f1"] > best_micro:
            wait = 0
            best_micro = val_metrics["micro_f1"]
            best_performance = [best_micro, best_macro]
            save_upstream_style_checkpoint(
                micro_ckpt, epoch, model, optimizer, best_performance, vars(args)
            )

        if val_metrics["macro_f1"] > best_macro:
            wait = 0
            best_macro = val_metrics["macro_f1"]
            best_performance = [best_micro, best_macro]
            save_upstream_style_checkpoint(
                macro_ckpt, epoch, model, optimizer, best_performance, vars(args)
            )

        if epoch % 10 == 1:
            torch.save(
                {
                    "epoch": int(epoch),
                    "model_type": "HiAGM-LA",
                    "state_dict": model.state_dict(),
                    "best_performance": list(best_performance),
                    "optimizer": optimizer.state_dict(),
                    "config": vars(args),
                },
                out / f"HiAGM-LA_epoch_{epoch}.pt",
            )

    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    if not macro_ckpt.exists() and not micro_ckpt.exists():
        raise RuntimeError("HiAGM did not save a validation-selected checkpoint.")

    test_results = {}
    for name, ckpt_path in (("best_macro", macro_ckpt), ("best_micro", micro_ckpt)):
        if not ckpt_path.exists():
            continue
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        row_ids, logits = predict(model, test_loader, device)
        metrics = save_evaluation(
            out, f"hiagm_la_{name}", row_ids, split["y_leaf"][row_ids], logits
        )
        test_results[name] = {
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "validation_best_performance": checkpoint["best_performance"],
            "test_metrics": metrics,
        }

    shutil.copy2(split["manifest_path"], out / "baseline_split_manifest.csv")
    (out / "run_config.json").write_text(
        json.dumps(
            {
                "model": "Original HiAGM-LA, AmazonHVV dataset adaptation",
                "seed": args.seed,
                "split_protocol": split["metadata"],
                "train_rows": int(len(split["train"])),
                "validation_rows": int(len(split["validation"])),
                "test_rows": int(len(split["test"])),
                "architecture": {
                    "word_embeddings": "GloVe 6B 300d",
                    "vocabulary_min_frequency": args.min_freq,
                    "vocabulary_max_size": args.max_vocab,
                    "vocabulary_corpus": "train + validation + test + pretrained GloVe vocabulary, as upstream Vocab",
                    "bigru_hidden_per_direction": 64,
                    "cnn_kernels": [2, 3, 4],
                    "cnn_filters_per_kernel": 100,
                    "top_k": 1,
                    "hierarchy_nodes": NODE_NAMES,
                    "hierarchy_edges": "Schwartz DAG; hedonism has two parents",
                    "classification_objective": "BCEWithLogitsLoss over 14 hierarchical nodes",
                    "final_prediction": "argmax over the ten leaf logits",
                    "recursive_regularization": args.recursive_penalty,
                },
                "training": {
                    "optimizer": "torch.optim.Adam (upstream)",
                    "learning_rate": args.lr,
                    "batch_size": args.batch_size,
                    "evaluation_batch_size": args.eval_batch_size,
                    "max_epochs": args.max_epochs,
                    "early_stopping": args.early_stopping,
                    "lr_patience": args.lr_patience,
                    "lr_decay": args.lr_decay,
                    "final_refit": False,
                    "checkpoint_selection": "separate best validation Macro-F1 and Micro-F1",
                },
                "test_results": test_results,
                "dataset_sha256": split["dataset_sha256"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("[HiAGM] Completed. Outputs:", out.resolve())
    print("[HiAGM] Test results:", json.dumps(test_results, indent=2))
    print("[HiAGM] Total training/evaluation time (hours):", round((time.time() - start_time) / 3600, 3))


if __name__ == "__main__":
    main()
