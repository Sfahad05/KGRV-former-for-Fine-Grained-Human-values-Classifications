from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common.data_utils import (
    get_or_create_baseline_split_manifest,
    build_hierarchical_targets,
    NODE_NAMES,
)
from hiagm_la.model import OriginalHiAGMLAModel, build_adjacency
from contrastive_htc.model import (
    HGCLRGraphEncoder,
    NTXentLoss,
    build_graphormer_bias_tensors,
)
from contrastive_htc.text_preprocess import clean_contrastive_text
from hiagm_la.text_preprocess import tokenize_hiagm


class DummyTokenizer:
    def __call__(self, texts, **kwargs):
        n = len(texts)
        ids = torch.ones((n, 6), dtype=torch.long)
        mask = torch.ones((n, 6), dtype=torch.long)
        ids[:, 1] = torch.arange(1, n + 1)
        return {"input_ids": ids, "attention_mask": mask}


def main():
    data_path = ROOT / "data" / "AmazonHVV.csv"
    split = get_or_create_baseline_split_manifest(
        data_path,
        ROOT / "shared" / "baseline_split_original_wos_protocol_test15.csv",
    )
    assert (len(split["train"]), len(split["validation"]), len(split["test"])) == (
        7575, 1894, 1671
    )
    assert split["y_hier"].shape == (11140, 14)

   
    contrastive_clean = clean_contrastive_text("I don't like this app, it crashes!")
    assert "i" in contrastive_clean and "," in contrastive_clean and "!" in contrastive_clean
    hiagm_tokens = tokenize_hiagm("I don't like this app, it crashes!")
    assert "i" not in hiagm_tokens and "," not in hiagm_tokens

   
    hedonism_idx = split["labels"].tolist().index("hedonism")
    assert split["y_hier"][hedonism_idx, 0] == 1.0
    assert split["y_hier"][hedonism_idx, 1] == 1.0
    assert split["y_hier"][hedonism_idx, 6] == 1.0

   
    fake_embedding = np.random.default_rng(2019).uniform(
        -0.1, 0.1, (128, 300)
    ).astype(np.float32)
    pad_idx = 127
    fake_embedding[pad_idx] = 0.0
    in_matrix, out_matrix = build_adjacency()
    hiagm = OriginalHiAGMLAModel(
        fake_embedding, in_matrix, out_matrix, pad_idx=pad_idx, top_k=1
    )
    token_ids = torch.randint(1, 127, (2, 48))
    lengths = torch.tensor([48, 37])
    logits = hiagm(token_ids, lengths)
    assert logits.shape == (2, 14)
    logits.sum().backward()


    dist, paths = build_graphormer_bias_tensors(14)
    assert dist.shape == (14, 14)
    assert paths.shape[:2] == (14, 14)
 
    assert int(dist[4, 6]) == 2
    assert int(paths[4, 6, 0]) == 5
    assert int(paths[4, 6, 1]) == 7

    cfg = SimpleNamespace(
        hidden_size=768,
        num_attention_heads=12,
        attention_probs_dropout_prob=0.1,
        hidden_dropout_prob=0.1,
        layer_norm_eps=1e-12,
    )
    tokenizer = DummyTokenizer()
    graph_encoder = HGCLRGraphEncoder(cfg, tokenizer)
    word_embedding = nn.Embedding(200, 768)
    raw_words = word_embedding(torch.randint(0, 200, (2, 32)))
    label_embeddings = word_embedding(graph_encoder.label_input_ids)
    attention_mask = torch.ones((2, 32), dtype=torch.long)
    attention_mask[:, 28:] = 0
    y = torch.zeros((2, 14), dtype=torch.float32)
    y[0, 0] = 1.0
    y[0, 4] = 1.0
    y[1, 0] = 1.0
    y[1, 1] = 1.0
    y[1, 6] = 1.0
    mask = graph_encoder(raw_words, attention_mask, y, label_embeddings)
    assert mask.shape == (2, 32)
    assert graph_encoder.token_attention.num_heads == 8
    assert graph_encoder.node_id_embedding.num_embeddings == 15

    ntxent = NTXentLoss(768, temperature=1.0)
    loss = ntxent(torch.randn(4, 768, requires_grad=True))
    assert torch.isfinite(loss)

    print("SMOKE TEST PASSED")
    print("Baseline WOS-style split: 7,575 train / 1,894 validation / 1,671 test")
    print("Test size matches existing KGRV-Former test count; row IDs remain baseline-specific.")
    print("HiAGM-LA Top-K=1 output: [2,14]")
    print("HGCLR Graphormer: 14 hierarchy nodes; cross-attention heads=8")
    print("HiAGM and HGCLR use their distinct upstream text preprocessors.")
    print("Hedonism activates both parent nodes.")
    print("NT-Xent: finite scalar")


if __name__ == "__main__":
    main()
