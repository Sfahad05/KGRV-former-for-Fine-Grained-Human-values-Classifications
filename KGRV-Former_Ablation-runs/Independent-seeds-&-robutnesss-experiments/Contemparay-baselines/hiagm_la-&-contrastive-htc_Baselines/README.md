# AmazonHVV comparison baselines 

This package contains two independent implementations for the KGRV-Former comparison study:

1. **Original HiAGM-LA** — Alibaba-NLP/HiAGM.
2. **Contrastive-HTC / HGCLR** — wzh9969/contrastive-htc.

The purpose is to reproduce the authors' original architectures and training methodologies with only the changes required for the AmazonHVV dataset and its ten dominant human-value labels.

## 1. Dataset and test-set size

Dataset: `data/AmazonHVV.csv`

- 11,140 original reviews.
- Text: `Base_Reviews`.
- Label: `category`.
- Ten leaf human-value classes.
- No deduplication.
- The duplicate-audited dataset is not used.

The existing KGRV-Former experiment has 1,671 held-out reviews. This package therefore uses a 1,671-row held-out test set for both baselines.

### Baseline-specific split procedure

Both upstream repositories use the same WOS split-generation sequence:

1. NumPy seed 7 and shuffle the row indices.
2. `train_test_split(..., random_state=0)`.
3. Split the remaining training pool into train/validation using `random_state=0`.
4. No stratification.

The original WOS scripts use `test_size=0.20`. To match the existing KGRV-Former test-set **size**, this package changes only that first fraction to `0.15`. The second split remains 20% of the remaining training pool.

| Partition | Reviews |
|---|---:|
| Training | 7,575 |
| Validation | 1,894 |
| Held-out test | 1,671 |
| **Total** | **11,140** |

The manifest is generated once at:

`shared/baseline_split_original_wos_protocol_test15.csv`

The old seed-42 KGRV-Former manifest is retained only as a reference under `shared/reference/`.

Prepare/check the split:

```bash
python prepare_split.py --data_path data/AmazonHVV.csv
```

## 2. Ten leaf labels and 14 hierarchy nodes

Leaf class order:

1. self-direction
2. conformity
3. hedonism
4. benevolence
5. stimulation
6. security
7. achievement
8. power
9. universalism
10. tradition

Four higher-order nodes are used as hierarchical supervision:

- Openness to change
- Self-enhancement
- Conservation
- Self-transcendence

Each sample has one positive leaf. Its parent node(s) are also positive hierarchical targets. Hedonism activates both parent nodes because it lies at the boundary of Openness to change and Self-enhancement. The two graph-edge priors for hedonism remain 0.5/0.5; its binary hierarchical targets are 1.0 for both parents.

Both baseline classifiers retain 14 hierarchical logits and their original BCE-based hierarchical objective. Final reported predictions are single-label argmax over the ten leaf logits only.

The 14-node DAG is a dataset-specific hierarchy adapter. It does not add a KGRV-Former component.

## 3. Baseline 1 — Original HiAGM-LA

Architecture:

GloVe 6B 300d + BiGRU + parallel CNN kernels (2, 3, 4) + Hierarchy-GCN + HiAGM-LA label-wise attention.

The implementation follows the released `gcnla-rcv1-v2.json` HiAGM-LA configuration and the upstream training code:

- GloVe 300d.
- One-layer BiGRU, hidden size 64 per direction.
- CNN kernels 2/3/4, 100 filters each.
- Top-K = 1 (the released GCNLA configuration).
- Adam, learning rate 1e-4.
- Batch size 64; evaluation batch size 512.
- Maximum 200 epochs.
- BCEWithLogitsLoss + recursive regularization (1e-6).
- LR patience 5, decay 1.00.
- Early stopping 200.
- Model seed 2019.
- Separate best validation Macro-F1 and Micro-F1 checkpoints.
- Original train/validation/test workflow; no final refit.

**Top-K=1 consequence:** Following the released configuration, the concatenated CNN output is reshaped to one 300-dimensional position. Consequently, the label-wise attention softmax has one position. This behavior is retained rather than changing Top-K to improve the attention mechanism.

The upstream `Vocab` implementation uses minimum frequency 5, maximum vocabulary size 50,000, the pretrained GloVe vocabulary, and text from train/validation/test to construct its vocabulary. This package retains that construction procedure.

### GloVe download

```bash
bash hiagm_la/download_glove.sh resources
```

### Dry check

```bash
python hiagm_la/train.py \
  --data_path data/AmazonHVV.csv \
  --glove_path resources/glove.6B.300d.txt \
  --output_dir outputs/original_hiagm_la \
  --device cuda \
  --dry_run
```

### Training

```bash
bash run_hiagm.sh
```

The script evaluates the validation-selected best Macro-F1 and best Micro-F1 checkpoints on the 1,671-row test set after training.

## 4. Baseline 2 — Contrastive-HTC / HGCLR

Architecture:

BERT-base-uncased + hierarchy-aware Graphormer + label-to-token cross-attention + Gumbel-softmax hierarchy-guided token selection + second BERT view + NT-Xent.

Original repository settings retained:

- BERT-base-uncased.
- Graphormer with one layer.
- Graphormer self-attention uses BERT's 12 heads.
- Final label-to-token cross-attention uses 8 heads.
- Maximum sequence length 512.
- Batch size 12.
- Original custom Adam + ScheduledOptim.
- Learning rate 3e-5.
- Warmup 2,000 steps, then constant learning rate.
- Maximum 1,000 epochs.
- Early stopping after 6 non-improving epochs.
- Contrastive coefficient 1.0.
- Gumbel temperature 1.0.
- Token threshold 0.02.
- NT-Xent temperature 1.0.
- Model seed 3.
- Separate best validation Macro-F1 and Micro-F1 checkpoints.
- No final refit.

The original repository uses Fairseq indexed datasets and a custom BERT implementation with an `embedding_weight` argument. This package uses an in-memory dataset adapter and a current Hugging Face BERT API. Its WOS text cleaner (contraction splitting, whitespace normalization and lowercase, without stopword removal or punctuation stripping) is retained. The second-view mask is applied to the raw word embeddings before BERT adds token-type/position embeddings, LayerNorm and dropout, matching the purpose of the upstream `embedding_weight` path. The Graphormer path encoding is adapted from the original tree to the Schwartz DAG by using deterministic nearest-common-ancestor shortest paths.

### Dry check

```bash
python contrastive_htc/train.py \
  --data_path data/AmazonHVV.csv \
  --model_name bert-base-uncased \
  --output_dir outputs/contrastive_htc \
  --device cuda \
  --dry_run
```

### Training and testing

```bash
bash run_contrastive_htc.sh
```

The script trains using train/validation only, saves the original best-Macro-F1 and best-Micro-F1 checkpoint types, and then runs the separate test script. The test set is not used for checkpoint selection.

If you want to run the test step separately:

```bash
python contrastive_htc/test.py \
  --data_path data/AmazonHVV.csv \
  --model_name bert-base-uncased \
  --output_dir outputs/contrastive_htc \
  --device cuda \
  --seed 3 \
  --max_length 512
```

## 5. AutoDL RTX 4090 environment

The requirements files deliberately do not pin or reinstall PyTorch. Keep the CUDA-enabled PyTorch build already provided by AutoDL.

```bash
nvidia-smi
python check_environment.py
python -m pip install -r hiagm_la/requirements.txt
python -m pip install -r contrastive_htc/requirements.txt
```

The default Contrastive-HTC batch size and maximum sequence length follow the original repository (12 and 512). If the GPU cannot fit this configuration, any batch-size/sequence-length change must be documented as a hardware-driven deviation rather than silently treated as the original setup.

## 6. Outputs

HiAGM-LA:

`outputs/original_hiagm_la/`

- `best_macro_HiAGM-LA.pt`
- `best_micro_HiAGM-LA.pt`
- `training_history.csv`
- `hiagm_la_best_macro_metrics.json`
- `hiagm_la_best_micro_metrics.json`
- corresponding predictions, classification reports and confusion matrices
- `run_config.json`
- baseline split manifest and vocabulary/embedding artifacts

Contrastive-HTC:

`outputs/contrastive_htc/`

- `checkpoint_best_macro.pt`
- `checkpoint_best_micro.pt`
- `training_history.csv`
- `contrastive_htc_best_macro_metrics.json`
- `contrastive_htc_best_micro_metrics.json`
- corresponding predictions, classification reports and confusion matrices
- `run_config.json`
- `test_results.json`
- baseline split manifest

Primary reported metric: ten-class macro-F1. Also report accuracy, macro-precision, macro-recall, weighted-F1 and per-class metrics.

## 7. Source repositories and papers

- HiAGM repository: https://github.com/Alibaba-NLP/HiAGM
- HiAGM paper: https://aclanthology.org/2020.acl-main.104/
- Contrastive-HTC repository: https://github.com/wzh9969/contrastive-htc
- HGCLR paper: https://aclanthology.org/2022.acl-long.491/

See `SOURCE_AUDIT_AND_ADAPTATIONS.md` for the audit of the previous ZIP, exact changes made, and remaining compatibility qualifications. See `VERIFICATION_REPORT.md` for the checks that passed and the checks that still require the AutoDL RTX 4090 environment.
