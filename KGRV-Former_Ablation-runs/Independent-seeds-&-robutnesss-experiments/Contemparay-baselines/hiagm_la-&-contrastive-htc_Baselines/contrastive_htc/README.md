# Contrastive-HTC / HGCLR — AmazonHVV dataset adaptation

Upstream: https://github.com/wzh9969/contrastive-htc  
Paper: https://aclanthology.org/2022.acl-long.491/

This project ports the original repository's GRAPHORMER path to a current Hugging Face BERT API and adapts the hierarchy/data interface to AmazonHVV.

## Preserved original method

- BERT-base-uncased.
- One Graphormer layer.
- BERT's 12-head Graphormer self-attention.
- Original 8-head final label-to-token cross-attention.
- Hierarchy-guided Gumbel-softmax token selection.
- Second BERT view using the selected token embedding mask.
- Two-view classification loss and original NT-Xent objective.
- Original custom Adam + ScheduledOptim.
- Learning rate 3e-5; warmup 2,000 steps.
- Batch size 12; max token length 512.
- Contrastive coefficient 1.0; Gumbel temperature 1.0; threshold 0.02.
- NT-Xent temperature 1.0.
- Maximum 1,000 epochs; early stopping 6.
- Separate best validation Macro-F1 and Micro-F1 checkpoints.
- Model seed 3.
- No final refit.

The original repository's label outputs include hierarchical parent and leaf labels. The AmazonHVV adapter retains 14 hierarchical targets (four parents plus ten leaf values), with a single positive leaf per review. Final predictions are argmax over the ten leaf logits.

The original WOS cleaner is retained: it splits common contractions, collapses whitespace and lowercases, but does not remove stopwords or strip punctuation. The original repository assumes a tree. The Schwartz hierarchy is a DAG because hedonism has two parents. Its Graphormer path bias is adapted using deterministic shortest paths to the nearest common ancestor. The virtual root connects the four higher-order groups but is not a label/output node.

The original custom BERT uses an `embedding_weight` argument to mask raw word embeddings before adding position/type embeddings. This port uses `inputs_embeds=raw_word_embeddings * token_mask` with the standard Hugging Face BERT API, preserving that functional order.

## Data split

The original Contrastive-HTC WOS script uses NumPy seed 7 to shuffle row IDs, then `train_test_split(..., random_state=0)` for test and validation. The original test fraction is 0.20. For this comparison, only the first test fraction is changed to 0.15 to match the 1,671-row KGRV-Former test-set size.

The final baseline partition is 7,575 train / 1,894 validation / 1,671 test. It is unstratified and does not use the KGRV-Former row IDs.

## Run

```bash
python contrastive_htc/train.py \
  --data_path data/AmazonHVV.csv \
  --model_name bert-base-uncased \
  --output_dir outputs/contrastive_htc \
  --device cuda \
  --seed 3 \
  --max_length 512
```

Then evaluate the separately saved validation-selected checkpoints:

```bash
python contrastive_htc/test.py \
  --data_path data/AmazonHVV.csv \
  --model_name bert-base-uncased \
  --output_dir outputs/contrastive_htc \
  --device cuda \
  --seed 3 \
  --max_length 512
```

`run_contrastive_htc.sh` executes both steps.
