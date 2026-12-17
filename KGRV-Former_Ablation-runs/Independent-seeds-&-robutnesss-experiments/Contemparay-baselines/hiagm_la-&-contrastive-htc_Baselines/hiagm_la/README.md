# Original HiAGM-LA — AmazonHVV dataset adaptation

Upstream: https://github.com/Alibaba-NLP/HiAGM  
Paper: https://aclanthology.org/2020.acl-main.104/

This project preserves the released HiAGM-LA design and training protocol, with a dataset/hierarchy adapter for AmazonHVV.

## Preserved original method

- GloVe 6B 300-dimensional embeddings.
- BiGRU, one layer, 64 hidden units per direction.
- Parallel CNN kernels 2, 3, 4; 100 filters per kernel.
- Top-K max pooling = 1 (the released `gcnla-rcv1-v2.json` setting).
- Hierarchy-GCN with bottom-up/top-down gated message passing.
- Trainable label embeddings and original label-wise soft attention.
- BCEWithLogitsLoss and recursive regularization.
- Adam, learning rate 1e-4, batch 64.
- 200 epochs, early stopping 200, LR patience 5, LR decay 1.00.
- Separate best validation Macro-F1 and Micro-F1 checkpoints.
- Model seed 2019.
- No final refit.

The only hierarchy change is representing the ten AmazonHVV values and four Schwartz higher-order groups as a 14-node DAG. Hedonism has two parent links. The original GCN message-passing equations are retained.

Top-K=1 means the three CNN branch outputs are concatenated and reshaped into one 300-dimensional feature position. The original label attention therefore has a single softmax position. This is retained because Top-K=1 is the released GCNLA configuration; it is not changed to improve the model.

## Data split

The upstream HiAGM WOS script shuffles row indices with NumPy seed 7, then uses `train_test_split(..., random_state=0)` for test and validation. The original WOS test fraction is 0.20. For this comparison, only the first test fraction is changed to 0.15 so the test set contains 1,671 reviews, matching the existing KGRV-Former test-set size.

The final baseline partition is 7,575 train / 1,894 validation / 1,671 test.

## Preprocessing and vocabulary

The upstream HiAGM cleaning/stopword preprocessing is applied to `Base_Reviews`. Vocabulary construction follows the original `Vocab` procedure: pretrained GloVe vocabulary is included, text from all three partitions is counted, minimum frequency is 5, maximum size is 50,000, and `<PADDING>`/`<OOV>` are appended.

## Run

```bash
bash hiagm_la/download_glove.sh resources
python hiagm_la/train.py \
  --data_path data/AmazonHVV.csv \
  --glove_path resources/glove.6B.300d.txt \
  --output_dir outputs/original_hiagm_la \
  --device cuda \
  --seed 2019 \
  --top_k 1
```

Training evaluates train and validation each epoch. At completion, the original best Macro-F1 and best Micro-F1 checkpoints are each evaluated on the held-out test set.
