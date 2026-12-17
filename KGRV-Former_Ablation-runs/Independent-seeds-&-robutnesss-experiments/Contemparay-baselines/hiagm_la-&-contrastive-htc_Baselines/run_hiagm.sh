#!/usr/bin/env bash
set -euo pipefail
python prepare_split.py --data_path data/AmazonHVV.csv
python hiagm_la/train.py \
  --data_path data/AmazonHVV.csv \
  --glove_path resources/glove.6B.300d.txt \
  --output_dir outputs/original_hiagm_la \
  --device cuda \
  --seed 2019 \
  --max_length 256 \
  --min_freq 5 \
  --max_vocab 50000 \
  --top_k 1 \
  --batch_size 64 \
  --eval_batch_size 512 \
  --lr 0.0001 \
  --max_epochs 200 \
  --early_stopping 200 \
  --lr_patience 5 \
  --lr_decay 1.0 \
  --recursive_penalty 0.000001 \
  --num_workers 10 \
  "$@"
