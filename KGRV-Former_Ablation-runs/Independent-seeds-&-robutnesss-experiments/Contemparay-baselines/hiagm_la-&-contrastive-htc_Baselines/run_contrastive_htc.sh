#!/usr/bin/env bash
set -euo pipefail
python prepare_split.py --data_path data/AmazonHVV.csv
python contrastive_htc/train.py \
  --data_path data/AmazonHVV.csv \
  --model_name bert-base-uncased \
  --output_dir outputs/contrastive_htc \
  --device cuda \
  --seed 3 \
  --max_length 512 \
  --batch_size 12 \
  --lr 0.00003 \
  --max_epochs 1000 \
  --early_stop 6 \
  --warmup_steps 2000 \
  --update 1 \
  --lambda_contrastive 1.0 \
  --threshold 0.02 \
  --tau 1.0 \
  --num_workers 0 \
  "$@"
python contrastive_htc/test.py \
  --data_path data/AmazonHVV.csv \
  --model_name bert-base-uncased \
  --output_dir outputs/contrastive_htc \
  --device cuda \
  --seed 3 \
  --max_length 512 \
  --batch_size 12 \
  --lambda_contrastive 1.0 \
  --threshold 0.02 \
  --tau 1.0
