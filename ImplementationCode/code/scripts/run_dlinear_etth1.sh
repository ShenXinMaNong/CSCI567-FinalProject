#!/usr/bin/env bash
# Step 6: reproduce DLinear on ETTh1 (Table 2, L = 336). CPU is enough.
# Usage (from ImplementationCode/code): bash scripts/run_dlinear_etth1.sh [head|paper]
#   head  = current models/DLinear.py (default init)
#   paper = paper-era DLinear.py (commit 9d933a8, weights init to 1/L), see issue #39
set -e
cd "$(dirname "$0")/../LTSF-Linear"
VARIANT=${1:-head}
OUT=../../result/dlinear_reproduction
mkdir -p logs "$OUT"

if [ "$VARIANT" = paper ]; then
  cp models/DLinear.py models/DLinear_head_backup.py
  cp ../patches/DLinear_paper_version.py models/DLinear.py
fi

for T in 96 192 336 720; do
  log=logs/DLinear_ETTh1_336_${T}_${VARIANT}.log
  ../.venv/bin/python -u run_longExp.py --is_training 1 --root_path ../dataset/ \
    --data_path ETTh1.csv --model_id ETTh1_336_${T}_${VARIANT} --model DLinear --data ETTh1 \
    --features M --seq_len 336 --pred_len $T --enc_in 7 --des Exp --itr 1 \
    --batch_size 32 --learning_rate 0.005 --num_workers 0 > $log 2>&1
  echo "T=$T  $(grep -oE 'mse:[0-9.]+, mae:[0-9.]+' $log)"
done | tee "$OUT/dlinear_etth1_${VARIANT}.txt"

if [ "$VARIANT" = paper ]; then
  mv models/DLinear_head_backup.py models/DLinear.py
fi
