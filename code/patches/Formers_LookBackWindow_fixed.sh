#!/usr/bin/env bash
# Fixed version of scripts/EXP-LookBackWindow/Formers_LookBackWindow.sh.
# Differences from upstream: --seq_len uses the loop variable, model_id carries
# the real L, no 1–3-epoch caps (early stopping decides), seed is a parameter.
# Run from the LTSF-Linear repo root:  bash ../patches/Formers_LookBackWindow_fixed.sh
set -e
mkdir -p logs/LookBackWindow

SEED=${SEED:-2021}
MODELS=${MODELS:-"Autoformer Informer Transformer"}
SEQ_LENS=${SEQ_LENS:-"96 192 336 720"}
PRED_LENS=${PRED_LENS:-"720"}
EPOCHS=${EPOCHS:-20}
PATIENCE=${PATIENCE:-3}
LR=${LR:-0.0001}
CKPT=${CKPT:-/workspace/ckpt/}   # outside the synced project dir, so pull-results skips checkpoints
NW=${NW:-4}                     # a100-10 has 8 vCPUs

run () {  # data_path data_name enc_in
  local data_path=$1 data_name=$2 enc_in=$3
  for model_name in $MODELS; do
  for pred_len in $PRED_LENS; do
  for seq_len in $SEQ_LENS; do
    python -u run_longExp.py \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path $data_path \
      --model_id ${data_name}_${seq_len}_${pred_len}_s${SEED} \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --label_len 48 \
      --pred_len $pred_len \
      --e_layers 2 \
      --d_layers 1 \
      --factor 3 \
      --enc_in $enc_in \
      --dec_in $enc_in \
      --c_out $enc_in \
      --des Exp \
      --itr 1 \
      --checkpoints $CKPT \
      --num_workers $NW \
      --train_epochs $EPOCHS \
      --patience $PATIENCE \
      --learning_rate $LR \
      --seed $SEED \
      >logs/LookBackWindow/${model_name}_${data_name}_${seq_len}_${pred_len}_s${SEED}.log
  done; done; done
}

# dataset, --data flag, number of channels
run ETTh1.csv        ETTh1   7
run electricity.csv  custom  321
# run traffic.csv    custom  862     # heaviest; only after timing
# run weather.csv    custom  21
