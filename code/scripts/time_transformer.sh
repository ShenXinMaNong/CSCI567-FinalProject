#!/usr/bin/env bash
# Step 7: time one epoch of each Transformer at L = 96 and L = 336 on a GPU
# (Colab / Kaggle / the A100). Produces seconds-per-epoch for the compute estimate.
# Run from the LTSF-Linear repo root with the datasets in ./dataset/.
set -e
LOGDIR=${LOGDIR:-logs/timing}
mkdir -p $LOGDIR
MODELS=${MODELS:-"Autoformer Informer Transformer"}
SEQ_LENS=${SEQ_LENS:-"96 336"}
DATA=${DATA:-"ETTh1"}          # add "electricity" once ETTh1 numbers are in
PRED_LEN=${PRED_LEN:-720}
CKPT=${CKPT:-/workspace/ckpt/}

enc_in () { case $1 in ETTh1|ETTh2|ETTm1|ETTm2) echo 7;; electricity) echo 321;; traffic) echo 862;; weather) echo 21;; esac; }
data_flag () { case $1 in ETTh1|ETTh2|ETTm1|ETTm2) echo $1;; *) echo custom;; esac; }

for d in $DATA; do
for m in $MODELS; do
for L in $SEQ_LENS; do
  log=$LOGDIR/${m}_${d}_${L}_${PRED_LEN}.log
  python -u run_longExp.py --is_training 1 --root_path ./dataset/ --data_path $d.csv \
    --model_id time_${d}_${L}_${PRED_LEN} --model $m --data $(data_flag $d) --features M \
    --seq_len $L --label_len 48 --pred_len $PRED_LEN --e_layers 2 --d_layers 1 --factor 3 \
    --enc_in $(enc_in $d) --dec_in $(enc_in $d) --c_out $(enc_in $d) --des timing \
    --itr 1 --train_epochs 1 --num_workers 2 --checkpoints $CKPT > $log 2>&1 || true
  t=$(grep -oE "cost time: [0-9.]+" $log | head -1 | awk '{print $3}')
  r=$(grep -oE "mse:[0-9.]+" $log | head -1)
  oom=$(grep -q "CUDA out of memory" $log && echo " (CUDA OOM)" || true)
  echo "$m $d L=$L T=$PRED_LEN  seconds/epoch=${t:-FAILED}${oom} ${r}"
done; done; done | tee -a $LOGDIR/summary.txt
