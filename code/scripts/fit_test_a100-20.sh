#!/usr/bin/env bash
# Fit + speed test on a100-20 (g3.large, 20 GB), batch 32, T=720, 1 epoch each.
#   fit:   the configs that hit CUDA OOM on a100-10
#   speed: Transformer elec L=96 (279 s/epoch on a100-10), Informer ETTh1 L=96 (27 s)
# Logs go to logs/timing_a100-20/ so the a100-10 logs in logs/timing/ stay intact.
# Run on the instance: bash /workspace/FinalProject/code/scripts/fit_test_a100-20.sh
source /workspace/env.sh
cd "$(dirname "$0")/../LTSF-Linear"
rm -f /workspace/DONE_fit20
export LOGDIR=logs/timing_a100-20
MODELS=Informer    DATA=ETTh1       SEQ_LENS="96"  bash ../scripts/time_transformer.sh
MODELS=Autoformer  DATA=ETTh1       SEQ_LENS="720" bash ../scripts/time_transformer.sh
MODELS=Autoformer  DATA=electricity SEQ_LENS="720" bash ../scripts/time_transformer.sh
MODELS=Transformer DATA=electricity SEQ_LENS="96 720" bash ../scripts/time_transformer.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> $LOGDIR/summary.txt
touch /workspace/DONE_fit20
echo "fit test finished: $(date -u)"
