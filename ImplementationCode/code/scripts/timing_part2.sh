#!/usr/bin/env bash
# Second timing pass on Electricity (a100-10, T=720). The first pass stopped when
# Informer L=336 exhausted host RAM inside Exp_Main.test (fixed by
# patches/stream_test_metrics.patch). Autoformer L=336/720 are skipped: CUDA OOM
# on the 10 GB slice. Results append to logs/timing/summary.txt.
# Run on the instance: bash /workspace/FinalProject/code/scripts/timing_part2.sh
source /workspace/env.sh
cd "$(dirname "$0")/../LTSF-Linear"
rm -f /workspace/DONE_timing
MODELS=Informer DATA=electricity SEQ_LENS="336 720" bash ../scripts/time_transformer.sh
MODELS=Transformer DATA=electricity SEQ_LENS="96 336 720" bash ../scripts/time_transformer.sh
touch /workspace/DONE_timing
echo "timing part 2 finished: $(date -u)"
