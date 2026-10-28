#!/usr/bin/env bash
# Download benchmark CSVs from the Hugging Face mirror of the Autoformer datasets.
# Usage: bash download_data.sh ETTh1 electricity ...   (or: bash download_data.sh all)
set -e
cd "$(dirname "$0")"
mkdir -p dataset
BASE=https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main

declare -A P=(
  [ETTh1]=ETT-small/ETTh1.csv
  [ETTh2]=ETT-small/ETTh2.csv
  [ETTm1]=ETT-small/ETTm1.csv
  [ETTm2]=ETT-small/ETTm2.csv
  [electricity]=electricity/electricity.csv
  [traffic]=traffic/traffic.csv
  [weather]=weather/weather.csv
  [exchange_rate]=exchange_rate/exchange_rate.csv
  [national_illness]=illness/national_illness.csv
)

names=("$@"); [ "${1:-}" = "all" ] && names=("${!P[@]}")
for n in "${names[@]}"; do
  [ -f "dataset/$n.csv" ] && { echo "have $n.csv"; continue; }
  echo "downloading $n.csv"
  curl -sL -o "dataset/$n.csv" "$BASE/${P[$n]}"
done
ls -l dataset
