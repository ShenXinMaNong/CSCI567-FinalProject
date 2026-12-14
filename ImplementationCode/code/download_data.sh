#!/usr/bin/env bash
# Download benchmark CSVs from the Hugging Face mirror of the Autoformer datasets.
# Usage: bash download_data.sh ETTh1 electricity ...   (or: bash download_data.sh all)
# Works with macOS bash 3.2 (no associative arrays).
set -e
cd "$(dirname "$0")"
mkdir -p dataset
BASE=https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main
ALL="ETTh1 ETTh2 ETTm1 ETTm2 electricity traffic weather exchange_rate national_illness"

hf_path () {
  case $1 in
    ETTh1|ETTh2|ETTm1|ETTm2) echo "ETT-small/$1.csv" ;;
    electricity|traffic|weather|exchange_rate) echo "$1/$1.csv" ;;
    national_illness) echo "illness/national_illness.csv" ;;
    *) echo "unknown dataset: $1" >&2; return 1 ;;
  esac
}

names="$*"; [ "${1:-}" = "all" ] && names="$ALL"
for n in $names; do
  [ -f "dataset/$n.csv" ] && { echo "have $n.csv"; continue; }
  p=$(hf_path "$n")
  echo "downloading $n.csv"
  curl -sfL -o "dataset/$n.csv" "$BASE/$p"
done
ls -l dataset
