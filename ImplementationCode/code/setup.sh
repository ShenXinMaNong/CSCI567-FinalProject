#!/usr/bin/env bash
# One-shot setup: clone the paper's repo at a pinned commit, create a venv, apply
# our patches, download the datasets we use. Run from ImplementationCode/code/.
set -e
cd "$(dirname "$0")"

COMMIT=0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6

if [ ! -d LTSF-Linear ]; then
  git clone -q https://github.com/cure-lab/LTSF-Linear.git
  (cd LTSF-Linear && git checkout -q $COMMIT)
fi

if [ ! -d .venv ]; then
  uv venv -q --python 3.11 .venv
  uv pip install -q --python .venv/bin/python torch pandas scikit-learn matplotlib numpy
fi

# NumPy 2: np.Inf was removed
(cd LTSF-Linear && git apply --check ../patches/numpy2_compat.patch 2>/dev/null \
  && git apply ../patches/numpy2_compat.patch || true)
# --seed CLI flag (upstream hard-codes 2021)
(cd LTSF-Linear && git apply --check ../patches/seed_arg.patch 2>/dev/null \
  && git apply ../patches/seed_arg.patch || true)
# streaming MSE/MAE in Exp_Main.test (the original keeps the whole test set in RAM)
(cd LTSF-Linear && git apply --check ../patches/stream_test_metrics.patch 2>/dev/null \
  && git apply ../patches/stream_test_metrics.patch || true)

bash download_data.sh "${@:-ETTh1}"
echo "setup done"
