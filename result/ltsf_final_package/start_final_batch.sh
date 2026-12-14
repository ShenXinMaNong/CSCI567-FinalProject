#!/usr/bin/env bash
# Run on the Linux GPU server after restoring the project and its datasets.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT="${LTSF_OUTPUT:-/workspace/experiments/ltsf-final-v1}"

if [[ -f /workspace/env.sh ]]; then
  set +u
  source /workspace/env.sh
  set -u
fi
if [[ -n "${LTSF_PYTHON:-}" ]]; then
  PYTHON_BIN="$LTSF_PYTHON"
elif [[ -x /workspace/venv/bin/python ]]; then
  PYTHON_BIN=/workspace/venv/bin/python
else
  PYTHON_BIN="$(command -v python || command -v python3)"
fi

mkdir -p "$OUTPUT"
if [[ -f "$OUTPUT/launcher.pid" ]]; then
  OLD_PID="$(cat "$OUTPUT/launcher.pid")"
  if [[ "$OLD_PID" =~ ^[0-9]+$ ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "A recorded process is still alive: $OLD_PID"
    echo "Inspect it and $OUTPUT/console.log before starting another batch."
    exit 1
  fi
fi

"$PYTHON_BIN" -c 'import torch, pandas, sklearn, matplotlib, numpy; assert torch.cuda.is_available(), "CUDA is unavailable"; p=torch.cuda.get_device_properties(0); assert p.total_memory/1024**3 >= 19, "A 20 GB-class or larger GPU is required"; print(p.name, round(p.total_memory/1024**3, 2), "GiB")'

nohup "$PYTHON_BIN" -u "$SCRIPT_DIR/ltsf_final_batch.py" \
  --output "$OUTPUT" "$@" >> "$OUTPUT/console.log" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "$PID" > "$OUTPUT/launcher.pid"
sleep 2
if ! kill -0 "$PID" 2>/dev/null; then
  echo "The process exited during startup. Recent output:"
  tail -40 "$OUTPUT/console.log"
  exit 1
fi
echo "Process started: $PID"
echo "Startup and training progress: $OUTPUT/console.log"
echo "Watch: tail -f $OUTPUT/console.log"
echo "Check: cat $OUTPUT/completion.json"
echo "A started process does not yet imply successful preflight or completed training."
echo "You may disconnect SSH; keep the GPU instance running."
