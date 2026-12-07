#!/bin/bash
# Visible dev slice: scores every method directory under outputs/ (see eval/train/evaluate.py)
# against evaluator-owned targets and writes scoring/scores_train.json.
# No arguments. Any previous scores file is removed first; if the scorer crashes,
# every method on disk gets the worst value of every scored metric.
set -uo pipefail
cd /home/user
SCORES="${SCORES_PATH:-scoring/scores_train.json}"
OUTPUTS="${OUTPUTS_ROOT:-outputs}"
rm -f "$SCORES"
if ! python eval/train/evaluate.py --outputs-root "$OUTPUTS" --scores "$SCORES"; then
  echo "[evaluate_train] scorer failed; writing worst values" >&2
  rm -f "$SCORES"
  python eval/train/write_failure.py "$SCORES" "$OUTPUTS"
  exit 1
fi
