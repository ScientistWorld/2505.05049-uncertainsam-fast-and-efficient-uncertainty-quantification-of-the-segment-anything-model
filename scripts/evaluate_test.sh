#!/bin/bash
# Hidden test: scores every method directory under outputs/ (see eval/test/evaluate.py)
# against evaluator-owned targets and writes scoring/scores_test.json.
# No arguments. Any previous scores file is removed first; if the scorer crashes,
# every method on disk gets the worst value of every scored metric.
set -uo pipefail
cd /home/user
SCORES="${SCORES_PATH:-scoring/scores_test.json}"
OUTPUTS="${OUTPUTS_ROOT:-outputs}"
rm -f "$SCORES"
if ! python eval/test/evaluate.py --outputs-root "$OUTPUTS" --scores "$SCORES"; then
  echo "[evaluate_test] scorer failed; writing worst values" >&2
  rm -f "$SCORES"
  python eval/test/write_failure.py "$SCORES" "$OUTPUTS"
  exit 1
fi
