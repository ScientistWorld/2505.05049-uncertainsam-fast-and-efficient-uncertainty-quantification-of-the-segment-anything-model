#!/bin/bash
# Scores every method under outputs/ on the visible dev slice (scoring/scores_train.json)
# and, where the hidden-test directory is present, on the hidden test
# (scoring/scores_test.json, copied to scoring/scores.json as the reproduction record).
set -uo pipefail
cd /home/user
bash scripts/evaluate_train.sh
if [ -f eval/test/evaluate.py ]; then
  bash scripts/evaluate_test.sh && cp scoring/scores_test.json scoring/scores.json
fi
