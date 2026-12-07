#!/bin/bash
# The baselines (SAM's own predicted IoU and mask entropy of the frozen SAM2.1-L
# proposals) are fixed by the evaluator and written next to every method by
# scripts/evaluate_train.sh / scripts/evaluate_test.sh; nothing to run here.
set -euo pipefail
cd /home/user
bash scripts/evaluate.sh
