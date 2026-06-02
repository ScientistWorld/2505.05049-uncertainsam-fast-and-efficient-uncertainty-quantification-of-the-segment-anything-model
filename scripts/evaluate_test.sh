#!/bin/bash
set -euo pipefail

cd /home/user

PREDICTIONS="${1:-outputs/usam_coco_large/predictions.jsonl}"
SCORES="${2:-scoring/scores_test.json}"
TRAIN_SCORES="${TRAIN_SCORES:-scoring/scores_train.json}"
MAX_IMAGES="${MAX_IMAGES:-5000}"
MAX_INSTANCES="${MAX_INSTANCES:-25000}"

python eval/test/evaluate.py \
  --predictions "$PREDICTIONS" \
  --scores "$SCORES" \
  --methods-from "$TRAIN_SCORES" \
  --max-images "$MAX_IMAGES" \
  --max-instances "$MAX_INSTANCES"
