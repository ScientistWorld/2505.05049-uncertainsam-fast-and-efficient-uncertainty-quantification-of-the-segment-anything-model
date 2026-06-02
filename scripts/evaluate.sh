#!/bin/bash
set -euo pipefail

cd /home/user

PREDICTIONS="${1:-outputs/usam_coco_large/predictions.jsonl}"
SCORES="${2:-scoring/scores.json}"
MAX_IMAGES="${MAX_IMAGES:-1200}"
MAX_INSTANCES="${MAX_INSTANCES:-4096}"

python eval/evaluate_usam.py \
  --predictions "$PREDICTIONS" \
  --scores "$SCORES" \
  --max-images "$MAX_IMAGES" \
  --max-instances "$MAX_INSTANCES"
