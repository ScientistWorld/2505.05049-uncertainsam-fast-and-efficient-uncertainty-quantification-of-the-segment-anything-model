#!/bin/bash
set -euo pipefail

cd /home/user

PREDICTIONS="${1:-outputs/usam_coco_large/predictions.jsonl}"
SCORES="${2:-scoring/scores.json}"

python eval/evaluate_usam.py \
  --predictions "$PREDICTIONS" \
  --scores "$SCORES"
