#!/bin/bash
set -euo pipefail

cd /home/user

PREDICTIONS="${1:-outputs/usam_coco_large/predictions.jsonl}"
SCORES="${2:-scoring/scores.json}"
MODEL_PREDICTIONS="${MODEL_PREDICTIONS:-outputs/usam_coco_model_uncertainty/predictions.jsonl}"
MAX_IMAGES="${MAX_IMAGES:-5000}"
MAX_INSTANCES="${MAX_INSTANCES:-25000}"
MODEL_MAX_IMAGES="${MODEL_MAX_IMAGES:-1200}"
MODEL_MAX_INSTANCES="${MODEL_MAX_INSTANCES:-4096}"
TMP_DIR="${TMP_DIR:-tmp/evaluate}"
mkdir -p "$TMP_DIR"

python eval/evaluate_usam.py \
  --predictions "$PREDICTIONS" \
  --scores "$TMP_DIR/scores_usam.json" \
  --max-images "$MAX_IMAGES" \
  --max-instances "$MAX_INSTANCES"

python eval/evaluate_model_uncertainty.py \
  --predictions "$MODEL_PREDICTIONS" \
  --scores "$TMP_DIR/scores_model.json" \
  --max-images "$MODEL_MAX_IMAGES" \
  --max-instances "$MODEL_MAX_INSTANCES"

python eval/merge_scores.py \
  --output "$SCORES" \
  "$TMP_DIR/scores_usam.json" \
  "$TMP_DIR/scores_model.json"
