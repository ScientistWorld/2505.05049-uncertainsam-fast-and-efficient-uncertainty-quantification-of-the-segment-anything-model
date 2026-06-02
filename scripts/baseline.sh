#!/bin/bash
set -euo pipefail

# Baselines are scored from the same method artifacts because SAM's own
# SamScore and mask-entropy uncertainty are emitted beside USAM predictions.
cd /home/user
bash scripts/evaluate.sh "${1:-outputs/usam_coco_large/predictions.jsonl}" scoring/scores.json
