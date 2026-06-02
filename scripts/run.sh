#!/bin/bash
set -euo pipefail

cd /home/user

MAX_IMAGES=5000 MAX_INSTANCES=25000 bash scripts/evaluate.sh \
  outputs/usam_coco_large/predictions.jsonl \
  scoring/scores.json

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
