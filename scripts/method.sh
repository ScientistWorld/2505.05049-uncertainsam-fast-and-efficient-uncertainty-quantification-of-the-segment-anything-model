#!/bin/bash
set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user/method/sam2:/home/user/method/UncertainSAM:${PYTHONPATH:-}

MAX_IMAGES="${MAX_IMAGES:-5000}"
MAX_INSTANCES="${MAX_INSTANCES:-25000}"

python method/run_usam_coco.py \
  --max-images "$MAX_IMAGES" \
  --max-instances "$MAX_INSTANCES" \
  --output-dir outputs/usam_coco_large

bash scripts/evaluate.sh outputs/usam_coco_large/predictions.jsonl scoring/scores.json
