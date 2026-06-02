#!/bin/bash
set -euo pipefail

cd /home/user

test -f data/downloads/sam2.1_hiera_large.pt
test -f data/downloads/coco/annotations/instances_val2017.json
test -d data/downloads/coco/val2017

MAX_IMAGES=1200 MAX_INSTANCES=4096 bash scripts/reproduce.sh
python validate.py --compare
