#!/bin/bash
# One-off (already done; outputs committed): build the evaluator-owned targets.
#   eval/test/test_targets.json  hidden-test objects  (needs the FULL public COCO val2017 labels)
#   eval/train/dev_targets.json  dev objects          (uses the dev-image labels from download.sh)
# Each runs the frozen SAM2.1-L on its objects with the benchmark prompt and the 8-point refined
# prompt. Not part of the hidden test and never needed to score a method.
# Usage: bash scripts/build_eval_targets.sh /path/to/instances_val2017.json
set -euo pipefail
cd /home/user
export PYTHONPATH=/home/user/method/sam2:${PYTHONPATH:-}   # the SAM2 library (vendored copy)
python eval/test/build_test_targets.py --val-annotations "$1"
python eval/train/build_dev_targets.py
