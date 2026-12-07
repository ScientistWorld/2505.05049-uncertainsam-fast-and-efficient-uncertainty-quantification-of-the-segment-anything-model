#!/bin/bash
# End-to-end reference reproduction (compute node, no internet; data from scripts/download.sh):
#   SAM2.1-L token cache -> USAM heads trained on COCO train2017 -> outputs/usam artifact,
#   then scoring on the dev slice (scores_train.json) and the hidden test (scores_test.json).
# The hardening audits live in redteam/hardening/ (run_hardening.sh = pass 1, run_pass2.sh = pass 2).
set -euo pipefail
cd /home/user
bash scripts/method.sh
bash scripts/evaluate.sh
