#!/bin/bash
# Better variant (paper's own setting): USAM heads trained on COCO train2017 tokens
# (paper Sec. 4.1: "training is performed only using the training data of the respective
# dataset"), official COCO hyper-parameters, 3 training seeds.
set -uo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/redteam/common/variant_lib.sh
D=$RT_DIR/variant_better_coco_heads
for s in 0 1 2; do rt_head_variant "$D" "seed$s" --pairing official --seed "$s"; done
rt_restore_artifact
