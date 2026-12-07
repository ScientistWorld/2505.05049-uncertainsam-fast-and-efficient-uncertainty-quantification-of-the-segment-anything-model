#!/bin/bash
# Better variant (more in-domain training): start from the released heads and continue
# training on COCO train2017 tokens with the official COCO schedule.
set -uo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/redteam/common/variant_lib.sh
D=$RT_DIR/variant_better_finetune_released
rt_head_variant "$D" seed0 --pairing official --seed 0 --init-released
rt_restore_artifact
