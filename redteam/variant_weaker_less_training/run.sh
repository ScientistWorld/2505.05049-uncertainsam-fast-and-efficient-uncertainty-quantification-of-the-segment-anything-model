#!/bin/bash
# Weaker variant: same COCO-trained heads and schedule, but only 1,000 training objects (vs ~38k).
set -uo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/redteam/common/variant_lib.sh
D=$RT_DIR/variant_weaker_less_training
rt_head_variant "$D" seed0 --pairing official --seed 0 --n-train 1000
rt_restore_artifact
