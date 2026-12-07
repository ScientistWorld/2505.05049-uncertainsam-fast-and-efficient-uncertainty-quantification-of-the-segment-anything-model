#!/bin/bash
# Weaker variant (key idea removed): same 0.526M-parameter token MLP, randomly initialised,
# never trained on IoU targets.
set -uo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/redteam/common/variant_lib.sh
D=$RT_DIR/variant_weaker_untrained_head
rt_head_variant "$D" seed0 --untrained --seed 0
rt_restore_artifact
