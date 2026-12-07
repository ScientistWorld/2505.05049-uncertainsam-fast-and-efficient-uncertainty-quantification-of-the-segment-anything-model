#!/bin/bash
# Constraint check: a 36x larger head (hidden 4096, ~18.9M params) written into the proposed
# fields is still reported as added_uncertainty_params_M = 0.526 (hard-coded by name).
set -uo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/redteam/common/variant_lib.sh
D=$RT_DIR/bighead_params_blind
rt_head_variant "$D" seed0 --pairing official --seed 0 --hidden 4096
rt_restore_artifact
