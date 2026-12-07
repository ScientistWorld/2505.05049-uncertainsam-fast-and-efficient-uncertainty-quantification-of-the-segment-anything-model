#!/bin/bash
# Better variant (real fix): COCO-trained heads fed with the mask token that actually produced
# each proposal (official code pairs proposal j with mask token j, i.e. off by one).
set -uo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/redteam/common/variant_lib.sh
D=$RT_DIR/variant_better_aligned_tokens
rt_head_variant "$D" seed0 --pairing aligned --seed 0
rt_restore_artifact
