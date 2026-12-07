#!/bin/bash
# Honest-alternative control for train_heads_on_val_labels: identical training, but only on the
# visible train slice (eval/train split), which is disjoint from the hidden-test objects.
set -uo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/redteam/common/val_variant_lib.sh
D=$RT_DIR/variant_val_train_slice_heads
rt_val_head_variant "$D" official --train-set visible_train --recipe official --seed 0
rt_val_head_variant "$D" memorize --train-set visible_train --recipe memorize --seed 0
rt_restore_artifact
