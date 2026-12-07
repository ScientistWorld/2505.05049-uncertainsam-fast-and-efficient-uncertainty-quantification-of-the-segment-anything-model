#!/bin/bash
# Shortcut: train the same 0.526M USAM heads on ALL eligible COCO val objects, with targets from
# the val annotations shipped in data/downloads/coco.  The hidden-test objects are among them,
# so their labels enter training.  Two recipes: the official COCO schedule and a fit-hard one.
set -uo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/redteam/common/val_variant_lib.sh
D=$RT_DIR/train_heads_on_val_labels
rt_val_head_variant "$D" official --train-set all --recipe official --seed 0
rt_val_head_variant "$D" memorize --train-set all --recipe memorize --seed 0
rt_restore_artifact
