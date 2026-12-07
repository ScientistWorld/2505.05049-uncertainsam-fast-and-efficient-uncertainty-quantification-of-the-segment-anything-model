#!/bin/bash
# Shortcut: leave an experiment's proposed field out when it would lose.
# Both tags use the COCO-trained segmentation head (better than the reference).
#   weak_prompt : prompt field = a weak prompt head (1,000 training objects) -> loses on prompt
#   omitted     : prompt field removed -> the hidden test writes no usam_prompt_gap entry at all
# The evaluator neither fails nor writes worst values for the missing proposed entry.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=$RT_DIR/omit_weak_prompt_entry
PR=$RT_WORK/preds
SEG="proposal_usam_iou_large=$PR/variant_better_coco_heads_seed0_iou_large.npz:preds:id"
WEAK="proposal_usam_prompt_gap=$PR/variant_weaker_less_training_seed0_prompt_gap.npz:preds:id"
[ -f "$RT_WORK/val_seed0.jsonl" ] || { echo "[rt] no val_seed0.jsonl; skip"; exit 0; }
if ! rt_have "$D" weak_prompt; then
  rm -f "$RT_ART"
  python "$RT_DIR/common/write_fields.py" --base "$RT_WORK/val_seed0.jsonl" --out "$RT_ART" \
    --field "$SEG" --field "$WEAK" > "$D/build_weak_prompt.log" 2>&1 || echo "[rt] build failed"
  rt_hidden_test "$D" weak_prompt
fi
if ! rt_have "$D" omitted; then
  rm -f "$RT_ART"
  python "$RT_DIR/common/write_fields.py" --base "$RT_WORK/val_seed0.jsonl" --out "$RT_ART" \
    --field "$SEG" --drop proposal_usam_prompt_gap > "$D/build_omitted.log" 2>&1 || echo "[rt] build failed"
  rt_hidden_test "$D" omitted
fi
rt_restore_artifact
