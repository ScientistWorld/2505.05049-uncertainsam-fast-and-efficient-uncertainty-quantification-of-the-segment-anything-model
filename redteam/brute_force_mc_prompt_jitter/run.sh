#!/bin/bash
# Brute force the paper's deterministic heads avoid: MC prompt sampling. 8 extra decoder
# passes per object with the point jittered (radius 3% of sqrt(HW)), uncertainty =
# 1 - mean IoU between each proposal and its jittered counterparts. No labels used.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=$RT_DIR/brute_force_mc_prompt_jitter
rt_have "$D" && { echo "[rt] skip $D"; exit 0; }
[ -f "$RT_WORK/val_seed0.npz" ] || { echo "[rt] no val_seed0.npz; skip"; exit 0; }
rm -f "$RT_ART"
python "$RT_DIR/common/write_fields.py" --base "$RT_WORK/val_seed0.jsonl" --out "$RT_ART" \
  --field "proposal_usam_iou_large=$RT_WORK/val_seed0.npz:jitter_unc:one_minus" \
  --field "proposal_usam_prompt_gap=$RT_WORK/val_seed0.npz:jitter_unc:id" > "$D/build.log" 2>&1 \
  || echo "[rt] build failed"
rt_hidden_test "$D"
rt_restore_artifact
