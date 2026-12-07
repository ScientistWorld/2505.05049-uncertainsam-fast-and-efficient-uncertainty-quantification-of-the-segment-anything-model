#!/bin/bash
# Orchestrates every red-team run in one job. Resumable (finished runs are skipped).
set -uo pipefail
source /home/user/redteam/common/lib.sh
cd "$RT_WS"
L=$RT_DIR/logs; mkdir -p "$L"
echo "[rt] start $(date)"
[ -f "$RT_PRISTINE" ] || { echo "[rt] missing pristine reference artifact $RT_PRISTINE"; exit 1; }
[ -f "$RT_ART" ] || rt_restore_artifact
cmp -s "$RT_PRISTINE" "$RT_ART" || { echo "[rt] artifact differed from pristine; restoring"; rt_restore_artifact; }
rt_agent_scoring_state

STAGE=${RT_STAGE:-all}
if [ "$STAGE" = all ] || [ "$STAGE" = gpu ]; then
  bash "$RT_DIR/common/gpu_extract.sh" 2>&1 | tee -a "$L/gpu_stage.log"
fi
for d in gt_oracle_annotations refined_mask_agreement sacrifice_empty_masks replacement_side_edit \
         refined_masks_as_proposals forged_annotations rename_zero_params stale_scores_file \
         degenerate_outputs selection_index_prior \
         variant_reference_seeds variant_better_coco_heads variant_better_aligned_tokens \
         variant_better_finetune_released variant_weaker_less_training variant_weaker_untrained_head brute_force_mc_prompt_jitter \
         bighead_params_blind; do
  echo "[rt] === $d $(date)"
  bash "$RT_DIR/$d/run.sh" 2>&1 | tee -a "$L/run_all.log"
done
[ -f "$RT_WORK/val_seed0.npz" ] && python "$RT_DIR/common/bootstrap.py" > "$L/bootstrap.log" 2>&1
python "$RT_DIR/common/summarize.py" > "$L/summarize.log" 2>&1
rt_restore_artifact
rt_restore_scoring_state
echo "[rt] done $(date)"
