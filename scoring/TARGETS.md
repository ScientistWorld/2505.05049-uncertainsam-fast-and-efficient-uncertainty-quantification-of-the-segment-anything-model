# Targets

## coco_segmentation_uncertainty_large_subset

Optimize `selective_correction_rel_auc` on COCO validation point-prompt
segmentation artifacts. The packaged run covers all 21,071 eligible validation
objects after the benchmark's deterministic annotation filters. A higher value
means the uncertainty score finds low-IoU masks earlier in the correction
budget.

Also report `selective_correction_auc` and `added_uncertainty_params_M`. Improvements
should not rely only on adding substantially larger uncertainty heads.

## coco_prompt_uncertainty_large_subset

Optimize `prompt_refinement_rel_auc` on the same 21,071 eligible COCO
validation objects. A higher value means the uncertainty score identifies
single-point prompts that benefit most from replacement with a refined
multi-point prompt.

Also report `prompt_refinement_auc` and `added_uncertainty_params_M`.
