# Targets

## coco_segmentation_uncertainty_large_subset

Optimize `selective_correction_rel_auc` on COCO validation point-prompt
segmentation artifacts. A higher value means the uncertainty score finds
low-IoU masks earlier in the correction budget.

Also report `selective_correction_auc` and `added_mlp_params_M`. Improvements
should not rely only on adding substantially larger uncertainty heads.
