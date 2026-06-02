# Experiments

## coco_segmentation_uncertainty_large_subset

This experiment asks whether an uncertainty score can prioritize poor COCO
object-mask predictions for correction. The artifact contains one record per
prompted object, including candidate masks and candidate uncertainty scores. The
default artifact covers all 21,071 eligible validation objects after the
benchmark's deterministic annotation filters. The evaluator recomputes IoU from
the masks and compares uncertainty rankings through selective correction AUC.

The included reference baselines are the model's own mask quality score and
mask entropy. Any submitted compatible uncertainty score is evaluated on the
same predictions and prompts.

## coco_prompt_uncertainty_large_subset

This experiment asks whether an uncertainty score can prioritize prompts that
should be refined. The evaluator starts from the single-point prompt prediction
for the same 21,071 eligible validation objects and selectively replaces
high-uncertainty instances with the refined prompt prediction emitted in the
same artifact.

The included reference baselines are the model's own mask quality score and
mask entropy. Any submitted compatible uncertainty score is evaluated on the
same predictions and refined-prompt alternatives.
