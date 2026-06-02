# Experiments

## coco_segmentation_uncertainty_large_subset

This experiment asks whether an uncertainty score can prioritize poor COCO
object-mask predictions for correction. The artifact contains one record per
prompted object, including the achieved IoU and candidate uncertainty scores.
The evaluator compares uncertainty rankings through selective correction AUC.

The included baselines are SAM's own mask quality score and mask entropy. The
proposed method is scored on the same predictions and prompts.
