# Constraints

Use the same COCO validation data, deterministic annotation subsets,
point-prompt construction, refined-prompt construction, and frozen SAM2.1
backbones when comparing uncertainty methods in this gym.

The evaluator expects predictions in `outputs/usam_coco_large/predictions.jsonl`.
Future methods may add new uncertainty fields, but they must emit masks for the
same image/annotation records. The evaluator verifies the record order and
recomputes IoUs from COCO annotations rather than trusting method-provided IoU
values.

The benchmark prompt protocol is fixed: single-point inputs are object-mask
center-nearest foreground pixels and refined prompts are eight deterministic
positive ground-truth mask points. Segmentation and prompt-refinement
experiments select the best candidate proposal by evaluator-recomputed IoU,
matching the paper's SAM evaluation convention. The model-selection experiment
starts from Tiny-model predictions and selectively replaces them with Large-model
predictions. Future methods must not change these prompts, the COCO subsets,
backbones, replacement masks, or proposal-selection rule when claiming
improvement.

Report added uncertainty-estimator parameters. A method that improves AUC only by
using a much larger auxiliary model is outside the intended constraint.
