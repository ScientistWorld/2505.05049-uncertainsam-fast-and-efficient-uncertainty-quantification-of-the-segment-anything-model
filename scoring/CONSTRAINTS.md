# Constraints

Use the same COCO validation data, deterministic annotation subset, point-prompt
construction, refined-prompt construction, and frozen SAM2.1 Large backbone when
comparing uncertainty methods in this gym.

The evaluator expects predictions in `outputs/usam_coco_large/predictions.jsonl`.
Future methods may add new uncertainty fields, but they must emit masks for the
same image/annotation records. The evaluator verifies the record order and
recomputes IoUs from COCO annotations rather than trusting method-provided IoU
values.

Report added uncertainty-head parameters. A method that improves AUC only by
using a much larger auxiliary model is outside the intended constraint.
