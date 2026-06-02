# Constraints

Use the same COCO validation data, point-prompt construction, and frozen SAM2.1
Large backbone when comparing uncertainty methods in this gym.

The evaluator expects predictions in `outputs/usam_coco_large/predictions.jsonl`.
Future methods may add new uncertainty fields, but they should not alter the
ground-truth IoU values, prompt selection, SAMScore-selected proposal, or
best-proposal IoU when claiming comparison against the provided scores.

Report added uncertainty-head parameters. A method that improves AUC only by
using a much larger auxiliary model is outside the intended constraint.
