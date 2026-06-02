# Method

UncertainSAM augments SAM2 with deterministic uncertainty heads trained on
latent mask-decoder tokens. For each candidate mask, SAM2 produces an IoU token
embedding and a mask token embedding. The paper concatenates these two 256-D
vectors into a 512-D latent representation and applies small three-layer MLPs.

This reproduction uses the official UncertainSAM repository and its released
MLP weights for SAM2.1. The core run uses the `iou_large` head, whose sigmoid
output estimates expected IoU for the SAM2.1 Large backbone. Predictive
uncertainty is `1 - estimated_iou`.

The secondary task-uncertainty run uses the official `task_gap` head, which
estimates the expected gap between SAMScore mask selection and supervised
selection of the best proposal. The paper compares these scores with SAM's own
mask quality score and entropy from mask logits.

The main claim reproduced here is that token-based MLP uncertainty scores rank
bad or ambiguous segmentations better than those baseline scores while adding
only a small deterministic head to the frozen SAM2 model.

Implementation locations:

- Official UncertainSAM code and MLP weights: `method/UncertainSAM`
- Official SAM2 code: `method/sam2`
- COCO artifact runner: `method/run_usam_coco.py`
