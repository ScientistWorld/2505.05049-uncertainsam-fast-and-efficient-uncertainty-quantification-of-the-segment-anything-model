# Method

UncertainSAM augments SAM2 with deterministic uncertainty heads trained on
latent mask-decoder tokens. For each candidate mask, SAM2 produces an IoU token
embedding and a mask token embedding. The paper concatenates these two 256-D
vectors into a 512-D latent representation and applies small three-layer MLPs.

This reproduction uses the official UncertainSAM repository and its released
MLP weights for SAM2.1. The core run uses the `iou_large` head, whose sigmoid
output estimates expected IoU for the SAM2.1 Large backbone. Predictive
uncertainty is `1 - estimated_iou`.

The prompt-refinement run uses the official direct `prompt_gap` head, which
estimates the expected improvement from replacing a single-coordinate prompt
with a refined prompt. The paper compares these scores with SAM's own mask
quality score and entropy from mask logits.

The model-uncertainty run uses the official direct `model_gap` head. SAM2.1 Tiny
and SAM2.1 Large are run on the same COCO object prompts; the head scores Tiny
candidate tokens by the expected benefit of replacing the Tiny prediction with a
Large-backbone prediction.

The main claim reproduced here is that token-based MLP uncertainty scores rank
bad or ambiguous segmentations better than those baseline scores while adding
only a small deterministic head to the frozen SAM2 model.

Implementation locations:

- Official UncertainSAM code and MLP weights: `method/UncertainSAM`
- Official SAM2 code: `method/sam2`
- COCO artifact runner: `method/run_usam_coco.py`
- Tiny-to-Large model-uncertainty runner:
  `method/run_usam_coco_model_uncertainty.py`
