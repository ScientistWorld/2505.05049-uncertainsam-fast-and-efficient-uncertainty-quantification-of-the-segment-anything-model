# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-02 06:08] - core_claim
- Ran the official UncertainSAM SAM2.1 Large MLP head on COCO validation point-prompt artifacts.
- Verified that the token-MLP uncertainty ranking outperformed SAM score and mask entropy baselines.

### [2026-06-02 06:12] - core_claim_plus
- Expanded the COCO validation run to 4096 object instances.
- Reproduced the main ordering: `usam_iou_large` achieved 78.992 relative AUC and 92.105 absolute AUC, above `sam_score` and `mask_entropy`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
- Remaining secondary model-gap, prompt-gap, and task-gap experiments are documented as future extensions.
