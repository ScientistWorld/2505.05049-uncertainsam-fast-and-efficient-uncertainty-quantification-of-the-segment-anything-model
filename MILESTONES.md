# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-02 05:55] - none
- Read the paper and identified the core claim: UncertainSAM uses SAM2 decoder tokens plus small MLP heads to estimate uncertainty faster than sampling-based alternatives and more accurately than SAM score or entropy baselines.
- Cloned the official UncertainSAM and SAM2 repositories into `method/`.
- Downloaded the SAM2.1 Large checkpoint and linked an available COCO validation dataset into `data/downloads/`.
- Implemented the COCO artifact runner and evaluator, but no compute-node method run has completed yet.

### [2026-06-02 06:00] - core_claim
- Completed a GPU smoke run of frozen SAM2.1 Large plus the official UncertainSAM `iou_large` MLP on 16 COCO validation instances.
- Reproduced the core direction of the paper's claim: USAM achieved 75.109 relative selective-correction AUC, above SamScore at 49.578 and mask entropy at 35.397.
- The evaluator validated successfully and reads only method-produced prediction artifacts.

### [2026-06-02 06:02] - core_claim_plus
- Expanded the same COCO evaluation to 256 instances.
- USAM preserved the ranking advantage with 78.134 relative selective-correction AUC, above SamScore at 71.577 and mask entropy at 55.667.
- The expanded score is still below the paper's full COCO relative AUC of 90.010, so a larger 4096-instance run is being submitted.

### [2026-06-02 06:07] - core_claim_plus
- Completed the larger 4096-instance COCO run.
- USAM achieved 78.992 relative selective-correction AUC, above SamScore at 74.999 and mask entropy at 62.220.
- Absolute selective-correction AUC for USAM was 92.105, close to the paper's reported 91.710 for COCO Large.
- Stopping at `core_claim_plus` because secondary model-gap, prompt-gap, and task-gap experiments were not reproduced.
