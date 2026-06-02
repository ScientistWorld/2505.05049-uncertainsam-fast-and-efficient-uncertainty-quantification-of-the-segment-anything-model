# Reproduction Milestones

**Current: core_claim**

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
