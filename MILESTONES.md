# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-06-02 05:55] - none
- Read the paper and identified the core claim: UncertainSAM uses SAM2 decoder tokens plus small MLP heads to estimate uncertainty faster than sampling-based alternatives and more accurately than SAM score or entropy baselines.
- Cloned the official UncertainSAM and SAM2 repositories into `method/`.
- Downloaded the SAM2.1 Large checkpoint and linked an available COCO validation dataset into `data/downloads/`.
- Implemented the COCO artifact runner and evaluator, but no compute-node method run has completed yet.
