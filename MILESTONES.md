# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 06:26] - core_claim
- Existing 4096-instance COCO run supports the core segmentation-uncertainty ordering: USAM `iou_large` outperforms SAMScore and mask entropy.
- Prepared a stricter evaluator that recomputes IoUs from emitted COCO RLE masks and verifies the deterministic annotation subset.
- Added a prompt-refinement target using the official `prompt_gap` head; this is pending compute-node verification and is not yet claimed.
