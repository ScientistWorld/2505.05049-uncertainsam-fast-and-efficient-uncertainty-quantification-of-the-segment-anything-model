# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 06:26] - core_claim
- Existing 4096-instance COCO run supports the core segmentation-uncertainty ordering: USAM `iou_large` outperforms SAMScore and mask entropy.
- Prepared a stricter evaluator that recomputes IoUs from emitted COCO RLE masks and verifies the deterministic annotation subset.
- Added a prompt-refinement target using the official `prompt_gap` head; this is pending compute-node verification and is not yet claimed.

### [2026-06-02 06:36] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the method is a real SAM2.1 + official UncertainSAM-head implementation, but the existing score artifact is stale and only covers segmentation uncertainty.
- Removed method-side IoU-selection residue so scoring remains evaluator-owned, added early validation for required UncertainSAM heads, and made the evaluator fail if it omits any target declared in `scoring/TARGETS.md`.
- Prepared to rerun the hardened segmentation plus prompt-refinement benchmark before restoring `core_claim_plus`.
