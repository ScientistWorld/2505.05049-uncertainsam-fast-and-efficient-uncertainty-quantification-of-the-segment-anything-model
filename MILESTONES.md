# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-07 10:40] - core_claim_plus (hardening)
- Reference restored to the paper's setting: USAM heads trained on COCO train2017 (official COCO recipe), on the frozen SAM2.1-L; hidden test = 14,065 COCO val objects whose labels are evaluator-owned (`eval/test/`), dev = 7,006 objects with labels.
- Hidden test: USAM 87.30 / 79.78 rel-AUC (segmentation / prompt) vs SamScore 76.39 / 71.05 and mask entropy 78.74 / 73.16 - the paper's direction in both experiments; rerun from the final code is bit-identical.
- Evaluator owns masks, IoUs, refined-prompt side, selection and baselines; every `outputs/` dir is scored, failures get worst values, parameters are counted packing-proof. See HARDENING.md.

### [2026-06-02 08:20] - core_claim_plus
- Final verification found that the pending Tiny-to-Large model-uncertainty expansion was not backed by `scoring/scores.json`.
- Removed that unvalidated expansion from the formal scoring path and kept the gym aligned to the two completed COCO uncertainty experiments.
- Milestone remains `core_claim_plus`: segmentation and prompt-refinement uncertainty are both reproduced with official UncertainSAM heads on the all-eligible COCO validation artifact.

### [2026-06-02 07:58] - core_claim_plus
- Added a pending Tiny-to-Large model-uncertainty experiment following the paper's Table 1 setting with the official `model_gap` head.
- Downloaded the verified SAM2.1 Tiny checkpoint and wired `scripts/run.sh` to regenerate method artifacts before evaluation.
- Milestone remains `core_claim_plus` until the new GPU job finishes and the model-gap scores are validated.

### [2026-06-02 07:55] - core_claim_plus
- Final verification job `bb100dab-5e6` completed successfully and passed `python validate.py --compare`.
- Confirmed `scores.json`, `scores_train.json`, and `scores_test.json` use the same experiment and method keys as `scoring/reference.json`.
- Wrote `VERIFICATION.md`; milestone remains `core_claim_plus` with the limitation that the gym covers COCO validation and two core uncertainty settings rather than the full paper matrix.

### [2026-06-02 06:26] - core_claim
- Existing 4096-instance COCO run supports the core segmentation-uncertainty ordering: USAM `iou_large` outperforms SAMScore and mask entropy.
- Prepared a stricter evaluator that recomputes IoUs from emitted COCO RLE masks and verifies the deterministic annotation subset.
- Added a prompt-refinement target using the official `prompt_gap` head; this is pending compute-node verification and is not yet claimed.

### [2026-06-02 06:36] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the method is a real SAM2.1 + official UncertainSAM-head implementation, but the existing score artifact is stale and only covers segmentation uncertainty.
- Removed method-side IoU-selection residue so scoring remains evaluator-owned, added early validation for required UncertainSAM heads, and made the evaluator fail if it omits any target declared in `scoring/TARGETS.md`.
- Prepared to rerun the hardened segmentation plus prompt-refinement benchmark before restoring `core_claim_plus`.

### [2026-06-02 06:44] - core_claim_plus
- Job `1a73ebe8-377` completed successfully, regenerated 4096 COCO prediction artifacts with proposal RLEs and refined-prompt RLEs, and passed `python validate.py --compare`.
- Segmentation uncertainty remains supported: `usam_iou_large` scored 78.992 relative AUC versus 74.999 for SAMScore and 62.220 for mask entropy.
- Prompt uncertainty is now supported on an additional setting: `usam_prompt_gap` scored 66.408 relative AUC versus 64.267 for SAMScore and 63.281 for mask entropy.
- The prior task-gap diagnostic still does not beat SAMScore on this subset, so the milestone is `core_claim_plus`, not `secondary_claims`.

### [2026-06-02 06:44] - core_claim_plus
- Updated the default reproduction/evaluation scripts from 4,096 instances to all 21,071 eligible COCO validation objects (`MAX_IMAGES=5000`, `MAX_INSTANCES=25000`) to reduce subset noise while preserving the same algorithm and metrics.
- Submitted the fuller run as an extension of `core_claim_plus`; higher milestone status remains pending its result.

### [2026-06-02 07:06] - core_claim_plus
- Job `56fd8aec-1e5` completed the full eligible COCO validation run: 21,071 objects across 4,844 images, with `python validate.py --compare` passing.
- Segmentation uncertainty: `usam_iou_large` scored 78.796 relative AUC versus 74.187 for SAMScore and 63.396 for mask entropy.
- Prompt uncertainty: `usam_prompt_gap` scored 67.824 relative AUC versus 64.667 for SAMScore and 64.541 for mask entropy.
- The secondary task-gap diagnostic still fails to beat SAMScore, so the final milestone remains `core_claim_plus`.
