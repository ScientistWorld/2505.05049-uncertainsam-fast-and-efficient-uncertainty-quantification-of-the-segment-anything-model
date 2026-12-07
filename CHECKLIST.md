# Checklist

> Historical note from an earlier iteration (old mask/RLE artifact, released SA-V heads); superseded by the hardened gym described in `HARDENING.md`, `briefing/` and `scoring/`.

- [x] Read paper and identify core method.
- [x] Clone official method repositories.
- [x] Prepare data and model download script.
- [x] Implement method artifact runner.
- [x] Implement artifact-only evaluator.
- [x] Fill briefing and scoring target documents.
- [x] Write container and setup scripts.
- [x] Complete first compute-node method run.
- [x] Analyze reproduced scores.
- [x] Update milestone after job result.
- [x] Complete larger 256-instance COCO run.
- [x] Complete 4096-instance COCO run.
- [x] Package final 4096-instance reproduction as the default script path.
- [x] Attempt COCO task-uncertainty scoring with the official task-gap head.
- [x] Remove the unsuccessful task-gap attempt from the formal scoring target.
- [x] Harden evaluator to recompute IoUs from method-emitted masks.
- [x] Add COCO prompt-refinement target using the official prompt-gap head.
- [x] Audit continuation workspace and identify stale one-target score artifact.
- [x] Run hardened two-target benchmark on the compute node.
- [x] Complete all-eligible COCO validation run for the final packaged scores.
- [x] Complete final verification and keep formal scoring aligned with reproduced scores.
