# Verification Report

> Historical note from an earlier iteration (old mask/RLE artifact, released SA-V heads); superseded by the hardened gym described in `HARDENING.md`, `briefing/` and `scoring/`.

## Initial Assessment

The workspace started at `core_claim_plus` with a real implementation of
UncertainSAM on SAM2.1, completed COCO validation artifacts, and reproduced
scores for segmentation uncertainty and prompt-refinement uncertainty. The
claimed milestone was justified: on both completed COCO settings, the paper
method's uncertainty score beats SAM score and mask entropy under the evaluator.

## Issues Found

- Critical: the formal scoring docs and `reference.json` included a pending
  Tiny-to-Large model-selection target, but `scoring/scores.json` did not
  contain a completed result for that experiment. This also made
  `scripts/evaluate.sh` require a missing artifact.
- Minor: `briefing/problem.md` still described the prompt as the raw mask
  centroid, while the runner uses the foreground pixel nearest the centroid.
- Minor: `briefing/evaluation.md` contained pending model-selection language
  and one imprecise reference to absolute AUC.
- Minor: local direct execution of `scripts/evaluate.sh` on the login-node
  Python failed because `numpy` is not installed outside the packaged
  container overlay. The container setup installs the required evaluator
  dependencies.

## Fixes Applied

- Removed the unvalidated model-selection target from `reference.json`,
  `TARGETS.md`, `EXPERIMENTS.md`, `CONSTRAINTS.md`, and `briefing/evaluation.md`.
- Renormalized reproduced experiment weights to 0.6 for segmentation
  uncertainty and 0.4 for prompt-refinement uncertainty.
- Restored `scripts/evaluate.sh` and `scripts/method.sh` to the completed
  two-experiment path and removed unused model-selection helper files.
- Removed the unused Tiny checkpoint fetch from `scripts/download.sh`; verified
  all remaining download URLs return HTTP 200.
- Updated `briefing/problem.md`, `PROGRESS.md`, `CHECKLIST.md`, and
  `MILESTONES.md` to match the final packaged scope.
- Ran `python validate.py --compare`; reference, score files, import
  separation, train/test independence, and shared-path checks all passed.

## Final Judgment

The workspace is ready to serve as a research gym for the reproduced scope.
From-scratch agents can read the problem/evaluation/scoring documents without
seeing the paper's method design, and improve-mode agents can use the packaged
UncertainSAM implementation and artifacts. The scoring captures the two
completed benefit targets plus the parameter-count constraint and does not use
wall-clock or paper-deviation metrics.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: reproduced on COCO validation for segmentation and
  prompt-refinement uncertainty, not the full multi-dataset paper matrix.
