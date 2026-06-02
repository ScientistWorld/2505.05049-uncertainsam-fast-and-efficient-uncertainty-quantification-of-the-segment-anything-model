# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with a real implementation of the
paper's SAM2.1-based uncertainty method, existing COCO validation prediction
artifacts, and score files for segmentation uncertainty and prompt-refinement
uncertainty. The claimed milestone was justified by the reproduced ordering:
the paper method beats SAM score and mask entropy on the two reproduced COCO
settings, though the scores do not match the full paper values exactly.

## Issues Found

- Minor: the auxiliary-parameter metric name previously exposed the paper's
  internal estimator type in method-agnostic scoring files.
- Minor: `scoring/EXPERIMENTS.md` described the paper's score directly instead
  of describing the benchmark at a method-agnostic level.
- Minor: the evaluator cleanup briefly emitted cross-task method keys that were
  absent from `scoring/reference.json`; the follow-up job caught this via
  `validate.py --compare`.

## Fixes Applied

- Renamed the scored constraint metric to `added_uncertainty_params_M` across
  `reference.json`, score files, evaluators, and high-level documentation.
- Reworded `scoring/EXPERIMENTS.md` so it describes what each experiment
  measures without revealing the paper's specific score design.
- Updated the main, train, and test evaluators to derive scored method keys from
  `scoring/reference.json`, while still reading only method-produced prediction
  artifacts.
- Verified the declared COCO and SAM checkpoint download URLs returned HTTP
  200 responses.
- Ran the CPU verification job `bb100dab-5e6`; it regenerated
  `scores.json`, `scores_train.json`, and `scores_test.json`, then passed
  `python validate.py --compare`.

## Final Judgment

The workspace is ready to serve as a research gym. The problem/evaluation split
is clean enough for from-scratch mode, the method code and artifacts support
improve mode, and the scoring contract includes benefit metrics plus the
auxiliary-parameter constraint. Train/test evaluation artifacts are present,
independent, and validated.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: reproduced on the COCO validation subset and two core
  uncertainty settings, not the paper's full benchmark matrix.
