# Progress

## What Works

- Official UncertainSAM and SAM2 source trees are present under `method/`.
- Official UncertainSAM SAM2.1 MLP weights are included as method artifacts.
- COCO val2017 and SAM2.1 Large checkpoint locations are wired through
  `data/downloads/`; `scripts/download.sh` can recreate them on a fresh clone.
- `method/run_usam_coco.py` writes prediction artifacts for COCO point prompts.
- `method/run_usam_coco.py` now emits candidate masks as COCO RLEs, plus refined
  prompt candidate masks for the prompt-uncertainty experiment.
- `eval/evaluate_usam.py` verifies the deterministic COCO subset, recomputes
  IoUs from annotations, and scores segmentation correction plus prompt
  refinement AUC.

## Results Achieved

The first compute-node run completed successfully on 16 COCO validation
instances. Relative selective-correction AUC:

- `usam_iou_large`: 75.109
- `sam_score`: 49.578
- `mask_entropy`: 35.397

The expanded run completed successfully on 256 COCO validation instances:

- `usam_iou_large`: 78.134
- `sam_score`: 71.577
- `mask_entropy`: 55.667

These runs support the core claim: the official UncertainSAM MLP uncertainty
ranking outperformed both SAM score and entropy baselines.

The final larger run completed on 4096 COCO validation instances:

- `usam_iou_large`: 78.992 relative AUC, 92.105 absolute AUC
- `sam_score`: 74.999 relative AUC, 91.700 absolute AUC
- `mask_entropy`: 62.220 relative AUC, 90.404 absolute AUC

The relative AUC remains below the paper's full reported USAM value of 90.010,
but the method preserves the paper's ordering and the absolute AUC is close to
the paper's 91.710.

The hardened two-target run completed successfully on 4096 COCO validation
instances and regenerated RLE prediction artifacts. Prompt-refinement relative
AUC:

- `usam_prompt_gap`: 66.408 relative AUC, 81.559 absolute AUC
- `sam_score`: 64.267 relative AUC, 81.424 absolute AUC
- `mask_entropy`: 63.281 relative AUC, 81.361 absolute AUC

The prompt-gap result is below the paper's full reported value of 78.890, but
the official UncertainSAM prompt-gap head still beats both baselines on this
subset. Together with the segmentation result, this restores `core_claim_plus`.

A secondary task-uncertainty diagnostic run also completed on the same 4096
COCO instances. It evaluated the paper's task-supervision setup: start from the
mask chosen by SAMScore and selectively replace uncertain samples with the best
proposal.

- `sam_score`: 73.008 relative AUC, 75.037 absolute AUC
- `mask_entropy`: 35.030 relative AUC, 71.633 absolute AUC
- `usam_task_gap`: 64.510 relative AUC, 74.276 absolute AUC

The official `task_gap` head is present and runs, but on this deterministic
subset it does not reproduce the paper's ordering for Table 3; SAMScore ranks
task-supervision gains better. This is therefore documented as an attempted
secondary claim, not included in the formal `scores.json` target, and not
counted as `secondary_claims`.

## What Remains

- Secondary model-gap uncertainty remains for future work.
- A fuller COCO validation run over all 21,071 eligible objects is now prepared
  as the default `scripts/reproduce.sh` path. This should reduce subset noise
  relative to the completed 4,096-instance run.
- Higher milestones would require secondary claims such as task-gap/model-gap
  uncertainty or additional backbone sizes/datasets.

## Deviations from Paper

- The first completed job used a small deterministic COCO subset to stay within
  a test-node smoke run. The method itself was unchanged: frozen SAM2.1 Large
  plus the official UncertainSAM token MLP head.
- The completed `core_claim_plus` scores use a deterministic 4,096-instance
  subset. A fuller all-eligible-object COCO validation run is being attempted
  with the same method and evaluator.
- The score uses parameter count as the constraint metric instead of wall-clock
  runtime, following the benchmark instruction to avoid hardware-dependent
  speed metrics.
- The official UncertainSAM SAM2 token patch and training script use the first
  three stored mask tokens for the three returned multimask proposals. This
  reproduction preserves that upstream convention to stay consistent with the
  released MLP weights.

## Issues Encountered

- The 4096-instance subset preserves the ordering but remains below the paper's
  full-COCO USAM relative AUC. The prompt-refinement subset also preserves the
  proposed-vs-baseline ordering but is below the paper's full reported relative
  AUC. The current milestone is therefore `core_claim_plus`, not
  `secondary_claims`.
- The task-gap secondary experiment ran successfully, but `usam_task_gap`
  reached 64.510 relative AUC versus 73.008 for SAMScore on this subset. Since
  it does not support the paper's Table 3 ordering, it is not used to advance
  the milestone.
- Earlier evaluator versions trusted method-written IoU values. The current
  evaluator fixes this by requiring mask RLEs and recomputing IoUs against COCO.
- Continuation audit found the existing `scoring/scores.json` and prediction
  artifact are stale relative to the hardened evaluator because they only cover
  segmentation uncertainty. `eval/evaluate_usam.py` now fails if it omits a
  target listed in `scoring/TARGETS.md`. Job `1a73ebe8-377` regenerated the
  hardened artifacts and validated both declared targets.
