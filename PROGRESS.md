# Progress

> **Current state (2026-12-07, after hardening):** the sections below are the historical log of earlier
> iterations (released SA-V heads, mask/RLE artifact, `method/run_usam_coco.py`), all superseded.
> Current pipeline: `scripts/method.sh` (`method/extract_tokens.py` -> `method/train_heads.py` ->
> `method/predict.py`, USAM heads trained on COCO train2017) and `scripts/evaluate.sh`
> (`eval/train`, `eval/test`). Hidden-test reference: 87.30 / 79.78 rel-AUC. See `HARDENING.md`,
> `briefing/` and `scoring/TARGETS.md`.

## What Works

- Official UncertainSAM and SAM2 source trees are present under `method/`.
- Official UncertainSAM SAM2.1 MLP weights are included as method artifacts.
- COCO val2017 and the SAM2.1 Large checkpoint location are wired through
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

The default reproduction now also completed on all 21,071 eligible COCO
validation objects after the configured area and annotation filters. Job
`56fd8aec-1e5` generated the full artifact in
`outputs/usam_coco_large/predictions.jsonl`, evaluated both targets, and passed
`python validate.py --compare`.

Segmentation uncertainty on the full eligible run:

- `usam_iou_large`: 78.796 relative AUC, 91.956 absolute AUC
- `sam_score`: 74.187 relative AUC, 91.479 absolute AUC
- `mask_entropy`: 63.396 relative AUC, 90.361 absolute AUC

Prompt-refinement uncertainty on the full eligible run:

- `usam_prompt_gap`: 67.824 relative AUC, 81.484 absolute AUC
- `sam_score`: 64.667 relative AUC, 81.273 absolute AUC
- `mask_entropy`: 64.541 relative AUC, 81.265 absolute AUC

This is the final packaged `core_claim_plus` result: the official UncertainSAM
segmentation and prompt uncertainty heads both outperform SAMScore and entropy
baselines while adding only the small MLP head.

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

- Higher milestones would require successful secondary claims such as task-gap
  uncertainty, model-selection uncertainty, or additional datasets. These are
  not part of the final formal scoring because the completed runs do not support
  them.

## Deviations from Paper

- The first completed job used a small deterministic COCO subset to stay within
  a test-node smoke run. The method itself was unchanged: frozen SAM2.1 Large
  plus the official UncertainSAM token MLP head.
- The completed `core_claim_plus` scores use all 21,071 eligible COCO
  validation objects under the reproduction's deterministic annotation filters.
  This is still smaller than all possible COCO annotations because tiny,
  invalid, and crowd objects are excluded for stable point-prompt evaluation.
- The score uses parameter count as the constraint metric instead of wall-clock
  runtime, following the benchmark instruction to avoid hardware-dependent
  speed metrics.
- The official UncertainSAM SAM2 token patch and training script use the first
  three stored mask tokens for the three returned multimask proposals. This
  reproduction preserves that upstream convention to stay consistent with the
  released MLP weights.
- A pending Tiny-to-Large model-uncertainty expansion was removed from formal
  scoring during final verification because no completed score artifact existed
  for it.

## Issues Encountered

- The all-eligible-object run preserves the segmentation and prompt-uncertainty
  ordering but remains below the paper's full reported relative AUC values. The
  current milestone is therefore `core_claim_plus`, not `secondary_claims`.
- The task-gap secondary experiment ran successfully, but `usam_task_gap`
  reached 64.510 relative AUC versus 73.008 for SAMScore on this subset. Since
  it does not support the paper's Table 3 ordering, it is not used to advance
  the milestone.
- Earlier evaluator versions trusted method-written IoU values. The current
  evaluator fixes this by requiring mask RLEs and recomputing IoUs against COCO.
- Continuation audit found the existing `scoring/scores.json` and prediction
  artifact were stale relative to the hardened evaluator because they only
  covered segmentation uncertainty. Job `1a73ebe8-377` regenerated the hardened
  artifacts and validated both then-declared targets.
