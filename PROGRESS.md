# Progress

## What Works

- Official UncertainSAM and SAM2 source trees are present under `method/`.
- Official UncertainSAM SAM2.1 MLP weights are included as method artifacts.
- COCO val2017 and SAM2.1 Large checkpoint locations are wired through
  `data/downloads/`; `scripts/download.sh` can recreate them on a fresh clone.
- `method/run_usam_coco.py` writes prediction artifacts for COCO point prompts.
- `eval/evaluate_usam.py` scores those artifacts with selective-correction AUC.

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

## What Remains

- Expand to a 4096-instance COCO subset to move closer to the paper's full COCO
  setting.
- Consider adding model/prompt/task-gap heads if budget remains after the
  larger core experiment.

## Deviations from Paper

- The first completed job used a small deterministic COCO subset to stay within
  a test-node smoke run. The method itself was unchanged: frozen SAM2.1 Large
  plus the official UncertainSAM token MLP head.
- The score uses parameter count as the constraint metric instead of wall-clock
  runtime, following the benchmark instruction to avoid hardware-dependent
  speed metrics.

## Issues Encountered

- The 256-instance subset preserved the ordering but remains below the paper's
  full-COCO USAM relative AUC, so a larger run is being submitted.
