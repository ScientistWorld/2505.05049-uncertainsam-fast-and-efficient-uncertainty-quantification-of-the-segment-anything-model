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

This supports the core claim on a small subset: the official UncertainSAM MLP
uncertainty ranking outperformed both SAM score and entropy baselines.

## What Remains

- Expand to a 256-instance COCO subset to reduce variance.
- If the larger run preserves the ranking advantage, update the milestone to
  `core_claim_plus`.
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

- The initial subset is small and noisy, so a larger 256-instance run is being
  submitted before claiming broader coverage.
