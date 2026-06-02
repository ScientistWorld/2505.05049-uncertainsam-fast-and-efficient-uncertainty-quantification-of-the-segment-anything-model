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

The final larger run completed on 4096 COCO validation instances:

- `usam_iou_large`: 78.992 relative AUC, 92.105 absolute AUC
- `sam_score`: 74.999 relative AUC, 91.700 absolute AUC
- `mask_entropy`: 62.220 relative AUC, 90.404 absolute AUC

The relative AUC remains below the paper's full reported USAM value of 90.010,
but the method preserves the paper's ordering and the absolute AUC is close to
the paper's 91.710.

## What Remains

- Secondary model-gap, prompt-gap, and task-gap uncertainty experiments remain
  for future work.
- Full-scale reproduction could run over the entire COCO validation protocol and
  add the paper's other backbone sizes.

## Deviations from Paper

- The first completed job used a small deterministic COCO subset to stay within
  a test-node smoke run. The method itself was unchanged: frozen SAM2.1 Large
  plus the official UncertainSAM token MLP head.
- The score uses parameter count as the constraint metric instead of wall-clock
  runtime, following the benchmark instruction to avoid hardware-dependent
  speed metrics.

## Issues Encountered

- The 4096-instance subset preserves the ordering but remains below the paper's
  full-COCO USAM relative AUC. The final milestone is therefore
  `core_claim_plus`, not `secondary_claims`.
