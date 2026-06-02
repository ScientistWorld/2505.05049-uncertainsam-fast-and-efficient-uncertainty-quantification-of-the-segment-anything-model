# Progress

## What Works

- Official UncertainSAM and SAM2 source trees are present under `method/`.
- Official UncertainSAM SAM2.1 MLP weights are included as method artifacts.
- COCO val2017 and SAM2.1 Large checkpoint locations are wired through
  `data/downloads/`; `scripts/download.sh` can recreate them on a fresh clone.
- `method/run_usam_coco.py` writes prediction artifacts for COCO point prompts.
- `eval/evaluate_usam.py` scores those artifacts with selective-correction AUC.

## Results Achieved

No compute-node result has completed yet. The pending job runs a 16-instance
COCO smoke reproduction and writes `scoring/scores.json`.

## What Remains

- Run the GPU smoke job and inspect `scoring/scores.json`.
- If the method completes and UncertainSAM ranks uncertain masks above the
  baselines on the subset, update the milestone to `core_claim`.
- Expand the subset if the first run is too noisy.

## Deviations from Paper

- The first submitted job uses a small deterministic COCO subset to stay within
  a test-node smoke run. The method itself is unchanged: frozen SAM2.1 Large
  plus the official UncertainSAM token MLP head.
- The score uses parameter count as the constraint metric instead of wall-clock
  runtime, following the benchmark instruction to avoid hardware-dependent
  speed metrics.

## Issues Encountered

- None blocking so far.
