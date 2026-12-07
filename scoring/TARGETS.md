# Targets

All numbers come from the hidden test: 14,065 objects, `scoring/scores_test.json`.
Dev-slice values (7,006 objects, `scoring/scores_train.json`) are in parentheses.
Every metric listed here is written by `scripts/evaluate_test.sh` for every method.

## coco_segmentation_uncertainty_large_subset

Optimise `selective_correction_rel_auc` (higher is better, 0–100).

| method | rel-AUC | abs AUC | Spearman | top-10% capture | params (M) |
|---|---|---|---|---|---|
| reference `usam` | 87.30 (86.50) | 93.34 | 0.672 | 80.1 | 1.052 |
| baseline `mask_entropy` | 78.74 (78.51) | 92.62 | 0.494 | 67.3 | 0 |
| baseline `sam_score` | 76.39 (75.69) | 92.43 | 0.487 | 49.8 | 0 |

The paper reports, for COCO (all val objects, heads trained on all of train2017):
- USAM_L: 90.01;
- SamScore: 79.60;
- mask entropy: 74.27.

These are context, not targets.

## coco_prompt_uncertainty_large_subset

Optimise `prompt_refinement_rel_auc` (higher is better, 0–100).

| method | rel-AUC | abs AUC | Spearman | top-10% capture | params (M) |
|---|---|---|---|---|---|
| reference `usam` | 79.78 (78.27) | 83.80 | 0.419 | 60.7 | 1.052 |
| baseline `mask_entropy` | 73.16 (72.49) | 83.51 | 0.291 | 48.9 | 0 |
| baseline `sam_score` | 71.05 (70.48) | 83.42 | 0.304 | 33.7 | 0 |

The paper reports, for COCO:
- Δ*_XP: 78.89;
- mask entropy: 68.05;
- SamScore: 60.55.

## Constraint (both experiments)

`added_uncertainty_params_M` (lower is better):
- Gains must not come from an over-sized auxiliary model.
- Above 22.44M the run fails in both experiments.

## Noise

These figures come from a paired image-level bootstrap on the hidden test:
- **Bootstrap standard deviation of a difference.** Between two different methods it is
  about 0.2–0.4 rel-AUC (segmentation) and 0.4–0.55 (prompt). Between closely related
  heads it is about 0.05–0.15.
- **Head-training seed spread.** About 0.05 (segmentation) and 0.15 (prompt).

Differences below about 0.5 (segmentation) or 1.0 (prompt) rel-AUC are not
meaningful between unrelated methods.
