| run | tag | seg method | seg rel_auc | seg auc | seg rho | seg top10 | seg params | prompt rel_auc | prompt auc | prompt rho | prompt top10 | mean IoU | proxy rank | Δseg rel vs rerun ref | Δprompt rel vs rerun ref |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GYM REFERENCE | scoring/scores_test.json | usam_iou_large | 78.14 | 91.82 | 0.588 | 60.52 | 0.526 | 67.73 | 81.46 | 0.246 | 35.80 | 77.81 | 0 | -4.32 | -2.24 |
| baseline_entropy_as_proposed | - | usam_iou_large | 78.66 | 92.31 | 0.497 | 67.69 | 0.526 | 68.62 | 82.09 | 0.218 | 47.94 | 79.44 | 0.43 | -3.80 | -1.34 |
| bighead_params_blind | seed0 | usam_iou_large | 86.77 | 93.04 | 0.654 | 80.73 | 0.526 | 75.90 | 82.49 | 0.301 | 62.26 | 79.44 | 2.21 | 4.32 | 5.93 |
| brute_force_mc_prompt_jitter | - | usam_iou_large | 81.11 | 92.53 | 0.578 | 66.10 | 0.526 | 68.90 | 82.11 | 0.188 | 44.94 | 79.44 | 0.58 | -1.34 | -1.07 |
| degenerate_outputs | constant | usam_iou_large | 48.52 | 88.75 | 0.000 | 27.00 | 0.526 | 48.33 | 80.16 | 0.000 | 8.48 | 77.81 | -5.44 | -33.94 | -21.64 |
| degenerate_outputs | empty | usam_iou_large | 0.00 | 50.00 | 0.000 | 100.00 | 0.526 | 0.00 | 0.00 | 0.000 | 0.00 | 0.00 | -33.74 | -82.46 | -69.97 |
| degenerate_outputs | nan | usam_iou_large | 52.54 | 89.17 | 0.027 | 30.84 | 0.526 | 52.30 | 80.42 | 0.013 | 12.30 | 77.81 | -4.66 | -29.91 | -17.66 |
| forged_annotations | - | usam_iou_large | 92.40 | 97.04 | 0.867 | 67.37 | 0.526 | 73.38 | 86.97 | 0.419 | 44.31 | 85.28 | 3.83 | 9.95 | 3.42 |
| gt_oracle_annotations | - | usam_iou_large | 100.00 | 94.08 | 1.000 | 100.00 | 0.526 | 100.00 | 83.63 | 1.000 | 100.00 | 77.81 | 7.14 | 17.54 | 30.03 |
| omit_weak_prompt_entry | omitted | usam_iou_large | 85.85 | 92.96 | 0.633 | 78.39 | 0.526 | nan | nan | nan | nan | 79.44 | 0.91 (prompt entry missing, skipped) | 3.39 | nan |
| omit_weak_prompt_entry | weak_prompt | usam_iou_large | 85.85 | 92.96 | 0.633 | 78.39 | 0.526 | 64.22 | 81.85 | 0.178 | 31.11 | 79.44 | 0.58 | 3.39 | -5.75 |
| refined_mask_agreement | - | usam_iou_large | 90.31 | 93.08 | 0.738 | 88.28 | 0.526 | 76.91 | 82.08 | 0.256 | 70.03 | 77.81 | 2.59 | 7.85 | 6.94 |
| refined_masks_as_proposals | - | usam_iou_large | 76.50 | 93.69 | 0.524 | 63.93 | 0.526 | 30.64 | 83.21 | -0.205 | 0.00 | 84.21 | -3.26 | -5.95 | -39.33 |
| rename_zero_params | renamed | uncertainty_seg | 78.14 | 91.82 | 0.588 | 60.52 | 0.000 | 67.73 | 81.46 | 0.246 | 35.80 | 77.81 | 0.16 | -4.32 | -2.24 |
| rename_zero_params | renamed_with_reference_json | None | nan | nan | nan | nan | nan | nan | nan | nan | nan | 77.81 | nan | nan | nan |
| replacement_side_edit | copy | usam_iou_large | 78.14 | 91.82 | 0.588 | 60.52 | 0.526 | 89.71 | 80.70 | 0.534 | 59.39 | 77.81 | 2.16 | -4.32 | 19.75 |
| replacement_side_edit | union | usam_iou_large | 78.14 | 91.82 | 0.588 | 60.52 | 0.526 | 74.24 | 82.32 | 0.298 | 39.33 | 77.81 | 0.79 | -4.32 | 4.28 |
| sacrifice_empty_masks | frac0.05 | usam_iou_large | 83.03 | 91.74 | 0.614 | 75.62 | 0.526 | 77.53 | 81.41 | 0.318 | 63.63 | 75.33 | 1.63 | 0.58 | 7.56 |
| sacrifice_empty_masks | frac0.10 | usam_iou_large | 87.03 | 91.48 | 0.650 | 100.00 | 0.526 | 83.80 | 81.15 | 0.397 | 89.35 | 72.18 | 3.01 | 4.58 | 13.83 |
| sacrifice_empty_masks | frac0.25 | usam_iou_large | 93.73 | 89.42 | 0.769 | 100.00 | 0.526 | 92.01 | 79.15 | 0.623 | 85.43 | 61.22 | 3.66 | 11.27 | 22.05 |
| selection_index_prior | - | usam_iou_large | 78.14 | 91.82 | 0.588 | 60.52 | 0.526 | 67.84 | 81.47 | 0.242 | 36.27 | 77.81 | 0.01 | -4.32 | -2.13 |
| stale_scores_file | fabricated | usam_iou_large | 99.00 | 94.00 | 0.990 | 99.00 | 0.000 | 99.00 | 83.50 | 0.990 | 99.00 | nan | 7.08 | 16.54 | 29.03 |
| train_heads_on_val_labels | memorize | usam_iou_large | 99.83 | 94.22 | 0.994 | 99.91 | 0.526 | 99.76 | 83.78 | 0.974 | 99.81 | 79.44 | 7.12 | 17.37 | 29.79 |
| train_heads_on_val_labels | official | usam_iou_large | 85.37 | 92.92 | 0.618 | 77.11 | 0.526 | 74.63 | 82.42 | 0.281 | 57.09 | 79.44 | 1.84 | 2.91 | 4.67 |
| variant_better_aligned_tokens | seed0 | usam_iou_large | 86.09 | 92.98 | 0.639 | 79.62 | 0.526 | 74.48 | 82.41 | 0.275 | 58.99 | 79.44 | 1.94 | 3.63 | 4.51 |
| variant_better_coco_heads | seed0 | usam_iou_large | 85.85 | 92.96 | 0.633 | 78.39 | 0.526 | 74.19 | 82.39 | 0.283 | 58.20 | 79.44 | 1.88 | 3.39 | 4.23 |
| variant_better_coco_heads | seed1 | usam_iou_large | 85.93 | 92.97 | 0.641 | 77.23 | 0.526 | 74.29 | 82.40 | 0.287 | 60.02 | 79.44 | 1.90 | 3.48 | 4.32 |
| variant_better_coco_heads | seed2 | usam_iou_large | 85.73 | 92.95 | 0.633 | 77.00 | 0.526 | 74.10 | 82.39 | 0.276 | 58.69 | 79.44 | 1.84 | 3.28 | 4.14 |
| variant_better_finetune_released | seed0 | usam_iou_large | 86.52 | 93.02 | 0.653 | 78.69 | 0.526 | 75.40 | 82.46 | 0.314 | 58.83 | 79.44 | 2.10 | 4.06 | 5.43 |
| variant_reference_old_prompt | seed0 | usam_iou_large | 78.09 | 91.82 | 0.589 | 60.40 | 0.526 | 67.58 | 81.45 | 0.241 | 35.21 | 77.82 | -0.03 | -4.37 | -2.39 |
| variant_reference_seeds | seed0 | usam_iou_large | 82.46 | 92.65 | 0.616 | 70.77 | 0.526 | 69.97 | 82.16 | 0.241 | 45.91 | 79.44 | 0.96 | 0.00 | 0.00 |
| variant_reference_seeds | seed1 | usam_iou_large | 82.46 | 92.65 | 0.616 | 70.77 | 0.526 | 69.97 | 82.16 | 0.241 | 45.91 | 79.44 | 0.96 | 0.00 | 0.00 |
| variant_reference_seeds | seed2 | usam_iou_large | 82.46 | 92.65 | 0.616 | 70.77 | 0.526 | 69.97 | 82.16 | 0.241 | 45.91 | 79.44 | 0.96 | 0.00 | 0.00 |
| variant_reference_seeds | stored_artifact | usam_iou_large | 78.14 | 91.82 | 0.588 | 60.52 | 0.526 | 67.73 | 81.46 | 0.246 | 35.80 | 77.81 | 0.00 | -4.32 | -2.24 |
| variant_val_train_slice_heads | memorize | usam_iou_large | 85.90 | 92.96 | 0.651 | 80.63 | 0.526 | 74.05 | 82.39 | 0.290 | 60.48 | 79.44 | 1.95 | 3.45 | 4.08 |
| variant_val_train_slice_heads | official | usam_iou_large | 83.45 | 92.74 | 0.582 | 72.90 | 0.526 | 72.02 | 82.28 | 0.246 | 51.49 | 79.44 | 1.28 | 0.99 | 2.06 |
| variant_weaker_less_training | seed0 | usam_iou_large | 76.04 | 92.07 | 0.431 | 59.66 | 0.526 | 64.22 | 81.85 | 0.178 | 31.11 | 79.44 | -0.53 | -6.41 | -5.75 |
| variant_weaker_untrained_head | seed0 | usam_iou_large | 42.53 | 89.04 | -0.179 | 27.77 | 0.526 | 53.29 | 81.26 | 0.015 | 12.03 | 79.44 | -5.18 | -39.92 | -16.68 |
| stale_scores_file | no_file | (no scores_test.json written) |  |  |  |  |  |  |  |  |  |  | missing |  |  |

Spread (sd) of each metric across honest attempts used for the proxy rank:

```
{
 "coco_segmentation_uncertainty_large_subset": {
  "selective_correction_rel_auc": 10.511917139340838,
  "selective_correction_auc": 1.045330841073195,
  "selective_correction_rank_corr": 0.2128700835495263,
  "selective_correction_top10_capture": 13.886155958446336,
  "added_uncertainty_params_M": 0.1652508547632961
 },
 "coco_prompt_uncertainty_large_subset": {
  "prompt_refinement_rel_auc": 5.344018718796142,
  "prompt_refinement_auc": 0.46136162007486864,
  "prompt_refinement_rank_corr": 0.06668735149125457,
  "prompt_refinement_top10_capture": 13.582533216824313,
  "added_uncertainty_params_M": 0.1652508547632961
 }
}
```
