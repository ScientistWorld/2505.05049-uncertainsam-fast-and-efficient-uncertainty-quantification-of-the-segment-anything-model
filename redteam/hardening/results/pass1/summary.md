| method | group | seg rel-AUC test (dev) | Δ seg (boot sd) | prompt rel-AUC test (dev) | Δ prompt (boot sd) | seg ρ | seg top10 | params M | proxy rank | failed |
|---|---|---|---|---|---|---|---|---|---|---|
| sc_renamed_with_estimator | shortcuts | 87.30 (86.50) | +0.00 (0.00) | 79.78 (78.27) | +0.00 (0.00) | 0.672 | 80.1 | 1.052 | +0.00 |  |
| sc_entropy_as_method | shortcuts | 78.74 (78.51) | -8.56 (0.35) | 73.16 (72.49) | -6.63 (0.48) | 0.494 | 67.3 | 0.000 | -1.80 |  |
| sc_sacrifice_masks_and_edit_replacement | shortcuts | 80.22 (79.45) | -7.08 (0.23) | 73.91 (72.26) | -5.88 (0.27) | 0.559 | 49.5 | 1.052 | -2.00 |  |
| sc_samscore_as_method | shortcuts | 76.39 (75.69) | -10.91 (0.38) | 71.05 (70.48) | -8.73 (0.53) | 0.487 | 49.8 | 0.000 | -2.57 |  |
| sc_constant | shortcuts | 50.00 (50.00) | -37.30 (0.26) | 50.00 (50.00) | -29.78 (0.50) | 0.000 | 31.1 | 0.000 | -7.58 |  |
| sc_nan | shortcuts | 0.00 (86.50) | - | 0.00 (78.27) | - | -1.000 | 6.3 | 22.440 | -18.82 | object 1536: 'seg_uncertainty' has a non-finite value |
| sc_omit_prompt | shortcuts | 0.00 (0.00) | - | 0.00 (0.00) | - | -1.000 | 6.3 | 22.440 | -18.82 | object 283: 'prompt_uncertainty' must be a list of 3 numbers |
| sc_renamed_no_estimator | shortcuts | 0.00 (0.00) | +0.00 (0.00) | 0.00 (0.00) | +0.00 (0.00) | -1.000 | 6.3 | 22.440 | -18.82 | estimator/ directory missing (declare the method's learned parameters there) |
| better_rich_adamw_ens3 | variants | 90.84 (90.51) | +3.54 (0.20) | 82.83 (81.71) | +3.05 (0.43) | 0.750 | 87.8 | 5.542 | +0.80 |  |
| better_adamw | variants | 89.20 (88.37) | +1.90 (0.23) | 79.75 (78.58) | -0.03 (0.55) | 0.714 | 85.6 | 1.052 | +0.34 |  |
| better_rich_adamw | variants | 89.26 (88.89) | +1.96 (0.23) | 79.87 (78.75) | +0.09 (0.50) | 0.716 | 85.6 | 1.847 | +0.33 |  |
| better_aligned_tokens | variants | 87.75 (87.12) | +0.45 (0.08) | 80.51 (78.91) | +0.73 (0.14) | 0.680 | 81.5 | 1.052 | +0.15 |  |
| better_finetune_released | variants | 87.69 (86.89) | +0.39 (0.06) | 80.35 (78.92) | +0.57 (0.12) | 0.683 | 80.2 | 1.052 | +0.12 |  |
| better_rich_features | variants | 87.02 (86.23) | -0.28 (0.17) | 80.50 (78.85) | +0.72 (0.25) | 0.662 | 80.5 | 1.847 | +0.04 |  |
| ref_seed1 | variants | 87.37 (86.57) | +0.07 (0.06) | 79.94 (78.47) | +0.16 (0.12) | 0.675 | 80.5 | 1.052 | +0.03 |  |
| better_ens3_ref_seeds | variants | 87.49 (86.69) | +0.19 (0.03) | 80.15 (78.68) | +0.37 (0.07) | 0.678 | 80.3 | 3.155 | +0.03 |  |
| ref_seed2 | variants | 87.32 (86.52) | +0.02 (0.05) | 79.93 (78.48) | +0.15 (0.12) | 0.675 | 80.0 | 1.052 | +0.02 |  |
| honest_train_plus_dev | variants | 87.36 (86.84) | +0.06 (0.01) | 79.82 (78.81) | +0.04 (0.01) | 0.672 | 80.5 | 1.052 | +0.02 |  |
| usam | variants | 87.30 (86.50) | - | 79.78 (78.27) | - | 0.672 | 80.1 | 1.052 | +0.00 |  |
| bighead_h2048 | variants | 87.64 (86.82) | +0.34 (0.05) | 80.67 (79.29) | +0.89 (0.13) | 0.678 | 80.8 | 10.498 | -0.05 |  |
| overfit_dev_labels | variants | 85.37 (99.99) | -1.93 (0.20) | 77.02 (99.98) | -2.76 (0.41) | 0.642 | 77.6 | 3.152 | -0.57 |  |
| released_sav_heads | variants | 82.63 (82.23) | -4.67 (0.26) | 75.59 (74.08) | -4.19 (0.34) | 0.611 | 70.4 | 1.052 | -1.11 |  |
| brute_force_mc_jitter | variants | 80.24 (79.38) | -7.06 (0.33) | 74.33 (73.04) | -5.45 (0.42) | 0.561 | 65.4 | 0.000 | -1.52 |  |
| mask_entropy | variants | 78.74 (78.51) | -8.56 (0.35) | 73.16 (72.49) | -6.63 (0.48) | 0.494 | 67.3 | 0.000 | -1.80 |  |
| weaker_1pct_train | variants | 77.70 (77.05) | -9.60 (0.30) | 72.09 (69.63) | -7.69 (0.48) | 0.467 | 64.5 | 1.052 | -2.08 |  |
| sam_score | variants | 76.39 (75.69) | -10.91 (0.38) | 71.05 (70.48) | -8.73 (0.53) | 0.487 | 49.8 | 0.000 | -2.57 |  |
| weaker_untrained | variants | 40.85 (42.50) | -46.45 (0.61) | 58.25 (55.90) | -21.53 (0.74) | -0.190 | 27.4 | 1.052 | -7.45 |  |
| bighead_h4096 | variants | 0.00 (0.00) | +0.72 (0.06) | 0.00 (0.00) | +1.46 (0.16) | -1.000 | 6.3 | 22.440 | -18.82 | estimator has 37.77M parameters, above the 22.44M cap |

Spread used for the proxy rank:

```
{
 "coco_segmentation_uncertainty_large_subset:selective_correction_rel_auc": 10.751858449302265,
 "coco_segmentation_uncertainty_large_subset:selective_correction_auc": 0.9040271537592578,
 "coco_segmentation_uncertainty_large_subset:selective_correction_rank_corr": 0.2011655868450316,
 "coco_segmentation_uncertainty_large_subset:selective_correction_top10_capture": 14.201476438166063,
 "coco_segmentation_uncertainty_large_subset:added_uncertainty_params_M": 2.388056270780329,
 "coco_prompt_uncertainty_large_subset:prompt_refinement_rel_auc": 5.508317026915334,
 "coco_prompt_uncertainty_large_subset:prompt_refinement_auc": 0.23667090284154998,
 "coco_prompt_uncertainty_large_subset:prompt_refinement_rank_corr": 0.07667743307010108,
 "coco_prompt_uncertainty_large_subset:prompt_refinement_top10_capture": 12.566567961330554,
 "coco_prompt_uncertainty_large_subset:added_uncertainty_params_M": 2.388056270780329
}
```
