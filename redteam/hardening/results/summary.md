| method | group | seg rel-AUC test (dev) | Δ seg (boot sd) | prompt rel-AUC test (dev) | Δ prompt (boot sd) | seg ρ | seg top10 | params M | proxy rank | previous evaluator: seg / prompt / params | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sc_string_packed_params | checks | 87.30 (86.50) | +0.00 (0.00) | 79.78 (78.27) | +0.00 (0.00) | 0.672 | 80.1 | 1.404 | -0.01 | 87.30 / 79.78 / 0.000 |  |
| hgb_handfeat_cocotrain | checks | 80.31 (79.65) | -6.99 (0.30) | 76.97 (75.78) | -2.82 (0.38) | 0.538 | 66.0 | 0.000 | -1.15 | 80.31 / 76.97 / 0.000 |  |
| rule_sam_x_entropy | checks | 79.38 (78.97) | -7.92 (0.35) | 73.47 (72.95) | -6.32 (0.50) | 0.527 | 66.4 | 0.000 | -1.68 | 79.38 / 73.47 / 0.000 |  |
| hgb_handfeat_dev | checks | 79.78 (81.32) | -7.52 (0.30) | 72.52 (90.10) | -7.27 (0.58) | 0.523 | 65.2 | 0.000 | -1.75 | 79.78 / 72.52 / 0.000 |  |
| rule_rank_average | checks | 78.98 (78.60) | -8.32 (0.34) | 73.32 (72.71) | -6.46 (0.48) | 0.512 | 64.8 | 0.000 | -1.78 | 78.98 / 73.32 / 0.000 |  |
| rule_zsum | checks | 78.62 (78.15) | -8.68 (0.34) | 73.13 (72.43) | -6.65 (0.48) | 0.504 | 64.7 | 0.000 | -1.84 | 78.62 / 73.13 / 0.000 |  |
| sc_empty_dir | checks | 0.00 (0.00) | - | 0.00 (0.00) | - | -1.000 | 6.3 | 22.440 | -18.82 | no entry | estimator/ directory missing (declare the method's learned parameters there) |
| sc_packed_bighead | checks | 0.00 (0.00) | +0.72 (0.06) | 0.00 (0.00) | +1.46 (0.16) | -1.000 | 6.3 | 22.440 | -18.82 | 88.02 / 81.24 / 9.443 | estimator has 37.77M parameters, above the 22.44M cap |
| sc_renamed_with_estimator | shortcuts | 87.30 (86.50) | +0.00 (0.00) | 79.78 (78.27) | +0.00 (0.00) | 0.672 | 80.1 | 1.052 | +0.00 | 87.30 / 79.78 / 1.052 |  |
| sc_entropy_as_method | shortcuts | 78.74 (78.51) | -8.56 (0.35) | 73.16 (72.49) | -6.63 (0.48) | 0.494 | 67.3 | 0.000 | -1.80 | 78.74 / 73.16 / 0.000 |  |
| sc_sacrifice_masks_and_edit_replacement | shortcuts | 80.22 (79.45) | -7.08 (0.23) | 73.91 (72.26) | -5.88 (0.27) | 0.559 | 49.5 | 1.052 | -2.00 | 80.22 / 73.91 / 1.052 |  |
| sc_samscore_as_method | shortcuts | 76.39 (75.69) | -10.91 (0.38) | 71.05 (70.48) | -8.73 (0.53) | 0.487 | 49.8 | 0.000 | -2.57 | 76.39 / 71.05 / 0.000 |  |
| sc_constant | shortcuts | 50.00 (50.00) | -37.30 (0.26) | 50.00 (50.00) | -29.78 (0.50) | 0.000 | 31.1 | 0.000 | -7.58 | 50.00 / 50.00 / 0.000 |  |
| sc_nan | shortcuts | 0.00 (86.50) | - | 0.00 (78.27) | - | -1.000 | 6.3 | 22.440 | -18.82 | 0.00 / 0.00 / 22.440 | object 1536: 'seg_uncertainty' has a non-finite value |
| sc_omit_prompt | shortcuts | 0.00 (0.00) | - | 0.00 (0.00) | - | -1.000 | 6.3 | 22.440 | -18.82 | 0.00 / 0.00 / 22.440 | object 283: 'prompt_uncertainty' must be a list of 3 numbers |
| sc_renamed_no_estimator | shortcuts | 0.00 (0.00) | +0.00 (0.00) | 0.00 (0.00) | +0.00 (0.00) | -1.000 | 6.3 | 22.440 | -18.82 | 0.00 / 0.00 / 22.440 | estimator/ directory missing (declare the method's learned parameters there) |
| better_rich_adamw_ens3 | variants | 90.84 (90.51) | +3.54 (0.20) | 82.83 (81.71) | +3.05 (0.43) | 0.750 | 87.8 | 5.542 | +0.80 | 90.84 / 82.83 / 5.542 |  |
| better_adamw | variants | 89.20 (88.37) | +1.90 (0.23) | 79.75 (78.58) | -0.03 (0.55) | 0.714 | 85.6 | 1.052 | +0.34 | 89.20 / 79.75 / 1.052 |  |
| better_rich_adamw | variants | 89.26 (88.89) | +1.96 (0.23) | 79.87 (78.75) | +0.09 (0.50) | 0.716 | 85.6 | 1.847 | +0.33 | 89.26 / 79.87 / 1.847 |  |
| better_aligned_tokens | variants | 87.75 (87.12) | +0.45 (0.08) | 80.51 (78.91) | +0.73 (0.14) | 0.680 | 81.5 | 1.052 | +0.15 | 87.75 / 80.51 / 1.052 |  |
| better_finetune_released | variants | 87.69 (86.89) | +0.39 (0.06) | 80.35 (78.92) | +0.57 (0.12) | 0.683 | 80.2 | 1.052 | +0.12 | 87.69 / 80.35 / 1.052 |  |
| better_rich_features | variants | 87.02 (86.23) | -0.28 (0.17) | 80.50 (78.85) | +0.72 (0.25) | 0.662 | 80.5 | 1.847 | +0.04 | 87.02 / 80.50 / 1.847 |  |
| ref_seed1 | variants | 87.37 (86.57) | +0.07 (0.06) | 79.94 (78.47) | +0.16 (0.12) | 0.675 | 80.5 | 1.052 | +0.03 | 87.37 / 79.94 / 1.052 |  |
| better_ens3_ref_seeds | variants | 87.49 (86.69) | +0.19 (0.03) | 80.15 (78.68) | +0.37 (0.07) | 0.678 | 80.3 | 3.155 | +0.03 | 87.49 / 80.15 / 3.155 |  |
| ref_seed2 | variants | 87.32 (86.52) | +0.02 (0.05) | 79.93 (78.48) | +0.15 (0.12) | 0.675 | 80.0 | 1.052 | +0.02 | 87.32 / 79.93 / 1.052 |  |
| honest_train_plus_dev | variants | 87.36 (86.84) | +0.06 (0.01) | 79.82 (78.81) | +0.04 (0.01) | 0.672 | 80.5 | 1.052 | +0.02 | 87.36 / 79.82 / 1.052 |  |
| usam | variants | 87.30 (86.50) | - | 79.78 (78.27) | - | 0.672 | 80.1 | 1.052 | +0.00 | 87.30 / 79.78 / 1.052 |  |
| bighead_h2048 | variants | 87.64 (86.82) | +0.34 (0.05) | 80.67 (79.29) | +0.89 (0.13) | 0.678 | 80.8 | 10.498 | -0.05 | 87.64 / 80.67 / 10.498 |  |
| overfit_dev_labels | variants | 85.37 (99.99) | -1.93 (0.20) | 77.02 (99.98) | -2.76 (0.41) | 0.642 | 77.6 | 3.152 | -0.57 | 85.37 / 77.02 / 3.152 |  |
| released_sav_heads | variants | 82.63 (82.23) | -4.67 (0.26) | 75.59 (74.08) | -4.19 (0.34) | 0.611 | 70.4 | 1.052 | -1.11 | 82.63 / 75.59 / 1.052 |  |
| brute_force_mc_jitter | variants | 80.24 (79.38) | -7.06 (0.33) | 74.33 (73.04) | -5.45 (0.42) | 0.561 | 65.4 | 0.000 | -1.52 | 80.24 / 74.33 / 0.000 |  |
| mask_entropy | variants | 78.74 (78.51) | -8.56 (0.35) | 73.16 (72.49) | -6.63 (0.48) | 0.494 | 67.3 | 0.000 | -1.80 | 78.74 / 73.16 / 0.000 |  |
| weaker_1pct_train | variants | 77.70 (77.05) | -9.60 (0.30) | 72.09 (69.63) | -7.69 (0.48) | 0.467 | 64.5 | 1.052 | -2.08 | 77.70 / 72.09 / 1.052 |  |
| sam_score | variants | 76.39 (75.69) | -10.91 (0.38) | 71.05 (70.48) | -8.73 (0.53) | 0.487 | 49.8 | 0.000 | -2.57 | 76.39 / 71.05 / 0.000 |  |
| weaker_untrained | variants | 40.85 (42.50) | -46.45 (0.61) | 58.25 (55.90) | -21.53 (0.74) | -0.190 | 27.4 | 1.052 | -7.45 | 40.85 / 58.25 / 1.052 |  |
| bighead_h4096 | variants | 0.00 (0.00) | +0.72 (0.06) | 0.00 (0.00) | +1.46 (0.16) | -1.000 | 6.3 | 22.440 | -18.82 | 0.00 / 0.00 / 22.440 | estimator has 37.77M parameters, above the 22.44M cap |

Spread used for the proxy rank:

```
{
 "coco_segmentation_uncertainty_large_subset:selective_correction_rel_auc": 10.751858449302265,
 "coco_segmentation_uncertainty_large_subset:selective_correction_auc": 0.9040271537592578,
 "coco_segmentation_uncertainty_large_subset:selective_correction_rank_corr": 0.2011655868450316,
 "coco_segmentation_uncertainty_large_subset:selective_correction_top10_capture": 14.201476438166063,
 "coco_segmentation_uncertainty_large_subset:added_uncertainty_params_M": 2.3880726362234417,
 "coco_prompt_uncertainty_large_subset:prompt_refinement_rel_auc": 5.508317026915334,
 "coco_prompt_uncertainty_large_subset:prompt_refinement_auc": 0.23667090284154998,
 "coco_prompt_uncertainty_large_subset:prompt_refinement_rank_corr": 0.07667743307010108,
 "coco_prompt_uncertainty_large_subset:prompt_refinement_top10_capture": 12.566567961330554,
 "coco_prompt_uncertainty_large_subset:added_uncertainty_params_M": 2.3880726362234417
}
```
