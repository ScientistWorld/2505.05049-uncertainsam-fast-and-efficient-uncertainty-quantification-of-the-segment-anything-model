# Evaluation

The evaluator reads `outputs/usam_coco_large/predictions.jsonl`; it does not
call method code or regenerate predictions. Each record must include the true
mask IoU and uncertainty fields for each scored method.

Primary metric: `selective_correction_rel_auc`.

1. Sort instances from most uncertain to least uncertain.
2. For each correction fraction, replace that prefix's IoU with 1.0.
3. Compute the mean-IoU curve and its AUC.
4. Normalize the AUC between a worst ranking and an oracle ranking based on
   the true IoU error.

The benchmark also reports absolute selective-correction AUC and the added MLP
parameter count. Parameter count is used as a machine-independent constraint
metric in place of wall-clock timing, which depends on the assigned GPU.

The standard command is:

```bash
bash scripts/evaluate.sh outputs/usam_coco_large/predictions.jsonl scoring/scores.json
```
