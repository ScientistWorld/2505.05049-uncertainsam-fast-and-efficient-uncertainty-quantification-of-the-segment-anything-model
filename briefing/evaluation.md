# Evaluation

The evaluator reads method artifacts; it does not call method code or regenerate
predictions. The default segmentation and prompt-refinement artifact is
`outputs/usam_coco_large/predictions.jsonl`, covering all 21,071 eligible COCO
validation objects after deterministic annotation filters. The model-uncertainty
artifact is `outputs/usam_coco_model_uncertainty/predictions.jsonl`, covering a
deterministic scaled subset. Each record must include candidate mask RLEs and
uncertainty fields for each scored method. The evaluator verifies the
deterministic COCO object set and recomputes mask IoUs from annotations.

Primary metrics: `selective_correction_rel_auc` for segmentation correction,
`prompt_refinement_rel_auc` for prompt refinement, and
`model_selection_rel_auc` for Tiny-to-Large model selection.

1. Sort instances from most uncertain to least uncertain.
2. For each correction fraction, replace that prefix's IoU with the experiment's
   target value: 1.0 for perfect correction or the refined-prompt IoU.
3. Compute the mean-IoU curve and its AUC.
4. Normalize the AUC between a worst ranking and an oracle ranking based on the
   true improvement available per sample.

The benchmark also reports absolute selective-correction AUC and the added uncertainty-estimator
parameter count. Parameter count is used as a machine-independent constraint
metric in place of wall-clock timing, which depends on the assigned GPU.

For segmentation uncertainty, the evaluator follows the SAM evaluation protocol
used by the paper: candidate proposals are emitted by the method and the
evaluator selects the best proposal by recomputed COCO IoU. For prompt
uncertainty, the input prompt is the foreground pixel nearest the object-mask
centroid and the refined prompt is eight deterministic positive points sampled
from the ground-truth mask, following the paper's prompt-refinement protocol.
For model uncertainty, the evaluator measures whether an uncertainty score from
the Tiny backbone ranks cases where replacing the Tiny proposal with the best
Large-backbone proposal would improve IoU. These prompts, candidate masks, and
targets define the benchmark inputs; uncertainty scores are still supplied by
the method artifact.

The standard command is:

```bash
bash scripts/evaluate.sh outputs/usam_coco_large/predictions.jsonl scoring/scores.json
```
