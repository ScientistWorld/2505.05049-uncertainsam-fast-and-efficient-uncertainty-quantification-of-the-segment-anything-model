# Design Notes

> Historical note from an earlier iteration (old mask/RLE artifact, released SA-V heads); superseded by the hardened gym described in `HARDENING.md`, `briefing/` and `scoring/`.

Checked the existing train/test split, evaluator scripts, and `scoring/reference.json` against the anti-shortcut goal. The split was already artifact-based: both slices read method-produced prediction JSONL records and recompute IoU/ranking metrics, so the evaluation is not detached from the method.

Changes made:

- Added two ranking-triangulation metrics to both experiments in both slices: Spearman rank correlation against evaluator-recomputed target gain/error, and top-10% oracle-gain capture. These make it harder to optimize only the visible AUC curve while producing a brittle ranking.
- Updated `scoring/reference.json` so every metric has `higher_is_better`, `coefficient`, and `description`; reduced the absolute-AUC coefficient slightly to leave room for the new anti-shortcut ranking checks.
- Removed `evaluate_test.sh` / `eval/test/evaluate.py` dependence on `scoring/scores_train.json`. Test now discovers method fields from the prediction artifact through the same interface as train, making held-out scoring self-contained.
- Changed the held-out item selection to use a separate hidden test hash while excluding visible-train items. This avoids making test exactly the obvious complement of the visible split.
- Removed split seed/bucket diagnostics from emitted train/test score files. The visible train output still describes its slice size and data pool, but no longer writes avoidable split identifiers into scores.

Static checks run:

- `bash -n scripts/evaluate_train.sh`
- `bash -n scripts/evaluate_test.sh`
- Grepped for forbidden paper-agreement/runtime metrics in the split evaluators, scripts, and `scoring/reference.json`.
- Grepped for train/test cross-import leakage.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.

Runtime concerns for the runner iteration:

- Completed CPU scoring runs for both split slices. The final accepted run scored 10,558 train instances and 5,243 held-out test instances from `outputs/usam_coco_large/predictions.jsonl`.
- The first runtime pass showed that the evaluator emitted cross-task candidate fields not declared in `scoring/reference.json`. The scorer now filters each experiment to its declared benchmark methods and fails loudly if a required method field is missing.
- Final primary train/test scores are close but not identical: segmentation `usam_iou_large` selective-correction relative AUC is 79.449 train vs 78.140 test; prompt `usam_prompt_gap` prompt-refinement relative AUC is 67.813 train vs 67.729 test.
- The ranking-triangulation metrics did not saturate. For example, proposed top-10 capture is 62.130 train vs 60.524 test for segmentation and 36.390 train vs 35.798 test for prompt refinement.
- `python validate.py --post-design` passes after the final scoring run.
