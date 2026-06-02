# Design Notes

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

- I did not run Python evaluators or compute scores in this design-only pass. The next runner should verify that the hidden test slice is large enough after excluding train items and applying the second hash; it should be roughly half of the non-train half under the current deterministic filter.
- `prompt_refinement_top10_capture` can be sensitive if the refined-prompt top-decile gain denominator is small or contains many ties. The evaluator guards against zero denominators, but the next runner should inspect whether this metric saturates or becomes noisy.
- The evaluator still requires candidate uncertainty fields to be present on every scored record in a slice. That is intentional for a stable method interface, but future methods must emit complete per-proposal score arrays.
