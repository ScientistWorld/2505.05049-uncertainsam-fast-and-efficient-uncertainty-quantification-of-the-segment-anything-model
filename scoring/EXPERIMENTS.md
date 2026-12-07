# Experiments

Both experiments score the same hidden-test objects: 14,065 COCO val2017 objects on
about two thirds of the val images. The other third (7,006 objects, labels visible)
is the dev slice, scored the same way. In both experiments the single-point
prediction of a frozen SAM2.1-Large is fixed, and so is the evaluator's choice of the
candidate mask that represents each object. Only the method's ordering of the objects
differs between methods.

## coco_segmentation_uncertainty_large_subset (weight 0.6)

**Question:** can an uncertainty score find the objects whose mask is wrong, so that a
limited correction budget (a human fixing the mask) goes to the worst predictions first?

- **Procedure.** The objects are corrected to a perfect mask in the method's order, and
  the mean IoU is tracked over correction budgets of 0–100%. A good score lifts this
  curve early.
- **Primary metric.** The curve's area, normalised between the worst and the oracle
  ordering.
- **Supporting metrics.** The rank correlation with the true per-object error, and the
  share of the oracle's top-10% gain captured. They check that the whole ranking is
  sound, not only the area.
- **Baselines.** The segmentation model's own predicted IoU, and the entropy of its
  mask probabilities. These are what practitioners use today.

## coco_prompt_uncertainty_large_subset (weight 0.4)

**Question:** can an uncertainty score tell which single-point prompts are
insufficient, i.e. where asking the user for a richer prompt (eight points on the
object) would improve the result most?

- **Procedure.** Single-point predictions are swapped for the refined-prompt prediction
  in the method's order.
- **Metrics.** The same family as above, against the true per-object gain of the refined
  prompt. That gain can be zero or negative, so error-finding alone is not enough.
- **Baselines.** The same two.

## Constraint measured in both experiments

**`added_uncertainty_params_M`:** the size of everything the method adds on top of
the frozen segmentation model. It is counted from the method's declared weights, and
a run above 22.44M (10% of the backbone) fails. It keeps "better ranking" from being
bought with a much larger auxiliary model. The paper's claim is cheap uncertainty
that is better than the baselines, not just better uncertainty.
