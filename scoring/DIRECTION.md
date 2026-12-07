# Direction

**Goal.** Better uncertainty rankings for the masks the fixed pipeline produces. That
means rankings that find wrong masks earlier, and that find prompts worth refining
earlier, than the reference. The method must stay cheap: the frozen backbone, one
prediction per prompt, and a small counted estimator.

**Open directions.**
- Better use of the single prediction's internals: tokens, logits, image embedding,
  scores.
- Better training of the estimator on COCO train2017 and the dev labels: data, targets,
  objectives, ensembling within the parameter cap.
- Calibration across the three candidates.

**Not in scope.**
- Training a new segmenter, or changing the prompt, the object set, the candidate
  masks or the proposal selection.
- Sampling extra backbone passes.
- Using hidden-test labels in any form.
