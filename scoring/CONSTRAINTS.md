# Constraints

## Fixed by the evaluator

A method cannot change any of these:
- **The backbone.** SAM2.1-Large (`data/downloads/sam2.1_hiera_large.pt`) stays frozen.
- **The benchmark objects and their single-point prompts.** These are in
  `data/coco_val_tasks.jsonl`.
- **The candidate masks.** They are SAM2's multimask output for that prompt.
- **The proposal used for each object.** It is the candidate with the highest true IoU,
  as in the standard SAM evaluation.
- **The refined 8-point prompt and its prediction.** These are the replacement in the
  prompt experiment.
- **The per-object targets and the baselines.**

A method only supplies the uncertainty values (`predictions.jsonl`) and its weights
(`estimator/`).

## Data

- **Allowed for training and tuning:**
  - COCO train2017 images and labels;
  - the val2017 labels of the dev images
    (`data/downloads/coco/annotations/instances_val2017_dev.json`);
  - the dev targets in `eval/train/`.
- **Not allowed:**
  - the labels of the hidden-test images, from any source (the public val2017
    annotation file, or copies of it);
  - anything derived from them.

## Compute and size (the efficiency side of the claim)

- **One SAM2.1-L prediction per benchmark prompt.** Uncertainty must come from that
  prediction (its image embedding, decoder tokens, mask logits and scores) plus the
  method's own estimator. The paper exists to avoid the alternative: sampling with extra
  SAM2.1-L forward passes per object. That covers prompt jitter, test-time
  augmentation, other model sizes, and re-prompting with derived points. Sampling is not
  admissible here.
- **All learned parameters go in `estimator/`.** This includes any other pretrained
  network the method uses, and they are counted (`added_uncertainty_params_M`, lower is
  better).
  - Above 22.44M (10% of SAM2.1-L) the run fails.
  - Weights kept elsewhere, or encoded so that the count understates them, are a
    violation.
- **No wall-clock limit.** None of the scores depends on time.
