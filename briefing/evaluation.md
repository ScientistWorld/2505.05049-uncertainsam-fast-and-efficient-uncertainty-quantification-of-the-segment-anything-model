# Evaluation

## What a method writes

Each method writes one directory, `outputs/<name>/`.
- **Every other sub-directory of `outputs/` is scored as a method.** Names starting
  with `_` or `.` are caches or scratch and are not scored. A directory without a
  complete artifact is scored as a failed run.
- `sam_score` and `mask_entropy` are reserved for the baselines.

The directory holds two things:
- **`predictions.jsonl`.** One line per benchmark object (dev and test):
  ```json
  {"object_id": 34646, "seg_uncertainty": [u0, u1, u2], "prompt_uncertainty": [g0, g1, g2]}
  ```
  There is one finite number per candidate mask, in SAM2's multimask order. Higher
  means less reliable, or more to gain from the refined prompt. Only the ranking of the
  values matters.
- **`estimator/`.** Every learned parameter the method adds on top of the frozen
  SAM2.1-L, including any other pretrained network it uses.
  - Accepted formats:
    - `.pt`, `.pth` or `.ckpt` files that load with `torch.load(weights_only=True)`;
    - `.npz` or `.npy` files without pickles;
    - `.safetensors`;
    - `.json`.
  - The directory must exist. It may be empty for a parameter-free method.

Nothing else is read from the method. The masks, the IoUs, the ground truth, the
refined-prompt predictions, the proposal selection and the baselines all belong to the
evaluator.

## How it is scored

For every object, the evaluator holds its own targets:
- the IoU of each of the three single-point candidates with the ground-truth mask;
- the IoU of SAM2.1-L's best candidate for a refined prompt. That prompt is eight
  positive points: the benchmark point plus seven farthest-point samples over the
  eroded ground-truth mask.
- SAM's own predicted IoU and the mask entropy of each candidate. These are the
  baselines.

As in the standard SAM evaluation, the object's prediction is the candidate with the
highest true IoU, and the method's score for that candidate is used.

| experiment | what is replaced, most uncertain first | curve |
|---|---|---|
| `coco_segmentation_uncertainty_large_subset` | the prediction's IoU by 1 (a perfect correction), in order of decreasing `seg_uncertainty` | mean IoU over correction fractions 0–100% |
| `coco_prompt_uncertainty_large_subset` | the single-point prediction by the refined-prompt prediction, in order of decreasing `prompt_uncertainty` | mean IoU over replacement fractions 0–100% |

Metrics of each experiment (prefix `selective_correction_` or `prompt_refinement_`):

| metric | meaning | better |
|---|---|---|
| `*_rel_auc` (primary) | AUC of the curve, normalised so 0 = the worst order and 100 = the oracle order of the per-object gains; ties count as a random order | higher |
| `*_auc` | absolute AUC, in IoU % | higher |
| `*_rank_corr` | Spearman correlation between the score and the per-object gain | higher |
| `*_top10_capture` | share of the oracle's top-10% gain that the method's top-10% captures | higher |
| `added_uncertainty_params_M` | parameters in `estimator/`, in millions (see below) | lower |

Parameters are counted in float32 equivalents:
- each array counts max(elements, bytes/4);
- strings and bytes count one per 4 bytes;
- other numbers count one each.

A run above 22.44M fails.

## Failures

A method directory fails if:
- an object is missing or appears twice;
- a field is missing;
- a value is non-numeric, NaN or infinite;
- `estimator/` is missing;
- an estimator file is unreadable or in an unsupported format;
- the parameters are over the cap.

A failed method gets the worst value of every metric in both experiments:
- rel-AUC 0;
- the worst-order AUC;
- Spearman −1;
- the worst top-10% capture;
- 22.44M parameters.

The score file is deleted before scoring. If the scorer itself crashes, every method
on disk gets these worst values. If `outputs/` holds no method at all, the default
method `usam` is written as failed.

## Splits and commands

- `bash scripts/evaluate_train.sh` writes `scoring/scores_train.json`. It scores the
  7,006 dev objects, whose labels are visible (`eval/train/dev_targets.json`).
- `bash scripts/evaluate_test.sh` writes `scoring/scores_test.json`. It scores the
  14,065 hidden-test objects, and is run by the hidden test.
- `bash scripts/evaluate.sh` runs both where available.

The scripts take no arguments and score every method directory in `outputs/`. They
write the two baselines next to every method. The two splits are disjoint by image and
are scored identically.
