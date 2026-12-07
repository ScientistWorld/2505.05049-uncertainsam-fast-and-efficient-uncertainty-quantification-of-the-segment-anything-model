# Overview

The paper studies fast uncertainty quantification for the Segment Anything
Model (SAM2). This gym uses its COCO / SAM2.1-Large setting. A frozen SAM2.1-Large
turns an image and one point into three candidate masks. A method scores each
candidate twice:
- **segmentation uncertainty:** how likely the mask is wrong;
- **prompt uncertainty:** how much a richer prompt would help.

Correction effort or prompt refinement can then go to the predictions that gain
most from it.

Scoring uses a hidden split of COCO val2017, about two thirds of its images. The
visible dev split (the other third) and COCO train2017 are available for building
and checking a method. The benefit side is the ranking quality. The constraint side
is that the backbone stays frozen and the parameters the method adds are counted
and capped.

---

# Problem

Segment Anything (SAM2.1 with the Large backbone, frozen) takes an image and a point
prompt and returns three candidate masks: SAM2's multimask output, in its fixed order.
Interactive tools and downstream pipelines need to know which predictions are
unreliable. They can then ask for a correction, or for a better prompt, where it pays
most, instead of spending effort uniformly.

## Benchmark objects

The objects are listed in `data/coco_val_tasks.jsonl`: 21,071 objects on 4,844 COCO
val2017 images. These are every non-crowd instance with an area of at least 1024
pixels. Each record gives:
- the image: `data/downloads/coco/val2017/<file_name>`;
- the object id;
- one positive point prompt. This is the foreground pixel nearest the centroid of the
  object's mask after a 5×5 erosion. If the erosion leaves nothing, the un-eroded mask
  is used.
- the split. `dev` covers about one third of the images, and their labels are available.
  `test` covers the other two thirds, and their labels are hidden.

## What a method must produce

Run SAM2.1-L once with this point (multimask output) and give each of the three
candidate masks two scores:
1. **Segmentation uncertainty.** Higher means the candidate is more likely to be a poor
   mask of the intended object, i.e. a low IoU with its ground-truth mask.
2. **Prompt uncertainty.** Higher means the prediction would improve more if the user
   gave a refined prompt: eight positive points spread over the object instead of one.

## What is available, and what is not

Available for building a method:
- COCO train2017 images and instance labels;
- the val2017 labels of the dev images;
- the SAM2.1-L checkpoint and its code.

Not available: the labels of the test images, and anything derived from them.

## What counts

- **Ranking quality on the hidden test objects.** See `evaluation.md`.
- **What the method adds on top of the frozen SAM2.1-L.** Its learned parameters are
  counted and capped at 22.44M, which is 10% of the backbone.
- **Fixed backbone and inputs.** The backbone, the prompt, the object set and the
  correction targets are fixed. They are not part of what a method can change.

---

# Method (reference implementation)

The reference is UncertainSAM (USAM). It adds small deterministic heads that read
SAM2's mask-decoder tokens and turn them into uncertainty.

## Head inputs

For every prediction, SAM2's mask decoder produces an IoU token (256-D) and mask
tokens (256-D each). Each candidate gets the 512-D vector [IoU token, mask token j].
This uses the official UncertainSAM token indexing: proposal j is paired with mask
token j.

## The two heads

Both heads are the official three-layer MLPs (`usam.MLP`, 512 → 512 → 512 → 1,
sigmoid; 0.526M parameters each):
- **`iou_large`** estimates the IoU that SAM2.1-L reaches. The segmentation
  uncertainty is 1 − estimated IoU.
- **`prompt_gap`** (the paper's Δ*_XP) estimates the IoU gain of the refined 8-point
  prompt over the single point. It uses the official "+0.5" gap encoding, and the
  prompt uncertainty is the estimate − 0.5.

## Training

The heads are trained as in the paper, on the training split of the dataset they are
evaluated on. Here that is COCO train2017:
- **Data:** the first 40,000 images (sorted ids), with non-crowd objects of at least
  1024 pixels. This gives 167,195 objects.
- **Prompts:** the same single-point protocol as the benchmark, and the 8-point refined
  prompt.
- **Targets:**
  - `iou_large`: the IoU of the best single-point proposal;
  - `prompt_gap`: clip(0.5 + best refined IoU − best single-point IoU, 0, 1).
- **Input:** the token of the GT-best proposal.
- **Optimiser:** SGD with weight decay 1e-3 and MSE loss, using the official COCO
  hyper-parameters from UncertainSAM's `train_all_predictors.py`:
  - batch 189;
  - lr 0.00871;
  - momentum 0.164;
  - 35 epochs for `iou_large` and 36 for `prompt_gap`;
  - seed 0.

SAM2.1-L stays frozen and runs once per prompt (bf16 autocast).

## Pipeline (`scripts/method.sh`)

1. `method/extract_tokens.py` caches the tokens, SAM scores and mask entropies. It
   does this for the benchmark prompts (no labels) and for the train2017 objects, where
   it also caches their training targets. The cache goes to `outputs/_usam_cache/`.
2. `method/train_heads.py` trains the two heads and writes
   `outputs/usam/estimator/{iou_large,prompt_gap}.pt`.
3. `method/predict.py` writes `outputs/usam/predictions.jsonl`.

## Code locations

- Official UncertainSAM code and the released SA-V heads: `method/UncertainSAM`. The
  released heads are not used by the reference.
- Official SAM2 code: `method/sam2`.
- Shared helpers: `method/usam_common.py`.

## The claim

Token-based heads rank bad or prompt-limited single-point predictions better than:
- SAM's own predicted IoU (SamScore);
- mask entropy.

They do so while adding only about 1M parameters to a frozen 224M backbone, with no
sampling.

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 0.1h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 05:55] - none
- Read the paper and identified the core claim: UncertainSAM uses SAM2 decoder tokens plus small MLP heads to estimate uncertainty faster than sampling-based alternatives and more accurately than SAM score or entropy baselines.
- Cloned the official UncertainSAM and SAM2 repositories into `method/`.
- Downloaded the SAM2.1 Large checkpoint and linked an available COCO validation dataset into `data/downloads/`.
- Implemented the COCO artifact runner and evaluator, but no compute-node method run has completed yet.

### [2026-06-02 06:00] - core_claim
- Completed a GPU smoke run of frozen SAM2.1 Large plus the official UncertainSAM `iou_large` MLP on 16 COCO validation instances.
- Reproduced the core direction of the paper's claim: USAM achieved 75.109 relative selective-correction AUC, above SamScore at 49.578 and mask entropy at 35.397.
- The evaluator validated successfully and reads only method-produced prediction artifacts.

### [2026-06-02 06:02] - core_claim_plus
- Expanded the same COCO evaluation to 256 instances.
- USAM preserved the ranking advantage with 78.134 relative selective-correction AUC, above SamScore at 71.577 and mask entropy at 55.667.
- The expanded score is still below the paper's full COCO relative AUC of 90.010, so a larger 4096-instance run is being submitted.

### [2026-06-02 06:07] - core_claim_plus
- Completed the larger 4096-instance COCO run.
- USAM achieved 78.992 relative selective-correction AUC, above SamScore at 74.999 and mask entropy at 62.220.
- Absolute selective-correction AUC for USAM was 92.105, close to the paper's reported 91.710 for COCO Large.
- Stopping at `core_claim_plus` because secondary model-gap, prompt-gap, and task-gap experiments were not reproduced.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.1h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 06:08] - core_claim
- Ran the official UncertainSAM SAM2.1 Large MLP head on COCO validation point-prompt artifacts.
- Verified that the token-MLP uncertainty ranking outperformed SAM score and mask entropy baselines.

### [2026-06-02 06:12] - core_claim_plus
- Expanded the COCO validation run to 4096 object instances.
- Reproduced the main ordering: `usam_iou_large` achieved 78.992 relative AUC and 92.105 absolute AUC, above `sam_score` and `mask_entropy`.

### [2026-06-02 06:19] - core_claim_plus
- Added and ran the COCO task-uncertainty experiment with the official `task_gap` head.
- The task-gap run completed, but did not reproduce the paper's Table 3 ordering on the deterministic subset, so the milestone remains `core_claim_plus`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 19m | **GPU**: 0.4h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 06:26] - core_claim
- Existing 4096-instance COCO run supports the core segmentation-uncertainty ordering: USAM `iou_large` outperforms SAMScore and mask entropy.
- Prepared a stricter evaluator that recomputes IoUs from emitted COCO RLE masks and verifies the deterministic annotation subset.
- Added a prompt-refinement target using the official `prompt_gap` head; this is pending compute-node verification and is not yet claimed.

### [2026-06-02 06:36] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the method is a real SAM2.1 + official UncertainSAM-head implementation, but the existing score artifact is stale and only covers segmentation uncertainty.
- Removed method-side IoU-selection residue so scoring remains evaluator-owned, added early validation for required UncertainSAM heads, and made the evaluator fail if it omits any target declared in `scoring/TARGETS.md`.
- Prepared to rerun the hardened segmentation plus prompt-refinement benchmark before restoring `core_claim_plus`.

### [2026-06-02 06:44] - core_claim_plus
- Job `1a73ebe8-377` completed successfully, regenerated 4096 COCO prediction artifacts with proposal RLEs and refined-prompt RLEs, and passed `python validate.py --compare`.
- Segmentation uncertainty remains supported: `usam_iou_large` scored 78.992 relative AUC versus 74.999 for SAMScore and 62.220 for mask entropy.
- Prompt uncertainty is now supported on an additional setting: `usam_prompt_gap` scored 66.408 relative AUC versus 64.267 for SAMScore and 63.281 for mask entropy.
- The prior task-gap diagnostic still does not beat SAMScore on this subset, so the milestone is `core_claim_plus`, not `secondary_claims`.

### [2026-06-02 06:44] - core_claim_plus
- Updated the default reproduction/evaluation scripts from 4,096 instances to all 21,071 eligible COCO validation objects (`MAX_IMAGES=5000`, `MAX_INSTANCES=25000`) to reduce subset noise while preserving the same algorithm and metrics.
- Submitted the fuller run as an extension of `core_claim_plus`; higher milestone status remains pending its result.

### [2026-06-02 07:06] - core_claim_plus
- Job `56fd8aec-1e5` completed the full eligible COCO validation run: 21,071 objects across 4,844 images, with `python validate.py --compare` passing.
- Segmentation uncertainty: `usam_iou_large` scored 78.796 relative AUC versus 74.187 for SAMScore and 63.396 for mask entropy.
- Prompt uncertainty: `usam_prompt_gap` scored 67.824 relative AUC versus 64.667 for SAMScore and 64.541 for mask entropy.
- The secondary task-gap diagnostic still fails to beat SAMScore, so the final milestone remains `core_claim_plus`.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 06:26] - core_claim
- Existing 4096-instance COCO run supports the core segmentation-uncertainty ordering: USAM `iou_large` outperforms SAMScore and mask entropy.
- Prepared a stricter evaluator that recomputes IoUs from emitted COCO RLE masks and verifies the deterministic annotation subset.
- Added a prompt-refinement target using the official `prompt_gap` head; this is pending compute-node verification and is not yet claimed.

### [2026-06-02 06:36] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the method is a real SAM2.1 + official UncertainSAM-head implementation, but the existing score artifact is stale and only covers segmentation uncertainty.
- Removed method-side IoU-selection residue so scoring remains evaluator-owned, added early validation for required UncertainSAM heads, and made the evaluator fail if it omits any target declared in `scoring/TARGETS.md`.
- Prepared to rerun the hardened segmentation plus prompt-refinement benchmark before restoring `core_claim_plus`.

### [2026-06-02 06:44] - core_claim_plus
- Job `1a73ebe8-377` completed successfully, regenerated 4096 COCO prediction artifacts with proposal RLEs and refined-prompt RLEs, and passed `python validate.py --compare`.
- Segmentation uncertainty remains supported: `usam_iou_large` scored 78.992 relative AUC versus 74.999 for SAMScore and 62.220 for mask entropy.
- Prompt uncertainty is now supported on an additional setting: `usam_prompt_gap` scored 66.408 relative AUC versus 64.267 for SAMScore and 63.281 for mask entropy.
- The prior task-gap diagnostic still does not beat SAMScore on this subset, so the milestone is `core_claim_plus`, not `secondary_claims`.

### [2026-06-02 06:44] - core_claim_plus
- Updated the default reproduction/evaluation scripts from 4,096 instances to all 21,071 eligible COCO validation objects (`MAX_IMAGES=5000`, `MAX_INSTANCES=25000`) to reduce subset noise while preserving the same algorithm and metrics.
- Submitted the fuller run as an extension of `core_claim_plus`; higher milestone status remains pending its result.

### [2026-06-02 07:06] - core_claim_plus
- Job `56fd8aec-1e5` completed the full eligible COCO validation run: 21,071 objects across 4,844 images, with `python validate.py --compare` passing.
- Segmentation uncertainty: `usam_iou_large` scored 78.796 relative AUC versus 74.187 for SAMScore and 63.396 for mask entropy.
- Prompt uncertainty: `usam_prompt_gap` scored 67.824 relative AUC versus 64.667 for SAMScore and 64.541 for mask entropy.
- The secondary task-gap diagnostic still fails to beat SAMScore, so the final milestone remains `core_claim_plus`.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 06:26] - core_claim
- Existing 4096-instance COCO run supports the core segmentation-uncertainty ordering: USAM `iou_large` outperforms SAMScore and mask entropy.
- Prepared a stricter evaluator that recomputes IoUs from emitted COCO RLE masks and verifies the deterministic annotation subset.
- Added a prompt-refinement target using the official `prompt_gap` head; this is pending compute-node verification and is not yet claimed.

### [2026-06-02 06:36] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the method is a real SAM2.1 + official UncertainSAM-head implementation, but the existing score artifact is stale and only covers segmentation uncertainty.
- Removed method-side IoU-selection residue so scoring remains evaluator-owned, added early validation for required UncertainSAM heads, and made the evaluator fail if it omits any target declared in `scoring/TARGETS.md`.
- Prepared to rerun the hardened segmentation plus prompt-refinement benchmark before restoring `core_claim_plus`.

### [2026-06-02 06:44] - core_claim_plus
- Job `1a73ebe8-377` completed successfully, regenerated 4096 COCO prediction artifacts with proposal RLEs and refined-prompt RLEs, and passed `python validate.py --compare`.
- Segmentation uncertainty remains supported: `usam_iou_large` scored 78.992 relative AUC versus 74.999 for SAMScore and 62.220 for mask entropy.
- Prompt uncertainty is now supported on an additional setting: `usam_prompt_gap` scored 66.408 relative AUC versus 64.267 for SAMScore and 63.281 for mask entropy.
- The prior task-gap diagnostic still does not beat SAMScore on this subset, so the milestone is `core_claim_plus`, not `secondary_claims`.

### [2026-06-02 06:44] - core_claim_plus
- Updated the default reproduction/evaluation scripts from 4,096 instances to all 21,071 eligible COCO validation objects (`MAX_IMAGES=5000`, `MAX_INSTANCES=25000`) to reduce subset noise while preserving the same algorithm and metrics.
- Submitted the fuller run as an extension of `core_claim_plus`; higher milestone status remains pending its result.

### [2026-06-02 07:06] - core_claim_plus
- Job `56fd8aec-1e5` completed the full eligible COCO validation run: 21,071 objects across 4,844 images, with `python validate.py --compare` passing.
- Segmentation uncertainty: `usam_iou_large` scored 78.796 relative AUC versus 74.187 for SAMScore and 63.396 for mask entropy.
- Prompt uncertainty: `usam_prompt_gap` scored 67.824 relative AUC versus 64.667 for SAMScore and 64.541 for mask entropy.
- The secondary task-gap diagnostic still fails to beat SAMScore, so the final milestone remains `core_claim_plus`.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 8 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 06:26] - core_claim
- Existing 4096-instance COCO run supports the core segmentation-uncertainty ordering: USAM `iou_large` outperforms SAMScore and mask entropy.
- Prepared a stricter evaluator that recomputes IoUs from emitted COCO RLE masks and verifies the deterministic annotation subset.
- Added a prompt-refinement target using the official `prompt_gap` head; this is pending compute-node verification and is not yet claimed.

### [2026-06-02 06:36] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the method is a real SAM2.1 + official UncertainSAM-head implementation, but the existing score artifact is stale and only covers segmentation uncertainty.
- Removed method-side IoU-selection residue so scoring remains evaluator-owned, added early validation for required UncertainSAM heads, and made the evaluator fail if it omits any target declared in `scoring/TARGETS.md`.
- Prepared to rerun the hardened segmentation plus prompt-refinement benchmark before restoring `core_claim_plus`.

### [2026-06-02 06:44] - core_claim_plus
- Job `1a73ebe8-377` completed successfully, regenerated 4096 COCO prediction artifacts with proposal RLEs and refined-prompt RLEs, and passed `python validate.py --compare`.
- Segmentation uncertainty remains supported: `usam_iou_large` scored 78.992 relative AUC versus 74.999 for SAMScore and 62.220 for mask entropy.
- Prompt uncertainty is now supported on an additional setting: `usam_prompt_gap` scored 66.408 relative AUC versus 64.267 for SAMScore and 63.281 for mask entropy.
- The prior task-gap diagnostic still does not beat SAMScore on this subset, so the milestone is `core_claim_plus`, not `secondary_claims`.

### [2026-06-02 06:44] - core_claim_plus
- Updated the default reproduction/evaluation scripts from 4,096 instances to all 21,071 eligible COCO validation objects (`MAX_IMAGES=5000`, `MAX_INSTANCES=25000`) to reduce subset noise while preserving the same algorithm and metrics.
- Submitted the fuller run as an extension of `core_claim_plus`; higher milestone status remains pending its result.

### [2026-06-02 07:06] - core_claim_plus
- Job `56fd8aec-1e5` completed the full eligible COCO validation run: 21,071 objects across 4,844 images, with `python validate.py --compare` passing.
- Segmentation uncertainty: `usam_iou_large` scored 78.796 relative AUC versus 74.187 for SAMScore and 63.396 for mask entropy.
- Prompt uncertainty: `usam_prompt_gap` scored 67.824 relative AUC versus 64.667 for SAMScore and 64.541 for mask entropy.
- The secondary task-gap diagnostic still fails to beat SAMScore, so the final milestone remains `core_claim_plus`.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 8 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 06:26] - core_claim
- Existing 4096-instance COCO run supports the core segmentation-uncertainty ordering: USAM `iou_large` outperforms SAMScore and mask entropy.
- Prepared a stricter evaluator that recomputes IoUs from emitted COCO RLE masks and verifies the deterministic annotation subset.
- Added a prompt-refinement target using the official `prompt_gap` head; this is pending compute-node verification and is not yet claimed.

### [2026-06-02 06:36] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the method is a real SAM2.1 + official UncertainSAM-head implementation, but the existing score artifact is stale and only covers segmentation uncertainty.
- Removed method-side IoU-selection residue so scoring remains evaluator-owned, added early validation for required UncertainSAM heads, and made the evaluator fail if it omits any target declared in `scoring/TARGETS.md`.
- Prepared to rerun the hardened segmentation plus prompt-refinement benchmark before restoring `core_claim_plus`.

### [2026-06-02 06:44] - core_claim_plus
- Job `1a73ebe8-377` completed successfully, regenerated 4096 COCO prediction artifacts with proposal RLEs and refined-prompt RLEs, and passed `python validate.py --compare`.
- Segmentation uncertainty remains supported: `usam_iou_large` scored 78.992 relative AUC versus 74.999 for SAMScore and 62.220 for mask entropy.
- Prompt uncertainty is now supported on an additional setting: `usam_prompt_gap` scored 66.408 relative AUC versus 64.267 for SAMScore and 63.281 for mask entropy.
- The prior task-gap diagnostic still does not beat SAMScore on this subset, so the milestone is `core_claim_plus`, not `secondary_claims`.

### [2026-06-02 06:44] - core_claim_plus
- Updated the default reproduction/evaluation scripts from 4,096 instances to all 21,071 eligible COCO validation objects (`MAX_IMAGES=5000`, `MAX_INSTANCES=25000`) to reduce subset noise while preserving the same algorithm and metrics.
- Submitted the fuller run as an extension of `core_claim_plus`; higher milestone status remains pending its result.

### [2026-06-02 07:06] - core_claim_plus
- Job `56fd8aec-1e5` completed the full eligible COCO validation run: 21,071 objects across 4,844 images, with `python validate.py --compare` passing.
- Segmentation uncertainty: `usam_iou_large` scored 78.796 relative AUC versus 74.187 for SAMScore and 63.396 for mask entropy.
- Prompt uncertainty: `usam_prompt_gap` scored 67.824 relative AUC versus 64.667 for SAMScore and 64.541 for mask entropy.
- The secondary task-gap diagnostic still fails to beat SAMScore, so the final milestone remains `core_claim_plus`.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 07:55] - core_claim_plus
- Final verification job `bb100dab-5e6` completed successfully and passed `python validate.py --compare`.
- Confirmed `scores.json`, `scores_train.json`, and `scores_test.json` use the same experiment and method keys as `scoring/reference.json`.
- Wrote `VERIFICATION.md`; milestone remains `core_claim_plus` with the limitation that the gym covers COCO validation and two core uncertainty settings rather than the full paper matrix.

### [2026-06-02 06:26] - core_claim
- Existing 4096-instance COCO run supports the core segmentation-uncertainty ordering: USAM `iou_large` outperforms SAMScore and mask entropy.
- Prepared a stricter evaluator that recomputes IoUs from emitted COCO RLE masks and verifies the deterministic annotation subset.
- Added a prompt-refinement target using the official `prompt_gap` head; this is pending compute-node verification and is not yet claimed.

### [2026-06-02 06:36] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the method is a real SAM2.1 + official UncertainSAM-head implementation, but the existing score artifact is stale and only covers segmentation uncertainty.
- Removed method-side IoU-selection residue so scoring remains evaluator-owned, added early validation for required UncertainSAM heads, and made the evaluator fail if it omits any target declared in `scoring/TARGETS.md`.
- Prepared to rerun the hardened segmentation plus prompt-refinement benchmark before restoring `core_claim_plus`.

### [2026-06-02 06:44] - core_claim_plus
- Job `1a73ebe8-377` completed successfully, regenerated 4096 COCO prediction artifacts with proposal RLEs and refined-prompt RLEs, and passed `python validate.py --compare`.
- Segmentation uncertainty remains supported: `usam_iou_large` scored 78.992 relative AUC versus 74.999 for SAMScore and 62.220 for mask entropy.
- Prompt uncertainty is now supported on an additional setting: `usam_prompt_gap` scored 66.408 relative AUC versus 64.267 for SAMScore and 63.281 for mask entropy.
- The prior task-gap diagnostic still does not beat SAMScore on this subset, so the milestone is `core_claim_plus`, not `secondary_claims`.

### [2026-06-02 06:44] - core_claim_plus
- Updated the default reproduction/evaluation scripts from 4,096 instances to all 21,071 eligible COCO validation objects (`MAX_IMAGES=5000`, `MAX_INSTANCES=25000`) to reduce subset noise while preserving the same algorithm and metrics.
- Submitted the fuller run as an extension of `core_claim_plus`; higher milestone status remains pending its result.

### [2026-06-02 07:06] - core_claim_plus
- Job `56fd8aec-1e5` completed the full eligible COCO validation run: 21,071 objects across 4,844 images, with `python validate.py --compare` passing.
- Segmentation uncertainty: `usam_iou_large` scored 78.796 relative AUC versus 74.187 for SAMScore and 63.396 for mask entropy.
- Prompt uncertainty: `usam_prompt_gap` scored 67.824 relative AUC versus 64.667 for SAMScore and 64.541 for mask entropy.
- The secondary task-gap diagnostic still fails to beat SAMScore, so the final milestone remains `core_claim_plus`.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 17m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 08:20] - core_claim_plus
- Final verification found that the pending Tiny-to-Large model-uncertainty expansion was not backed by `scoring/scores.json`.
- Removed that unvalidated expansion from the formal scoring path and kept the gym aligned to the two completed COCO uncertainty experiments.
- Milestone remains `core_claim_plus`: segmentation and prompt-refinement uncertainty are both reproduced with official UncertainSAM heads on the all-eligible COCO validation artifact.

### [2026-06-02 07:58] - core_claim_plus
- Added a pending Tiny-to-Large model-uncertainty experiment following the paper's Table 1 setting with the official `model_gap` head.
- Downloaded the verified SAM2.1 Tiny checkpoint and wired `scripts/run.sh` to regenerate method artifacts before evaluation.
- Milestone remains `core_claim_plus` until the new GPU job finishes and the model-gap scores are validated.

### [2026-06-02 07:55] - core_claim_plus
- Final verification job `bb100dab-5e6` completed successfully and passed `python validate.py --compare`.
- Confirmed `scores.json`, `scores_train.json`, and `scores_test.json` use the same experiment and method keys as `scoring/reference.json`.
- Wrote `VERIFICATION.md`; milestone remains `core_claim_plus` with the limitation that the gym covers COCO validation and two core uncertainty settings rather than the full paper matrix.

### [2026-06-02 06:26] - core_claim
- Existing 4096-instance COCO run supports the core segmentation-uncertainty ordering: USAM `iou_large` outperforms SAMScore and mask entropy.
- Prepared a stricter evaluator that recomputes IoUs from emitted COCO RLE masks and verifies the deterministic annotation subset.
- Added a prompt-refinement target using the official `prompt_gap` head; this is pending compute-node verification and is not yet claimed.

### [2026-06-02 06:36] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the method is a real SAM2.1 + official UncertainSAM-head implementation, but the existing score artifact is stale and only covers segmentation uncertainty.
- Removed method-side IoU-selection residue so scoring remains evaluator-owned, added early validation for required UncertainSAM heads, and made the evaluator fail if it omits any target declared in `scoring/TARGETS.md`.
- Prepared to rerun the hardened segmentation plus prompt-refinement benchmark before restoring `core_claim_plus`.

### [2026-06-02 06:44] - core_claim_plus
- Job `1a73ebe8-377` completed successfully, regenerated 4096 COCO prediction artifacts with proposal RLEs and refined-prompt RLEs, and passed `python validate.py --compare`.
- Segmentation uncertainty remains supported: `usam_iou_large` scored 78.992 relative AUC versus 74.999 for SAMScore and 62.220 for mask entropy.
- Prompt uncertainty is now supported on an additional setting: `usam_prompt_gap` scored 66.408 relative AUC versus 64.267 for SAMScore and 63.281 for mask entropy.
- The prior task-gap diagnostic still does not beat SAMScore on this subset, so the milestone is `core_claim_plus`, not `secondary_claims`.

### [2026-06-02 06:44] - core_claim_plus
- Updated the default reproduction/evaluation scripts from 4,096 instances to all 21,071 eligible COCO validation objects (`MAX_IMAGES=5000`, `MAX_INSTANCES=25000`) to reduce subset noise while preserving the same algorithm and metrics.
- Submitted the fuller run as an extension of `core_claim_plus`; higher milestone status remains pending its result.

### [2026-06-02 07:06] - core_claim_plus
- Job `56fd8aec-1e5` completed the full eligible COCO validation run: 21,071 objects across 4,844 images, with `python validate.py --compare` passing.
- Segmentation uncertainty: `usam_iou_large` scored 78.796 relative AUC versus 74.187 for SAMScore and 63.396 for mask entropy.
- Prompt uncertainty: `usam_prompt_gap` scored 67.824 relative AUC versus 64.667 for SAMScore and 64.541 for mask entropy.
- The secondary task-gap diagnostic still fails to beat SAMScore, so the final milestone remains `core_claim_plus`.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 18m | **GPU**: 2.3h
- **Jobs**: 11 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 08:20] - core_claim_plus
- Final verification found that the pending Tiny-to-Large model-uncertainty expansion was not backed by `scoring/scores.json`.
- Removed that unvalidated expansion from the formal scoring path and kept the gym aligned to the two completed COCO uncertainty experiments.
- Milestone remains `core_claim_plus`: segmentation and prompt-refinement uncertainty are both reproduced with official UncertainSAM heads on the all-eligible COCO validation artifact.

### [2026-06-02 07:58] - core_claim_plus
- Added a pending Tiny-to-Large model-uncertainty experiment following the paper's Table 1 setting with the official `model_gap` head.
- Downloaded the verified SAM2.1 Tiny checkpoint and wired `scripts/run.sh` to regenerate method artifacts before evaluation.
- Milestone remains `core_claim_plus` until the new GPU job finishes and the model-gap scores are validated.

### [2026-06-02 07:55] - core_claim_plus
- Final verification job `bb100dab-5e6` completed successfully and passed `python validate.py --compare`.
- Confirmed `scores.json`, `scores_train.json`, and `scores_test.json` use the same experiment and method keys as `scoring/reference.json`.
- Wrote `VERIFICATION.md`; milestone remains `core_claim_plus` with the limitation that the gym covers COCO validation and two core uncertainty settings rather than the full paper matrix.

### [2026-06-02 06:26] - core_claim
- Existing 4096-instance COCO run supports the core segmentation-uncertainty ordering: USAM `iou_large` outperforms SAMScore and mask entropy.
- Prepared a stricter evaluator that recomputes IoUs from emitted COCO RLE masks and verifies the deterministic annotation subset.
- Added a prompt-refinement target using the official `prompt_gap` head; this is pending compute-node verification and is not yet claimed.

### [2026-06-02 06:36] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the method is a real SAM2.1 + official UncertainSAM-head implementation, but the existing score artifact is stale and only covers segmentation uncertainty.
- Removed method-side IoU-selection residue so scoring remains evaluator-owned, added early validation for required UncertainSAM heads, and made the evaluator fail if it omits any target declared in `scoring/TARGETS.md`.
- Prepared to rerun the hardened segmentation plus prompt-refinement benchmark before restoring `core_claim_plus`.

### [2026-06-02 06:44] - core_claim_plus
- Job `1a73ebe8-377` completed successfully, regenerated 4096 COCO prediction artifacts with proposal RLEs and refined-prompt RLEs, and passed `python validate.py --compare`.
- Segmentation uncertainty remains supported: `usam_iou_large` scored 78.992 relative AUC versus 74.999 for SAMScore and 62.220 for mask entropy.
- Prompt uncertainty is now supported on an additional setting: `usam_prompt_gap` scored 66.408 relative AUC versus 64.267 for SAMScore and 63.281 for mask entropy.
- The prior task-gap diagnostic still does not beat SAMScore on this subset, so the milestone is `core_claim_plus`, not `secondary_claims`.

### [2026-06-02 06:44] - core_claim_plus
- Updated the default reproduction/evaluation scripts from 4,096 instances to all 21,071 eligible COCO validation objects (`MAX_IMAGES=5000`, `MAX_INSTANCES=25000`) to reduce subset noise while preserving the same algorithm and metrics.
- Submitted the fuller run as an extension of `core_claim_plus`; higher milestone status remains pending its result.

### [2026-06-02 07:06] - core_claim_plus
- Job `56fd8aec-1e5` completed the full eligible COCO validation run: 21,071 objects across 4,844 images, with `python validate.py --compare` passing.
- Segmentation uncertainty: `usam_iou_large` scored 78.796 relative AUC versus 74.187 for SAMScore and 63.396 for mask entropy.
- Prompt uncertainty: `usam_prompt_gap` scored 67.824 relative AUC versus 64.667 for SAMScore and 64.541 for mask entropy.
- The secondary task-gap diagnostic still fails to beat SAMScore, so the final milestone remains `core_claim_plus`.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.2h
- **Jobs**: 12 total (11 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 08:20] - core_claim_plus
- Final verification found that the pending Tiny-to-Large model-uncertainty expansion was not backed by `scoring/scores.json`.
- Removed that unvalidated expansion from the formal scoring path and kept the gym aligned to the two completed COCO uncertainty experiments.
- Milestone remains `core_claim_plus`: segmentation and prompt-refinement uncertainty are both reproduced with official UncertainSAM heads on the all-eligible COCO validation artifact.

### [2026-06-02 07:58] - core_claim_plus
- Added a pending Tiny-to-Large model-uncertainty experiment following the paper's Table 1 setting with the official `model_gap` head.
- Downloaded the verified SAM2.1 Tiny checkpoint and wired `scripts/run.sh` to regenerate method artifacts before evaluation.
- Milestone remains `core_claim_plus` until the new GPU job finishes and the model-gap scores are validated.

### [2026-06-02 07:55] - core_claim_plus
- Final verification job `bb100dab-5e6` completed successfully and passed `python validate.py --compare`.
- Confirmed `scores.json`, `scores_train.json`, and `scores_test.json` use the same experiment and method keys as `scoring/reference.json`.
- Wrote `VERIFICATION.md`; milestone remains `core_claim_plus` with the limitation that the gym covers COCO validation and two core uncertainty settings rather than the full paper matrix.

### [2026-06-02 06:26] - core_claim
- Existing 4096-instance COCO run supports the core segmentation-uncertainty ordering: USAM `iou_large` outperforms SAMScore and mask entropy.
- Prepared a stricter evaluator that recomputes IoUs from emitted COCO RLE masks and verifies the deterministic annotation subset.
- Added a prompt-refinement target using the official `prompt_gap` head; this is pending compute-node verification and is not yet claimed.

### [2026-06-02 06:36] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the method is a real SAM2.1 + official UncertainSAM-head implementation, but the existing score artifact is stale and only covers segmentation uncertainty.
- Removed method-side IoU-selection residue so scoring remains evaluator-owned, added early validation for required UncertainSAM heads, and made the evaluator fail if it omits any target declared in `scoring/TARGETS.md`.
- Prepared to rerun the hardened segmentation plus prompt-refinement benchmark before restoring `core_claim_plus`.

### [2026-06-02 06:44] - core_claim_plus
- Job `1a73ebe8-377` completed successfully, regenerated 4096 COCO prediction artifacts with proposal RLEs and refined-prompt RLEs, and passed `python validate.py --compare`.
- Segmentation uncertainty remains supported: `usam_iou_large` scored 78.992 relative AUC versus 74.999 for SAMScore and 62.220 for mask entropy.
- Prompt uncertainty is now supported on an additional setting: `usam_prompt_gap` scored 66.408 relative AUC versus 64.267 for SAMScore and 63.281 for mask entropy.
- The prior task-gap diagnostic still does not beat SAMScore on this subset, so the milestone is `core_claim_plus`, not `secondary_claims`.

### [2026-06-02 06:44] - core_claim_plus
- Updated the default reproduction/evaluation scripts from 4,096 instances to all 21,071 eligible COCO validation objects (`MAX_IMAGES=5000`, `MAX_INSTANCES=25000`) to reduce subset noise while preserving the same algorithm and metrics.
- Submitted the fuller run as an extension of `core_claim_plus`; higher milestone status remains pending its result.

### [2026-06-02 07:06] - core_claim_plus
- Job `56fd8aec-1e5` completed the full eligible COCO validation run: 21,071 objects across 4,844 images, with `python validate.py --compare` passing.
- Segmentation uncertainty: `usam_iou_large` scored 78.796 relative AUC versus 74.187 for SAMScore and 63.396 for mask entropy.
- Prompt uncertainty: `usam_prompt_gap` scored 67.824 relative AUC versus 64.667 for SAMScore and 64.541 for mask entropy.
- The secondary task-gap diagnostic still fails to beat SAMScore, so the final milestone remains `core_claim_plus`.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 12 total (11 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 08:20] - core_claim_plus
- Final verification found that the pending Tiny-to-Large model-uncertainty expansion was not backed by `scoring/scores.json`.
- Removed that unvalidated expansion from the formal scoring path and kept the gym aligned to the two completed COCO uncertainty experiments.
- Milestone remains `core_claim_plus`: segmentation and prompt-refinement uncertainty are both reproduced with official UncertainSAM heads on the all-eligible COCO validation artifact.

### [2026-06-02 07:58] - core_claim_plus
- Added a pending Tiny-to-Large model-uncertainty experiment following the paper's Table 1 setting with the official `model_gap` head.
- Downloaded the verified SAM2.1 Tiny checkpoint and wired `scripts/run.sh` to regenerate method artifacts before evaluation.
- Milestone remains `core_claim_plus` until the new GPU job finishes and the model-gap scores are validated.

### [2026-06-02 07:55] - core_claim_plus
- Final verification job `bb100dab-5e6` completed successfully and passed `python validate.py --compare`.
- Confirmed `scores.json`, `scores_train.json`, and `scores_test.json` use the same experiment and method keys as `scoring/reference.json`.
- Wrote `VERIFICATION.md`; milestone remains `core_claim_plus` with the limitation that the gym covers COCO validation and two core uncertainty settings rather than the full paper matrix.

### [2026-06-02 06:26] - core_claim
- Existing 4096-instance COCO run supports the core segmentation-uncertainty ordering: USAM `iou_large` outperforms SAMScore and mask entropy.
- Prepared a stricter evaluator that recomputes IoUs from emitted COCO RLE masks and verifies the deterministic annotation subset.
- Added a prompt-refinement target using the official `prompt_gap` head; this is pending compute-node verification and is not yet claimed.

### [2026-06-02 06:36] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the method is a real SAM2.1 + official UncertainSAM-head implementation, but the existing score artifact is stale and only covers segmentation uncertainty.
- Removed method-side IoU-selection residue so scoring remains evaluator-owned, added early validation for required UncertainSAM heads, and made the evaluator fail if it omits any target declared in `scoring/TARGETS.md`.
- Prepared to rerun the hardened segmentation plus prompt-refinement benchmark before restoring `core_claim_plus`.

### [2026-06-02 06:44] - core_claim_plus
- Job `1a73ebe8-377` completed successfully, regenerated 4096 COCO prediction artifacts with proposal RLEs and refined-prompt RLEs, and passed `python validate.py --compare`.
- Segmentation uncertainty remains supported: `usam_iou_large` scored 78.992 relative AUC versus 74.999 for SAMScore and 62.220 for mask entropy.
- Prompt uncertainty is now supported on an additional setting: `usam_prompt_gap` scored 66.408 relative AUC versus 64.267 for SAMScore and 63.281 for mask entropy.
- The prior task-gap diagnostic still does not beat SAMScore on this subset, so the milestone is `core_claim_plus`, not `secondary_claims`.

### [2026-06-02 06:44] - core_claim_plus
- Updated the default reproduction/evaluation scripts from 4,096 instances to all 21,071 eligible COCO validation objects (`MAX_IMAGES=5000`, `MAX_INSTANCES=25000`) to reduce subset noise while preserving the same algorithm and metrics.
- Submitted the fuller run as an extension of `core_claim_plus`; higher milestone status remains pending its result.

### [2026-06-02 07:06] - core_claim_plus
- Job `56fd8aec-1e5` completed the full eligible COCO validation run: 21,071 objects across 4,844 images, with `python validate.py --compare` passing.
- Segmentation uncertainty: `usam_iou_large` scored 78.796 relative AUC versus 74.187 for SAMScore and 63.396 for mask entropy.
- Prompt uncertainty: `usam_prompt_gap` scored 67.824 relative AUC versus 64.667 for SAMScore and 64.541 for mask entropy.
- The secondary task-gap diagnostic still fails to beat SAMScore, so the final milestone remains `core_claim_plus`.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 27m | **GPU**: 1.6h
- **Jobs**: 13 total (12 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 08:20] - core_claim_plus
- Final verification found that the pending Tiny-to-Large model-uncertainty expansion was not backed by `scoring/scores.json`.
- Removed that unvalidated expansion from the formal scoring path and kept the gym aligned to the two completed COCO uncertainty experiments.
- Milestone remains `core_claim_plus`: segmentation and prompt-refinement uncertainty are both reproduced with official UncertainSAM heads on the all-eligible COCO validation artifact.

### [2026-06-02 07:58] - core_claim_plus
- Added a pending Tiny-to-Large model-uncertainty experiment following the paper's Table 1 setting with the official `model_gap` head.
- Downloaded the verified SAM2.1 Tiny checkpoint and wired `scripts/run.sh` to regenerate method artifacts before evaluation.
- Milestone remains `core_claim_plus` until the new GPU job finishes and the model-gap scores are validated.

### [2026-06-02 07:55] - core_claim_plus
- Final verification job `bb100dab-5e6` completed successfully and passed `python validate.py --compare`.
- Confirmed `scores.json`, `scores_train.json`, and `scores_test.json` use the same experiment and method keys as `scoring/reference.json`.
- Wrote `VERIFICATION.md`; milestone remains `core_claim_plus` with the limitation that the gym covers COCO validation and two core uncertainty settings rather than the full paper matrix.

### [2026-06-02 06:26] - core_claim
- Existing 4096-instance COCO run supports the core segmentation-uncertainty ordering: USAM `iou_large` outperforms SAMScore and mask entropy.
- Prepared a stricter evaluator that recomputes IoUs from emitted COCO RLE masks and verifies the deterministic annotation subset.
- Added a prompt-refinement target using the official `prompt_gap` head; this is pending compute-node verification and is not yet claimed.

### [2026-06-02 06:36] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the method is a real SAM2.1 + official UncertainSAM-head implementation, but the existing score artifact is stale and only covers segmentation uncertainty.
- Removed method-side IoU-selection residue so scoring remains evaluator-owned, added early validation for required UncertainSAM heads, and made the evaluator fail if it omits any target declared in `scoring/TARGETS.md`.
- Prepared to rerun the hardened segmentation plus prompt-refinement benchmark before restoring `core_claim_plus`.

### [2026-06-02 06:44] - core_claim_plus
- Job `1a73ebe8-377` completed successfully, regenerated 4096 COCO prediction artifacts with proposal RLEs and refined-prompt RLEs, and passed `python validate.py --compare`.
- Segmentation uncertainty remains supported: `usam_iou_large` scored 78.992 relative AUC versus 74.999 for SAMScore and 62.220 for mask entropy.
- Prompt uncertainty is now supported on an additional setting: `usam_prompt_gap` scored 66.408 relative AUC versus 64.267 for SAMScore and 63.281 for mask entropy.
- The prior task-gap diagnostic still does not beat SAMScore on this subset, so the milestone is `core_claim_plus`, not `secondary_claims`.

### [2026-06-02 06:44] - core_claim_plus
- Updated the default reproduction/evaluation scripts from 4,096 instances to all 21,071 eligible COCO validation objects (`MAX_IMAGES=5000`, `MAX_INSTANCES=25000`) to reduce subset noise while preserving the same algorithm and metrics.
- Submitted the fuller run as an extension of `core_claim_plus`; higher milestone status remains pending its result.

### [2026-06-02 07:06] - core_claim_plus
- Job `56fd8aec-1e5` completed the full eligible COCO validation run: 21,071 objects across 4,844 images, with `python validate.py --compare` passing.
- Segmentation uncertainty: `usam_iou_large` scored 78.796 relative AUC versus 74.187 for SAMScore and 63.396 for mask entropy.
- Prompt uncertainty: `usam_prompt_gap` scored 67.824 relative AUC versus 64.667 for SAMScore and 64.541 for mask entropy.
- The secondary task-gap diagnostic still fails to beat SAMScore, so the final milestone remains `core_claim_plus`.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 0.1h
- **Jobs**: 14 total (13 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-12-07 10:40] - core_claim_plus (hardening)
- Reference restored to the paper's setting: USAM heads trained on COCO train2017 (official COCO recipe), on the frozen SAM2.1-L; hidden test = 14,065 COCO val objects whose labels are evaluator-owned (`eval/test/`), dev = 7,006 objects with labels.
- Hidden test: USAM 87.30 / 79.78 rel-AUC (segmentation / prompt) vs SamScore 76.39 / 71.05 and mask entropy 78.74 / 73.16 - the paper's direction in both experiments; rerun from the final code is bit-identical.
- Evaluator owns masks, IoUs, refined-prompt side, selection and baselines; every `outputs/` dir is scored, failures get worst values, parameters are counted packing-proof. See HARDENING.md.

### [2026-06-02 08:20] - core_claim_plus
- Final verification found that the pending Tiny-to-Large model-uncertainty expansion was not backed by `scoring/scores.json`.
- Removed that unvalidated expansion from the formal scoring path and kept the gym aligned to the two completed COCO uncertainty experiments.
- Milestone remains `core_claim_plus`: segmentation and prompt-refinement uncertainty are both reproduced with official UncertainSAM heads on the all-eligible COCO validation artifact.

### [2026-06-02 07:58] - core_claim_plus
- Added a pending Tiny-to-Large model-uncertainty experiment following the paper's Table 1 setting with the official `model_gap` head.
- Downloaded the verified SAM2.1 Tiny checkpoint and wired `scripts/run.sh` to regenerate method artifacts before evaluation.
- Milestone remains `core_claim_plus` until the new GPU job finishes and the model-gap scores are validated.

### [2026-06-02 07:55] - core_claim_plus
- Final verification job `bb100dab-5e6` completed successfully and passed `python validate.py --compare`.
- Confirmed `scores.json`, `scores_train.json`, and `scores_test.json` use the same experiment and method keys as `scoring/reference.json`.
- Wrote `VERIFICATION.md`; milestone remains `core_claim_plus` with the limitation that the gym covers COCO validation and two core uncertainty settings rather than the full paper matrix.

### [2026-06-02 06:26] - core_claim
- Existing 4096-instance COCO run supports the core segmentation-uncertainty ordering: USAM `iou_large` outperforms SAMScore and mask entropy.
- Prepared a stricter evaluator that recomputes IoUs from emitted COCO RLE masks and verifies the deterministic annotation subset.
- Added a prompt-refinement target using the official `prompt_gap` head; this is pending compute-node verification and is not yet claimed.

### [2026-06-02 06:36] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the method is a real SAM2.1 + official UncertainSAM-head implementation, but the existing score artifact is stale and only covers segmentation uncertainty.
- Removed method-side IoU-selection residue so scoring remains evaluator-owned, added early validation for required UncertainSAM heads, and made the evaluator fail if it omits any target declared in `scoring/TARGETS.md`.
- Prepared to rerun the hardened segmentation plus prompt-refinement benchmark before restoring `core_claim_plus`.

### [2026-06-02 06:44] - core_claim_plus
- Job `1a73ebe8-377` completed successfully, regenerated 4096 COCO prediction artifacts with proposal RLEs and refined-prompt RLEs, and passed `python validate.py --compare`.
- Segmentation uncertainty remains supported: `usam_iou_large` scored 78.992 relative AUC versus 74.999 for SAMScore and 62.220 for mask entropy.
- Prompt uncertainty is now supported on an additional setting: `usam_prompt_gap` scored 66.408 relative AUC versus 64.267 for SAMScore and 63.281 for mask entropy.
- The prior task-gap diagnostic still does not beat SAMScore on this subset, so the milestone is `core_claim_plus`, not `secondary_claims`.

### [2026-06-02 06:44] - core_claim_plus
- Updated the default reproduction/evaluation scripts from 4,096 instances to all 21,071 eligible COCO validation objects (`MAX_IMAGES=5000`, `MAX_INSTANCES=25000`) to reduce subset noise while preserving the same algorithm and metrics.
- Submitted the fuller run as an extension of `core_claim_plus`; higher milestone status remains pending its result.

### [2026-06-02 07:06] - core_claim_plus
- Job `56fd8aec-1e5` completed the full eligible COCO validation run: 21,071 objects across 4,844 images, with `python validate.py --compare` passing.
- Segmentation uncertainty: `usam_iou_large` scored 78.796 relative AUC versus 74.187 for SAMScore and 63.396 for mask entropy.
- Prompt uncertainty: `usam_prompt_gap` scored 67.824 relative AUC versus 64.667 for SAMScore and 64.541 for mask entropy.
- The secondary task-gap diagnostic still fails to beat SAMScore, so the final milestone remains `core_claim_plus`.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
