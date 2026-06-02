# Overview

The paper studies fast uncertainty quantification for Segment Anything. Its
method, UncertainSAM, reads SAM2 mask-decoder token embeddings and applies
small MLP heads to estimate expected IoU or uncertainty gaps without repeated
sampling. The reproduction focuses on the main COCO result for SAM2.1 Large:
ranking mask predictions by UncertainSAM uncertainty should improve selective
correction AUC over SAM's own quality score and mask entropy.

---

# Problem

The task is to estimate uncertainty for object masks produced by Segment
Anything on natural images. Given an image and a point prompt for an object,
the system returns one or more candidate masks. A useful uncertainty score
should rank failed or low-IoU masks above reliable masks so that a downstream
system can spend correction effort on the most problematic predictions.

The benchmark uses COCO validation images and instance masks. For each selected
object, the prompt is a single positive point at the ground-truth mask centroid.
The method artifact is a JSONL file containing one record per prompted object:
the chosen mask IoU against ground truth and one or more uncertainty scores.

Success is measured by selective correction. Predictions are sorted by
uncertainty, the most uncertain fraction is replaced by a perfect correction,
and mean IoU is integrated over all correction fractions. Better uncertainty
rankings produce higher area under this curve.

---

# Method

UncertainSAM augments SAM2 with deterministic uncertainty heads trained on
latent mask-decoder tokens. For each candidate mask, SAM2 produces an IoU token
embedding and a mask token embedding. The paper concatenates these two 256-D
vectors into a 512-D latent representation and applies small three-layer MLPs.

This reproduction uses the official UncertainSAM repository and its released
MLP weights for SAM2.1. The core run uses the `iou_large` head, whose sigmoid
output estimates expected IoU for the SAM2.1 Large backbone. Predictive
uncertainty is `1 - estimated_iou`.

The secondary task-uncertainty run uses the official `task_gap` head, which
estimates the expected gap between SAMScore mask selection and supervised
selection of the best proposal. The paper compares these scores with SAM's own
mask quality score and entropy from mask logits.

The main claim reproduced here is that token-based MLP uncertainty scores rank
bad or ambiguous segmentations better than those baseline scores while adding
only a small deterministic head to the frozen SAM2 model.

Implementation locations:

- Official UncertainSAM code and MLP weights: `method/UncertainSAM`
- Official SAM2 code: `method/sam2`
- COCO artifact runner: `method/run_usam_coco.py`

---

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
