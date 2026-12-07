# Overview

The paper studies fast uncertainty quantification for Segment Anything. Its
method, UncertainSAM, reads SAM2 mask-decoder token embeddings and applies
small MLP heads to estimate expected IoU or uncertainty gaps without repeated
sampling. The reproduction focuses on COCO with SAM2.1 Large: ranking mask
predictions by UncertainSAM uncertainty should improve selective correction,
and ranking prompt-gap uncertainty should identify cases that benefit from
prompt refinement.

---

# Problem

The task is to estimate uncertainty for object masks produced by Segment
Anything on natural images. Given an image and a point prompt for an object,
the system returns one or more candidate masks. A useful uncertainty score
should rank failed or low-IoU masks above reliable masks so that a downstream
system can spend correction effort on the most problematic predictions.

The benchmark uses COCO validation images and instance masks. For each selected
object, the prompt is a single positive point at the foreground pixel nearest
the ground-truth mask centroid. The method artifact is a JSONL file containing
one record per prompted object: candidate mask RLEs, uncertainty scores, and
refined-prompt candidate masks.

Success is measured by selective correction. Predictions are sorted by
uncertainty, the most uncertain fraction is replaced by a perfect correction,
and mean IoU is integrated over all correction fractions. Better uncertainty
rankings produce higher area under this curve.

A second target measures prompt refinement: the most uncertain single-point
prompt predictions are replaced by predictions from a deterministic refined
multi-point prompt, and the same normalized AUC is computed.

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

The prompt-refinement run uses the official direct `prompt_gap` head, which
estimates the expected improvement from replacing a single-coordinate prompt
with a refined prompt. The paper compares these scores with SAM's own mask
quality score and entropy from mask logits.

The main claim reproduced here is that token-based MLP uncertainty scores rank
bad or ambiguous segmentations better than those baseline scores while adding
only a small deterministic head to the frozen SAM2 model.

Implementation locations:

- Official UncertainSAM code and MLP weights: `method/UncertainSAM`
- Official SAM2 code: `method/sam2`
- COCO artifact runner: `method/run_usam_coco.py`

---

# Evaluation

The evaluator reads method artifacts; it does not call method code or regenerate
predictions. The default segmentation and prompt-refinement artifact is
`outputs/usam_coco_large/predictions.jsonl`, covering all 21,071 eligible COCO
validation objects after deterministic annotation filters. Each record must
include candidate mask RLEs, uncertainty fields for each scored method, and
refined-prompt candidate mask RLEs. The evaluator verifies the deterministic
COCO object set and recomputes mask IoUs from annotations.

Primary metrics: `selective_correction_rel_auc` for segmentation correction,
and `prompt_refinement_rel_auc` for prompt refinement.

1. Sort instances from most uncertain to least uncertain.
2. For each correction fraction, replace that prefix's IoU with the experiment's
   target value: 1.0 for perfect correction or the refined-prompt IoU.
3. Compute the mean-IoU curve and its AUC.
4. Normalize the AUC between a worst ranking and an oracle ranking based on the
   true improvement available per sample.

The benchmark also reports the absolute AUC for each target and the added
uncertainty-estimator parameter count. Parameter count is used as a
machine-independent constraint metric in place of wall-clock timing, which
depends on the assigned GPU.

For segmentation uncertainty, candidate proposals are emitted by the method and
the evaluator selects the best proposal by recomputed COCO IoU. For prompt
uncertainty, the input prompt is the foreground pixel nearest the object-mask
centroid and the refined prompt is eight deterministic positive points sampled
from the ground-truth mask. These prompts, candidate masks, and targets define
the benchmark inputs; uncertainty scores are still supplied by the method
artifact.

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


---

# Reproduction Milestones

**Current: core_claim_plus**
