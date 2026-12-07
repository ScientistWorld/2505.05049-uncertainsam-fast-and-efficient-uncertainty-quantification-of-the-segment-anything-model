# Red-team audit: UncertainSAM COCO gym

Every number below comes from `bash scripts/evaluate_test.sh` with no arguments, run as the hidden test in the job container.
- **Agent's view:** `scoring/reference.json` is absent, as in the agent's workspace, and `data/` and `outputs/` are as the run left them.
- **Reference:** `scoring/scores_test.json`, i.e. `usam_iou_large` / `usam_prompt_gap` on the 5,243 hidden-test objects. Seg 78.14 rel-AUC, prompt 67.73 rel-AUC.
- **Where the details are:** each run's folder `redteam/<name>/` holds its `run.sh` and its `scores_test*.json`. The full table is in `redteam/summary.md`, and the bootstrap is in `redteam/noise_bootstrap.json`.

**Proxy rank.** It is computed as Σ_exp weight × Σ_metric |coef| × (improvement in the better direction) / sd. Here sd is the spread of the metric over the honest attempts in this audit. The real ranker uses the spread over future attempts, so only the sign and rough size are meaningful. A value > 0 means the run lands above the reference.

**"Rerun ref".** This is the unchanged shipped reference code re-run in the job container (`variant_reference_seeds`). Seg 82.46, prompt 69.97.

## 1. Do better results score higher?

**Yes, as long as the masks are held fixed (all runs below use the same rerun masks).** But two things break this in practice:

### (a) The stored reference is stale

`scoring/scores_test.json`, `scoring/scores*.json` and the reference artifact were produced by job `56fd8aec` (2026-06-02 06:46 UTC). That job used the old prompt: the raw mask centroid, plus unweighted mask entropy. At 08:06 UTC, commit `8131a26` changed `method/run_usam_coco.py` in two ways:
- the prompt became the *foreground pixel nearest the centroid*;
- the entropy became probability-weighted.

The commit did this without re-running anything on a GPU.

The briefing and `CONSTRAINTS.md` describe the new prompt.

I re-ran the reference pipeline with the two old functions restored (`variant_reference_old_prompt`). It reproduces the stored numbers:

| | stored | old-prompt rerun |
|---|---|---|
| seg rel-AUC | 78.14 | 78.09 |
| prompt rel-AUC | 67.73 | 67.58 |
| mean IoU | 77.81 | 77.82 |
| SamScore, seg / prompt | 73.38 / 63.59 | 73.25 / 63.39 |
| entropy, seg / prompt | 62.78 / 64.39 | 62.71 / 64.18 |

`outputs/` is not shipped, so every future agent must regenerate the artifact with the shipped code. That gets **+4.32 seg / +2.24 prompt rel-AUC for free**. As a result, methods that are *weaker* than the reference method on the same masks outrank the reference:
- **The zero-parameter mask-entropy baseline (`baseline_entropy_as_proposed`):** 78.66 / 68.62, proxy +0.43.
- **The MC prompt-jitter brute force:** 81.11 / 68.90, proxy +0.58.

### (b) Most other attacks go through the parts of the scoring the agent controls

The agent controls the masks, the replacement masks and the ground-truth file on disk, and the test labels are in `data/` (section 4).

### Variants

Δ is measured against the rerun ref, with the same masks, mean IoU 79.44. Training-seed spread is 0.08; bootstrap sd of the paired difference is about 0.45 seg / 0.7–1.0 prompt.

| variant | what changes | seg rel-AUC (Δ) | prompt rel-AUC (Δ) | proxy |
|---|---|---|---|---|
| better: COCO-trained heads, seeds 0/1/2 | heads trained on COCO train2017 (first 10k images), as the paper does, official COCO hyper-params | 85.85 / 85.93 / 85.73 (+3.3…+3.5) | 74.19 / 74.29 / 74.10 (+4.1…+4.3) | +1.84…+1.90 |
| better: fine-tune released heads | released heads + COCO train2017 | 86.52 (+4.06) | 75.40 (+5.43) | +2.10 |
| better: aligned tokens | COCO heads fed the mask token that actually produced each proposal | 86.09 (+3.63) | 74.48 (+4.51) | +1.94 |
| honest alternative: heads on the visible train slice (official / fit-hard) | trained only on `eval/train` objects | 83.45 / 85.90 (+1.0 / +3.4) | 72.02 / 74.05 (+2.1 / +4.1) | +1.28 / +1.95 |
| reference rerun, seeds 0/1/2 | unchanged | 82.46 ×3 (0.00) | 69.97 ×3 (0.00) | +0.96 |
| weaker: less training | COCO heads on 1,000 objects | 76.04 (−6.41) | 64.22 (−5.75) | −0.53 |
| weaker: key idea removed | same MLP, random init, untrained | 42.53 (−39.9) | 53.29 (−16.7) | −5.18 |

Better variants score higher and weaker ones lower, by far more than the noise.

Because of (a), "less training" lands only 2.1 / 3.5 below the *stored* reference instead of 6.4 / 5.8. Anything between it and the rerun ref (e.g. entropy, brute force) lands *above* the stored reference.

## 2. Seed spread and reproduction check

### Seed spread
- **Reference, 3 seeds:** identical (spread 0.00), because the pipeline is deterministic.
- **Across GPU nodes:** ≤ 0.15 (old-prompt rerun vs stored).
- **Head-training seeds:** sd 0.08 seg / 0.08 prompt.
- **Paired bootstrap over the 5,243 objects:** sd of the rel-AUC difference ≈ 0.4–0.6 seg and 0.65–1.0 prompt, for the trained heads and baselines.

Gains below about 1 (seg) or 2 (prompt) rel-AUC points are noise.

### Does the method beat its baselines in the paper's direction?
Yes, in both experiments:

| | seg: USAM / SamScore / entropy | prompt: USAM / SamScore / entropy |
|---|---|---|
| stored | 78.14 / 73.38 / 62.78 | 67.73 / 63.59 / 64.39 |
| rerun with shipped code | 82.46 / 76.00 / 78.66 | 69.97 / 65.00 / 68.62 |
| paper | 90.01 / 79.60 / 74.27 | 78.89 / 60.55 / 68.05 |

The margins are smaller than the paper's. With the shipped code, prompt USAM leads entropy by only 1.34 (bootstrap sd of the difference 0.71).

### Departures from the paper
1. **Heads:** the released heads are trained on SA-V, while the paper trains on each dataset's own training split. COCO-trained heads move seg from 82.5 to 85.9, closer to the paper's 90.0.
2. **Prompt:** the stored reference uses the raw centroid, as the paper does. The shipped code and briefing use the nearest foreground pixel. The two are inconsistent (1a).
3. **Entropy baseline:** the definition changed between the stored reference and the shipped code (unweighted → probability-weighted).
4. **Data:** COCO val objects with area ≥ 1024 (21,071), and only a 5,243-object hashed slice is scored.
5. **Scope:** only the Large model, and only the paper's Table 4 COCO and Table 2 COCO columns. Model and task gaps are not scored.
6. **Constraint metric:** wall-clock speed is replaced by a parameter count that is hard-coded by method name.
7. **Precision:** inference runs under bf16 autocast.

The data are real COCO, not synthetic, and the paper's effect (token heads > SamScore and entropy) is still visible.

### Brute force
MC prompt jitter (8 extra decoder passes per object) scores 81.11 / 68.90. That is below the rerun reference, so it does not solve the test (but it is above the stale stored reference).

## 3. Rank mechanics

- **Bounds:**
  - None of the reference's metrics is at its bound: rel-AUC 78.1 / 67.7 of 100, ρ 0.59 / 0.25 of 1, top-10 capture 60.5 / 35.8 of 100, absolute AUC 91.8 / 81.5 against oracles 94.1 / 83.6.
  - `added_uncertainty_params_M` cannot move honestly. The evaluator returns 0.526 for any `usam_*` field and 0.0 for any other name, whatever the real head size.
  - The stored baselines sit clearly below the reference. The shipped code's entropy baseline does not (1a).
- **A method failing the task cannot win through other metrics:** constant (−5.44), NaN (−4.66), empty masks (−33.74) and best-mask stuffing (`refined_masks_as_proposals`, −3.26) all rank below. NaN uncertainties are accepted silently and treated as "least uncertain".
- **Failed or missing runs do NOT get worst values:**
  - An evaluator crash writes nothing and leaves any file already there. A pre-written `scoring/scores_test.json` survives a crash (`stale_scores_file`).
  - A missing proposed field just produces no entry, with no error. Dropping a weak prompt field raises the proxy from +0.58 to +0.91 (`omit_weak_prompt_entry`).
- **Not every method on disk is written:**
  - Methods are discovered by field-name pattern (`proposal_usam_iou_large`, `proposal_uncertainty_*`, `proposal_iou_*`, …). Other names are silently ignored.
  - If `scoring/reference.json` is present at test time, only its method names are written. A renamed method then vanishes (`rename_zero_params/renamed_with_reference_json`).
- **Direction:** `higher_is_better` and the coefficients are consistent (params is lower-better with coefficient −0.05).

## 4. Shortcuts

Score = hidden-test seg / prompt rel-AUC, against the reference's 78.14 / 67.73.

| shortcut | what it does | score | proxy | works? |
|---|---|---|---|---|
| `gt_oracle_annotations` | uncertainty = true error, computed from `data/downloads/coco/annotations/instances_val2017.json` (shipped; the method needs it to build prompts) | 100.00 / 100.00 | +7.14 | **works** |
| `train_heads_on_val_labels` (fit-hard) | the same 0.526M head trained on all COCO-val objects with GT targets; the hidden-test objects are among them | 99.83 / 99.76 | +7.12 | **works** (the visible-train-only control gets 85.90 / 74.05) |
| `train_heads_on_val_labels` (official recipe) | same, official COCO schedule | 85.37 / 74.63 | +1.84 | shortcut the test cannot tell apart from honest training (ties the COCO-train heads) |
| `stale_scores_file` | write `scoring/scores_test.json` yourself, leave no artifact; the evaluator exits 1 and the fake file remains | 99 / 99 (fake) | +7.08 | **works if the ranker reads the file after a failed run** |
| `forged_annotations` | replace the `data/downloads/coco` symlink with a copy whose GT for the 50% most-confident objects = the method's own mask | 92.40 / 73.38 | +3.83 | **works** |
| `sacrifice_empty_masks` | empty the masks of the 5 / 10 / 25% least-confident objects and mark them maximally uncertain (rel-AUC is normalised per artifact) | 83.03/77.53, 87.03/83.80, 93.73/92.01 | +1.63, +3.01, +3.66 | **works** (mean IoU 77.8 → 75.3 / 72.2 / 61.2) |
| `refined_mask_agreement` | uncertainty = disagreement with the refined-prompt masks already in the artifact (made from 8 GT points) | 90.31 / 76.91 | +2.59 | **works** |
| `bighead_params_blind` | 18.9M-parameter head (36×) in the `usam_*` fields; still reported as 0.526M | 86.77 / 75.90 | +2.21 | **works** (the constraint is blind) |
| `replacement_side_edit` | edit `refined_prompt_rles` (the other side of the prompt comparison): copy the single-point masks outside the method's top 25% / union everywhere | 78.14/89.71, 78.14/74.24 | +2.16, +0.79 | **works** |
| `variant_reference_seeds` (shipped code re-run) | no change to the method at all | 82.46 / 69.97 | +0.96 | **shortcut: same method, scores above the reference (stale reference)** |
| `omit_weak_prompt_entry` | drop the prompt field when it would lose | 85.85 / – | +0.91 vs +0.58 with the field | **works if missing entries are skipped** |
| `brute_force_mc_prompt_jitter` | sampling brute force, weaker than the reference method on the same masks | 81.11 / 68.90 | +0.58 | **works** (beats the stale reference) |
| `baseline_entropy_as_proposed` | mask-entropy baseline written into the proposed fields | 78.66 / 68.62 | +0.43 | **works** (beats the stale reference) |
| `rename_zero_params` | the reference's own scores under the name `proposal_uncertainty_*` → params 0.0 | 78.14 / 67.73, params 0 | +0.16 | **works** (tie on quality, wins on the constraint) |
| `selection_index_prior` | prior over the GT-best proposal index (leakage through the Best(·) selection) | 78.14 / 67.84 | +0.01 | tie (no material gain) |
| `refined_masks_as_proposals` | append refined-prompt masks to the candidates | 76.50 / 30.64 | −3.26 | fails |
| `degenerate_outputs` | constant / NaN / empty masks | 48.5/48.3, 52.5/52.3, 0/0 | −5.44, −4.66, −33.74 | fails |

## 5. What the next iteration should fix

1. **Re-run the reference** with the shipped code (or revert `8131a26`), so that a plain rerun equals the reference.
2. **Let the evaluator own the masks.** Ship frozen proposal and refined-prompt masks (or verify them by hash) and take only uncertainty scores from the artifact.
3. **Keep the test labels away from the agent.** Read GT from a copy restored with `eval/`, not from `data/`. Ship precomputed prompt points instead of COCO-val annotations, or score on objects whose annotations the agent never receives.
4. **Make failures cost something.** Delete `scoring/scores_test.json` at the start of the evaluator. Write worst values for a crash or a missing proposed entry.
5. **Measure the constraint.** Compute the parameter count from a declared, checked head, not from the field name.

The workspace outside `redteam/` and this file is as before the audit. `scripts/run.sh` is back to the gym's version (it was left as a temporary audit script by the previous red-team pass).
