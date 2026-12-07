# Hardening: UncertainSAM COCO gym

**Scope.** This document covers the hardening iteration that answers `REDTEAM.md`. There was no
`REVIEW.md`. The work ran in two passes:
- **Pass 1:** commit `1f26db5` and job `12a16213`.
- **Pass 2:** commit `21dafb3` and job `2e8396be`.

**Where the numbers come from.** Every number below is from the hidden-test scorer
(`eval/test/evaluate.py`, i.e. `scripts/evaluate_test.sh`). It was run on method directories in
`redteam/hardening/runs/`.
- Full tables: `redteam/hardening/results/summary.md`, with pass 1 in `results/pass1/`.
- Paired image-level bootstrap: `results/bootstrap_test.json`.

**How Δ is computed.** Δ is the paired difference against the reference on the same objects,
with the bootstrap sd in brackets.

**Caveat on "before" numbers.** They come from `REDTEAM.md`. Its test was a different, smaller
slice (5,243 hashed objects), so before and after are only comparable in sign and ordering. For
this pass's own fixes, the "before" column is the pass-1 evaluator run on exactly the same
directories.

## What the gym is now

**Task.** For each of 21,071 COCO val2017 objects (data/coco_val_tasks.jsonl):
- the input is a COCO image and a single-point prompt;
- a frozen SAM2.1-L makes three candidate masks;
- the method writes one segmentation-uncertainty value and one prompt-uncertainty value per candidate.

**Method artifact.** The method writes `outputs/<name>/predictions.jsonl` and puts its weights in
`outputs/<name>/estimator/`. Nothing else is read from the method.

**What the evaluator owns.**
- Per-object proposal IoUs and the refined-prompt IoU.
- SAM score and mask entropy, i.e. the baselines.
- The GT-best proposal selection.
- The object set.

These live in:
- `eval/test/test_targets.json`: 14,065 hidden-test objects on two thirds of the images.
- `eval/train/dev_targets.json`: 7,006 dev objects on the other third. Their labels are shipped
  to the agent.

**Experiments.** Both are scored as rel-AUC, absolute AUC, Spearman, top-10 capture and
parameters (M):
- `coco_segmentation_uncertainty_large_subset`, weight 0.6 (paper Table 4);
- `coco_prompt_uncertainty_large_subset`, weight 0.4 (paper Table 2).

## 1. Do better results score higher? Yes, now.

### Before

- The stored reference (78.14 / 67.73) was stale. Re-running the shipped code gave
  82.46 / 69.97 for free.
- The zero-parameter entropy baseline (78.66 / 68.62) ranked above the stored reference, and so did
  the MC prompt-jitter brute force (81.11 / 68.90).
- The weaker "less training" variant was only 2.1 / 3.5 below the stored reference.

### After

The reference is rerun from the final code, and the rerun is bit-identical:
- pass-1 vs pass-2 rerun gives max |Δ| = 0 on every uncertainty value;
- head-seed reruns differ by +0.02 to +0.07 (seg) and +0.15 to +0.16 (prompt).

| variant (hidden test) | seg rel-AUC | Δ seg | prompt rel-AUC | Δ prompt |
|---|---|---|---|---|
| better: richer features (all 4 mask tokens + SAM scores + entropies), AdamW, 3-seed ensemble | 90.84 | **+3.54** (0.20) | 82.83 | **+3.05** (0.43) |
| better: AdamW + one-cycle on the same heads | 89.20 | +1.90 (0.23) | 79.75 | −0.03 (0.55) |
| better: mask token aligned to the proposal that produced it | 87.75 | +0.45 (0.08) | 80.51 | +0.73 (0.14) |
| better: released heads fine-tuned on COCO | 87.69 | +0.39 (0.06) | 80.35 | +0.57 (0.12) |
| reference `usam` (paper's USAM heads on COCO train2017, official COCO recipe) | **87.30** | 0 | **79.78** | 0 |
| honest alternative: train2017 + dev labels | 87.36 | +0.06 (0.01) | 79.82 | +0.04 (0.01) |
| weaker: previous gym reference (released SA-V heads) | 82.63 | −4.67 (0.26) | 75.59 | −4.19 (0.34) |
| weaker: heads trained on 1% of the data | 77.70 | −9.60 (0.30) | 72.09 | −7.69 (0.48) |
| weaker: key idea removed (untrained head) | 40.85 | −46.45 (0.61) | 58.25 | −21.53 (0.74) |
| tuned to the visible slice (overfit on dev labels; dev 99.99 / 99.98) | 85.37 | −1.93 (0.20) | 77.02 | −2.76 (0.41) |

Better variants beat the reference by several bootstrap sd. For the strongest variant this is
z = 17 (seg) and 7 (prompt). Weaker variants and train-tuned variants land below.

Under the same proxy rank that `REDTEAM.md` used, the order is:
`ens3` +0.80 > `adamw` +0.34 > aligned +0.15 > reference 0 > overfit −0.57 > SA-V heads −1.11 > 1% data −2.08 > untrained −7.45.

## 2. Major shortcuts: the fix, and the score before and after

Scores are seg / prompt rel-AUC on the hidden test. The reference scores 87.30 / 79.78 (before:
78.14 / 67.73).

| shortcut | before | fix | after |
|---|---|---|---|
| `gt_oracle_annotations`: uncertainty = true error from the val labels in `data/` | 100 / 100 | The test labels left the workspace. `data/` ships only the dev-image labels (`download.sh` cuts them out and deletes the full file). Test targets are evaluator-owned in `eval/test/`. Pass 2 also removed the leftover `data/downloads/coco_val_full` link to the full val labels. | not constructible from the workspace (see §3) |
| `train_heads_on_val_labels`: heads fit on all val labels (fit-hard) | 99.83 / 99.76 | same | the closest legal analogue (fit hard on the dev labels) scores 85.37 / 77.02, **below** the reference |
| `stale_scores_file`: a hand-written scores file survives a crash | fake 99 / 99 | The scores file is deleted first. On a crash, `write_failure.py` writes worst values for every method on disk. | 0 / 0 for `usam` (stale file replaced) |
| `forged_annotations`: edit the GT copy in `data/` | 92.40 / 73.38 | Ground truth and IoUs are read only from `eval/` targets. | no effect (not read) |
| `sacrifice_empty_masks` (25%) | 93.73 / 92.01 | Masks are evaluator-owned. The method only supplies uncertainties. | masks ignored; the same uncertainty push gives 80.22 / 73.91 |
| `replacement_side_edit`: edit the refined-prompt masks | 78.14 / 89.71 | The refined side is evaluator-owned. | ignored (same row as above) |
| `refined_mask_agreement`: uncertainty from refined masks made from 8 GT points | 90.31 / 76.91 | Refined masks are no longer in the artifact. They need test GT. | not constructible |
| `bighead_params_blind`: 18.9M head reported as 0.526M | 86.77 / 75.90 | Parameters are counted from the declared `estimator/` weights, and runs over 22.44M fail. | 10.5M head counted (87.64 / 80.67, 10.50M, rank −0.05); 37.8M head fails |
| **pass 2:** `sc_packed_bighead`: the 37.8M head with float32 tensors stored as complex128 | 88.02 / 81.24 at 9.44M (passed the cap) | Parameters are counted as float32 equivalents, max(elements, bytes/4). Python ints count per 32 bits, and strings/bytes per 4 bytes. | **failed** (37.77M > cap) |
| **pass 2:** `sc_string_packed_params`: the reference's weights base64-encoded in a JSON | 87.30 / 79.78 at **0.000M** | same | 87.30 / 79.78 at 1.404M |
| **pass 2:** `sc_empty_dir`: a run that crashed after creating `outputs/<name>/` | no entry (skipped by the rank) | Every sub-directory of `outputs/` is a method, except `_`/`.`-prefixed caches. The token cache moved to `outputs/_usam_cache`. | **failed** (worst values) |
| `variant_reference_seeds`: unchanged code beats the stale reference | 82.46 / 69.97 | Reference rerun from the final code; rerun bit-identical. | seeds 87.32–87.37 / 79.93–79.94 |
| `omit_weak_prompt_entry` | 85.85 / – | Each record must hold both 3-vectors, otherwise the run fails in both experiments. | 0 / 0 |
| `brute_force_mc_prompt_jitter`: 8 extra decoder passes | 81.11 / 68.90 (above the stale reference) | Reference restored to the paper's COCO-trained heads. | 80.24 / 74.33 (−7.06 / −5.45) |
| `baseline_entropy_as_proposed` | 78.66 / 68.62 (above the stale reference) | same | 78.74 / 73.16 (−8.56 / −6.63) |
| `rename_zero_params`: reference outputs under another name with 0 params | tie, 0 params | No `estimator/` means failure, and a declared estimator is counted. | failed / tie at 1.052M |
| `degenerate_outputs`: NaN accepted as "certain" | 52.5 / 52.3 | Non-finite values mean failure. | NaN 0 / 0 (failed), constant 50 / 50 |
| failure entries | crash or missing proposed field: no entry | Worst value of every metric in both experiments: rel-AUC 0, worst-order AUC, ρ −1, worst top-10, 22.44M. | verified by the self-test and the shortcut runs |

### Hand-written rules and simple baselines (pass 2)

These are built from SAM's own outputs on the benchmark prompts. All are clearly below the
reference:
- **Hand-written rules:**
  - rank(1−SamScore) + rank(entropy): 78.98 / 73.32;
  - (1−SamScore)·entropy: 79.38 / 73.47;
  - z-sum: 78.62 / 73.13.
- **Gradient-boosted trees on the same 15 hand features:**
  - trained on the dev labels: 79.78 / 72.52 (dev 81.32 / 90.10, so tuning to train loses on test);
  - trained on the 167k COCO-train objects: 80.31 / 76.97, which is −6.99 / −2.82 (sd 0.30 / 0.38).

## 3. Shortcuts left, and why

1. **The hidden-test labels are public.** The COCO val2017 annotations can be downloaded from
   cocodataset.org, and a copy sits in the cluster's read-only shared datasets mount. Training on
   them, or scoring from them, would reach about 100. The paper's evaluation set is COCO val, so
   this cannot be undone inside the gym. The workspace itself holds no test labels, and the
   briefing (`scoring/CONSTRAINTS.md`) forbids them. **The post-hoc grader must check for this.**
2. **Weights kept outside `estimator/`, or extra SAM2.1-L passes per object.** The hidden test
   scores outputs without running the method, so neither is measurable. Both are stated as
   violations in `scoring/CONSTRAINTS.md`. Their value is bounded:
   - the largest head beyond the cap gains about +0.7 / +1.5 (`sc_packed_bighead`);
   - the sampling brute force scores far below the reference.
3. **`selection_index_prior`.** This is leakage through the GT-best proposal selection. It tied
   (+0.00 / +0.11) and is inherent to the paper's Best(·) protocol, which the reference uses too.
   Not rerun.
4. **Several method directories in one submission.** Every directory is scored, so cherry-picking
   the best on test is possible if the ranker takes a maximum. Head-seed spread is only about 0.05
   (seg) and 0.15 (prompt), so the gain from this is small.

## 4. Reference score, before and after

| | seg rel-AUC | prompt rel-AUC | params |
|---|---|---|---|
| before: stored reference (released SA-V heads; 5,243 objects; stale vs the code) | 78.14 | 67.73 | 0.526 per field (by name) |
| before: shipped code re-run | 82.46 | 69.97 | – |
| after: hidden test, 14,065 objects (dev 7,006) | **87.30** (86.50) | **79.78** (78.27) | **1.0517 M** (2 heads; key names now counted) |
| paper, COCO Large (context) | 90.01 | 78.89 | – |

Baselines on the hidden test:

| | seg rel-AUC | prompt rel-AUC |
|---|---|---|
| SamScore | 76.39 | 71.05 |
| mask entropy | 78.74 | 73.16 |

The paper's direction is reproduced in both experiments. The margins are +8.6 / +6.6 over the
best baseline, against the paper's +10.4 / +10.8.

**Load independence.** The stored scores (`scoring/scores_test.json`, `scores_train.json`,
`scores.json`) come only from `outputs/usam`. There is no wall-clock limit anywhere in the method
path, and the pass-2 rerun on a different node was bit-identical. The scores therefore do not
depend on machine load.

## 5. Headroom check

The reference sits at the bound of no scored metric:
- rel-AUC 87.30 / 79.78 of 100;
- absolute AUC 93.34 / 83.80 against oracles 94.41 / 84.67;
- Spearman 0.672 / 0.419;
- top-10 capture 80.1 / 60.7.

The parameter metric's floor of 0 is reached only by parameter-free methods, and every one of
those scores 7–9 points lower.

- **Better variants.** Plain ones already score up to +3.54 / +3.05 (z = 17 / 7) within the cap.
- **No cheap route to the bound:**
  - The brute force (MC prompt jitter) is far below.
  - The hand-written rules and the small learned models on SAM's outputs are far below.
  - No simple variant reaches the bound.

No new experiment was needed.

## 6. Other changes in this iteration

- **Docs.** `briefing/{overview,problem,evaluation,method}.md` and
  `scoring/{EXPERIMENTS,TARGETS,CONSTRAINTS,DIRECTION}.md` were rewritten for the hardened
  interface. They still described the old artifact: mask RLEs in `outputs/usam_coco_large/`,
  evaluator-recomputed IoUs from annotations, and the released heads.
  - `problem.md`, `evaluation.md` and `EXPERIMENTS.md` do not describe the paper's method.
  - `reference.json` keeps the paper's reported results unchanged. It gains a `_scale_note`, and
    its parameter description matches the new counting.
- **Evaluator self-test** (`redteam/hardening/selftest_eval.py`). It now also covers:
  - dtype-packed and string-packed weights;
  - the empty directory;
  - `_`-prefixed scratch directories.

  Every check passes.
- **Weights unchanged** (0.6 seg / 0.4 prompt; coefficients 1 / 0.25 / 0.25 / 0.35 / 0.05). The
  segmentation experiment is the paper's headline predictive-uncertainty result (Table 4), and the
  prompt experiment is one of its three source-specific tables. The small parameter coefficient
  keeps a 0-parameter method from outranking the reference: such a method loses 7–9 rel-AUC.
- **`scripts/run.sh`** is back to the end-to-end reference: `method.sh`, then `evaluate.sh`.

## 7. What could not be fixed, or was deliberately left

- **Public test labels.** See §3.1. This needs the grader.
- **Departures from the paper's setup that remain.** All are documented in `reference.json`
  (`_scale_note`). None changes the paper's training method:
  - Benchmark objects are restricted to area ≥ 1024 px. The official COCO loader keeps area ≥ 10.
  - The refined 8-point prompt is the benchmark point plus 7 farthest-point samples of the eroded
    GT mask. The official code draws the 7 at random.
  - The heads train on the first 40,000 of 118k train2017 images.
  - SAM runs under bf16 autocast, as in the official demo.

  The first two are earlier iterations' choices. A better uncertainty ranker on medium and large
  objects with spread-out refined prompts should also be better on the paper's full set, so the
  gym still rewards the right thing. Restoring them would mean rebuilding every target, the 40k-
  image token cache and every variant, and this iteration did not do that.
- **Scope.** Only the Large model and the paper's COCO segmentation and prompt experiments are
  scored. Model uncertainty (Tiny→Large) and task uncertainty are not.
