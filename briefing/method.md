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
