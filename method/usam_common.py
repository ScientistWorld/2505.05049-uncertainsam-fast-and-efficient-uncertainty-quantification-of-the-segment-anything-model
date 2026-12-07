"""Shared helpers for the UncertainSAM (USAM) COCO reproduction.

SAM2.1-Large is frozen; the official UncertainSAM patch (method/UncertainSAM)
exposes the mask decoder's IoU token and four mask tokens of every prediction.
USAM's uncertainty heads are the official 3-layer MLPs (usam.MLP, 512 -> 512 ->
512 -> 1, sigmoid) applied to [IoU token, mask token].
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[1]
for _p in (WORKSPACE / "method" / "sam2", WORKSPACE / "method" / "UncertainSAM"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sam2.build_sam import build_sam2  # noqa: E402
from sam2.sam2_image_predictor import SAM2ImagePredictor  # noqa: E402
from usam.MLP import MLP  # noqa: E402
from usam.patch_sam2 import patch_sam2  # noqa: E402

CHECKPOINT = WORKSPACE / "data" / "downloads" / "sam2.1_hiera_large.pt"
MODEL_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
RELEASED_MLPS = WORKSPACE / "method" / "UncertainSAM" / "models" / "mlps" / "sam2.1"
N_REFINED = 8
MAX_CANDIDATES = 4096
MIN_AREA = 1024.0

# Official COCO hyper-parameters of the USAM heads (UncertainSAM
# scripts/train_all_predictors.py, TRAINING_PARAMETERS["COCO"]); SGD, weight decay 1e-3, MSE.
COCO_HP = {
    "iou_large": {"batch_size": 189, "epochs": 35, "lr": 0.0087130695692, "momentum": 0.1639321491122},
    "prompt_gap": {"batch_size": 189, "epochs": 36, "lr": 0.0087130695692, "momentum": 0.1639321491122},
}
WEIGHT_DECAY = 0.001


def load_predictor(device: torch.device) -> SAM2ImagePredictor:
    model = build_sam2(MODEL_CFG, str(CHECKPOINT), device=device)
    predictor = SAM2ImagePredictor(model)
    patch_sam2(predictor, None)  # token capture only; heads are applied offline
    return predictor


def prompt_mask(gt: np.ndarray) -> np.ndarray:
    """Official USAM prompt area: GT mask eroded by a 5x5 kernel (unless that empties it)."""
    eroded = cv2.erode(gt.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1).astype(bool)
    return eroded if eroded.any() else gt


def center_point(gt: np.ndarray) -> np.ndarray:
    """Single-coordinate prompt: foreground pixel nearest the centroid of the eroded mask."""
    ys, xs = np.nonzero(prompt_mask(gt))
    cy, cx = ys.mean(), xs.mean()
    i = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
    return np.array([[xs[i], ys[i]]], dtype=np.float32)


def refined_points(gt: np.ndarray, center_xy) -> np.ndarray:
    """Refined 8-point prompt: center + 7 farthest-point samples spread over the eroded mask."""
    ys, xs = np.nonzero(prompt_mask(gt))
    coords = np.stack([xs, ys], axis=1).astype(np.float64)
    if len(coords) > MAX_CANDIDATES:
        coords = coords[np.linspace(0, len(coords) - 1, MAX_CANDIDATES).astype(np.int64)]
    selected = [np.asarray(center_xy, dtype=np.float64).reshape(2)]
    dist = np.sum((coords - selected[0]) ** 2, axis=1)
    for _ in range(N_REFINED - 1):
        i = int(np.argmax(dist))
        selected.append(coords[i])
        dist = np.minimum(dist, np.sum((coords - coords[i]) ** 2, axis=1))
    return np.stack(selected).astype(np.float32)


def set_image(predictor: SAM2ImagePredictor, image: np.ndarray, device: torch.device) -> None:
    """SAM2ImagePredictor.set_image with the resize/normalise done on the GPU."""
    predictor.reset_predictor()
    predictor._orig_hw = [image.shape[:2]]
    x = torch.from_numpy(np.ascontiguousarray(image)).to(device).permute(2, 0, 1).float().div_(255.0)
    x = predictor._transforms.transforms(x)[None]
    backbone_out = predictor.model.forward_image(x)
    _, vision_feats, _, _ = predictor.model._prepare_backbone_features(backbone_out)
    if predictor.model.directly_add_no_mem_embed:
        vision_feats[-1] = vision_feats[-1] + predictor.model.no_mem_embed
    feats = [
        feat.permute(1, 2, 0).view(1, -1, *size)
        for feat, size in zip(vision_feats[::-1], predictor._bb_feat_sizes[::-1])
    ][::-1]
    predictor._features = {"image_embed": feats[-1], "high_res_feats": feats[:-1]}
    predictor._is_image_set = True


def predict(predictor: SAM2ImagePredictor, points_xy: np.ndarray, device: torch.device):
    """Multimask prediction for positive points; returns full-res logits, SAM scores, low-res logits (GPU)."""
    coords = torch.as_tensor(points_xy, dtype=torch.float, device=device)[None]
    coords = predictor._transforms.transform_coords(coords, normalize=True, orig_hw=predictor._orig_hw[0])
    labels = torch.ones((1, len(points_xy)), dtype=torch.int, device=device)
    masks, scores, low_res = predictor._predict(
        coords, labels, boxes=None, mask_input=None, multimask_output=True, return_logits=True)
    return masks[0].float(), scores[0].float(), low_res[0].float()


def read_tokens(predictor: SAM2ImagePredictor) -> tuple[np.ndarray, np.ndarray]:
    """IoU token (256,) and the four mask tokens (4, 256) of the last prediction."""
    dec = predictor.model.sam_mask_decoder
    iou_tok = dec.iou_token_out.float().numpy().reshape(256)
    mask_toks = dec.mask_tokens_out.float().numpy().reshape(4, 256)
    return iou_tok, mask_toks


def ious(mask_logits: torch.Tensor, gt: torch.Tensor) -> np.ndarray:
    m = mask_logits > 0.0
    inter = (m & gt).flatten(1).sum(1).double()
    union = (m | gt).flatten(1).sum(1).double()
    return (inter / union.clamp(min=1.0)).cpu().numpy()


def weighted_entropy(low_res_logits: torch.Tensor) -> np.ndarray:
    """Probability-weighted binary entropy of each proposal's logits (paper Eq. 3)."""
    p = torch.sigmoid(low_res_logits.double()).clamp(1e-6, 1 - 1e-6)
    e = -(p * torch.log2(p) + (1 - p) * torch.log2(1 - p))
    num = (p * e).flatten(1).sum(1)
    den = p.flatten(1).sum(1)
    out = torch.where(den > 1e-8, num / den.clamp(min=1e-12), e.flatten(1).mean(1))
    return out.cpu().numpy()


def head_inputs(iou_tok: np.ndarray, mask_toks: np.ndarray, proposal_idx: np.ndarray) -> np.ndarray:
    """[IoU token, mask token] for proposal j, with the official UncertainSAM token indexing
    (proposal j of the multimask output is paired with mask token j, as in usam.patch_sam2)."""
    rows = np.arange(len(iou_tok))
    return np.concatenate([iou_tok, mask_toks[rows, proposal_idx]], axis=1).astype(np.float32)


def new_head() -> MLP:
    return MLP()
