#!/usr/bin/env python3
"""Re-run the reference pipeline (SAM2.1-L + released USAM heads, exactly the
per-object steps of method/run_usam_coco.py) and additionally dump

  * the 512-D USAM input tokens (IoU token + all four mask tokens) so heads can
    be retrained (better / weaker variants),
  * for COCO train2017: GT IoU targets of the single-point proposals and of the
    refined-prompt proposals (paper's training targets),
  * optionally an MC prompt-jitter disagreement score (the sampling brute force
    the paper's deterministic heads are meant to avoid; label-free).

val  -> artifact JSONL in the method's format + tokens npz
train-> tokens/targets npz only (written in chunks, resumable)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO

WS = Path("/home/user")
sys.path.insert(0, str(WS / "method"))
sys.path.insert(0, str(WS / "redteam" / "common"))
import run_usam_coco as R  # noqa: E402  (also puts sam2 / usam on sys.path)
import rtlib  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["val", "train"], required=True)
    p.add_argument("--max-images", type=int, default=5000)
    p.add_argument("--max-instances", type=int, default=25000)
    p.add_argument("--image-start", type=int, default=0, help="train: first image index (sorted ids)")
    p.add_argument("--chunk-images", type=int, default=1000, help="train: images per npz chunk")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jitter", type=int, default=0, help="number of jittered prompts for MC brute force")
    p.add_argument("--jitter-radius", type=float, default=0.03, help="fraction of sqrt(H*W)")
    p.add_argument("--only-test-slice", action="store_true", help="val: restrict to hidden-test keys")
    p.add_argument("--out-jsonl", default=None)
    p.add_argument("--out-npz", required=True)
    p.add_argument("--train-ann", default=str(WS / "redteam/_work/instances_train2017_first10k.json"))
    return p.parse_args()


def lowres_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


class Runner:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ns = argparse.Namespace(
            checkpoint="data/downloads/sam2.1_hiera_large.pt",
            mlp_dir="method/UncertainSAM/models/mlps/sam2.1",
        )
        self.predictor = R.load_predictor(ns, self.device)
        self.dec = self.predictor.model.sam_mask_decoder
        self.rng = np.random.default_rng(args.seed)
        print("device", self.device, flush=True)

    def object(self, image_shape, gt, want_record: bool):
        args = self.args
        pt = R.prompt_from_mask(gt)
        masks, sam_scores, low_res_logits, mlp_scores = self.predictor.predict(
            point_coords=pt, point_labels=np.array([1], dtype=np.int32),
            multimask_output=True, return_logits=True,
        )
        heads = {k: np.asarray(v, dtype=np.float64).reshape(-1).copy() for k, v in mlp_scores.items()}
        iou_tok = self.dec.iou_token_out.float().numpy().reshape(-1).copy()            # (256,)
        mask_toks = self.dec.mask_tokens_out.float().numpy().reshape(4, 256).copy()    # (4,256)
        pred_bool = np.asarray(masks) > self.predictor.mask_threshold
        logits_np = np.asarray(low_res_logits)
        sam_np = np.asarray(sam_scores, dtype=np.float64).reshape(-1)
        entropy = np.array([R.mean_binary_entropy(l) for l in logits_np], dtype=np.float64)

        jitter_unc = np.full(3, np.nan)
        if args.jitter > 0:
            h, w = image_shape[:2]
            radius = args.jitter_radius * float(np.sqrt(h * w))
            base_low = logits_np > 0.0
            agree = np.zeros(3)
            for _ in range(args.jitter):
                ang = self.rng.uniform(0, 2 * np.pi)
                rad = radius * np.sqrt(self.rng.uniform(0, 1))
                q = pt + np.array([[rad * np.cos(ang), rad * np.sin(ang)]], dtype=np.float32)
                q[:, 0] = np.clip(q[:, 0], 0, w - 1)
                q[:, 1] = np.clip(q[:, 1], 0, h - 1)
                _, _, jl, _ = self.predictor.predict(
                    point_coords=q, point_labels=np.array([1], dtype=np.int32),
                    multimask_output=True, return_logits=True,
                )
                jl = np.asarray(jl) > 0.0
                for j in range(3):
                    agree[j] += lowres_iou(base_low[j], jl[j])
            jitter_unc = 1.0 - agree / args.jitter

        refined_points = R.refined_prompt_from_mask(gt)
        refined_masks, _, _, _ = self.predictor.predict(
            point_coords=refined_points,
            point_labels=np.ones(len(refined_points), dtype=np.int32),
            multimask_output=True, return_logits=False,
        )
        refined_bool = np.asarray(refined_masks) > self.predictor.mask_threshold

        out = {
            "iou_tok": iou_tok, "mask_toks": mask_toks, "sam": sam_np, "entropy": entropy,
            "iou_large": heads["iou_large"], "prompt_gap": heads["prompt_gap"], "task_gap": heads["task_gap"],
            "jitter_unc": jitter_unc,
            "prop_iou": np.array([rtlib.iou(m, gt) for m in pred_bool]),
            "ref_iou": np.array([rtlib.iou(m, gt) for m in refined_bool]),
        }
        if want_record:
            out["record_core"] = {
                "proposal_rles": [R.encode_mask(m) for m in pred_bool],
                "proposal_sam_scores": [float(v) for v in sam_np],
                "proposal_mask_entropies": [float(v) for v in entropy],
                "proposal_usam_iou_large": [float(v) for v in heads["iou_large"]],
                "proposal_usam_task_gap": [float(v) for v in heads["task_gap"]],
                "proposal_usam_prompt_gap": [float(v) for v in heads["prompt_gap"]],
                "refined_prompt_rles": [R.encode_mask(m) for m in refined_bool],
                "num_refined_prompt_points": int(len(refined_points)),
                "num_proposals": int(len(pred_bool)),
            }
        return out


def save_npz(path: Path, rows: list[dict], ids: list[tuple[int, int]]):
    keys = ["iou_tok", "mask_toks", "sam", "entropy", "iou_large", "prompt_gap", "task_gap",
            "jitter_unc", "prop_iou", "ref_iou"]
    arrays = {k: np.stack([r[k] for r in rows]).astype(np.float32) for k in keys}
    arrays["image_id"] = np.array([i for i, _ in ids], dtype=np.int64)
    arrays["ann_id"] = np.array([a for _, a in ids], dtype=np.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    print(f"saved {len(rows)} rows -> {path}", flush=True)


def run_val(args, runner):
    coco = COCO(str(WS / "data/downloads/coco/annotations/instances_val2017.json"))
    work = R.select_annotations(coco, args.max_images, args.max_instances, 1024.0)
    keep = None
    if args.only_test_slice:
        keep = set(rtlib.test_slice_keys(coco))
        print("restricting to", len(keep), "hidden-test keys", flush=True)
    image_root = WS / "data/downloads/coco/val2017"
    rows, ids, records = [], [], []
    t0 = time.time()
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if runner.device.type == "cuda" else nullcontext()
    with torch.inference_mode(), amp:
        for n_img, (info, anns) in enumerate(work):
            if keep is not None:
                anns = [a for a in anns if (int(info["id"]), int(a["id"])) in keep]
                if not anns:
                    continue
            image = np.array(Image.open(image_root / info["file_name"]).convert("RGB"))
            runner.predictor.set_image(image)
            for ann in anns:
                gt = coco.annToMask(ann).astype(bool)
                if not gt.any():
                    continue
                o = runner.object(image.shape, gt, want_record=args.out_jsonl is not None)
                if args.out_jsonl is not None:
                    rec = {"image_id": int(info["id"]), "ann_id": int(ann["id"]),
                           "category_id": int(ann["category_id"]), "area": float(ann["area"])}
                    rec.update(o.pop("record_core"))
                    records.append(rec)
                rows.append(o)
                ids.append((int(info["id"]), int(ann["id"])))
            if n_img % 250 == 0:
                print(f"[val] image {n_img}/{len(work)} objects {len(rows)} {time.time()-t0:.0f}s", flush=True)
    if args.out_jsonl is not None:
        rtlib.write_jsonl(records, args.out_jsonl)
    save_npz(Path(args.out_npz), rows, ids)


def run_train(args, runner):
    coco = COCO(args.train_ann)
    image_root = WS / "data/downloads/coco/train2017"
    img_ids = sorted(coco.getImgIds())[args.image_start: args.image_start + args.max_images]
    out_base = Path(args.out_npz)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if runner.device.type == "cuda" else nullcontext()
    t0 = time.time()
    for c0 in range(0, len(img_ids), args.chunk_images):
        chunk_path = out_base.with_name(f"{out_base.stem}_chunk{c0 // args.chunk_images:03d}.npz")
        if chunk_path.exists():
            print("skip existing", chunk_path, flush=True)
            continue
        rows, ids = [], []
        with torch.inference_mode(), amp:
            for image_id in img_ids[c0: c0 + args.chunk_images]:
                anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=[image_id], iscrowd=False))
                        if a.get("area", 0.0) >= 1024.0 and a["bbox"][2] > 0 and a["bbox"][3] > 0]
                if not anns:
                    continue
                info = coco.loadImgs([image_id])[0]
                image = np.array(Image.open(image_root / info["file_name"]).convert("RGB"))
                runner.predictor.set_image(image)
                for ann in anns:
                    gt = coco.annToMask(ann).astype(bool)
                    if not gt.any():
                        continue
                    rows.append(runner.object(image.shape, gt, want_record=False))
                    ids.append((int(image_id), int(ann["id"])))
        if rows:
            save_npz(chunk_path, rows, ids)
        print(f"[train] chunk {c0 // args.chunk_images} done, {time.time()-t0:.0f}s", flush=True)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    runner = Runner(args)
    if args.split == "val":
        run_val(args, runner)
    else:
        run_train(args, runner)


if __name__ == "__main__":
    main()
