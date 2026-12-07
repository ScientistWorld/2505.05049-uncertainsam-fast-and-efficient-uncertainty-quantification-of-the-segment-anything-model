#!/usr/bin/env python3
"""Write the COCO val2017 annotations of the dev images only.

Keeps every annotation (all instances, crowd included) of the images whose
benchmark objects are in the ``dev`` split of data/coco_val_tasks.jsonl and
drops everything about the hidden-test images. Used by scripts/download.sh so
that the full val2017 annotation file never stays under data/.

Standard library only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--val-annotations", required=True, help="full instances_val2017.json")
    p.add_argument("--tasks", default=str(WORKSPACE / "data" / "coco_val_tasks.jsonl"))
    p.add_argument("--out", required=True)
    a = p.parse_args()

    dev_images, test_images = set(), set()
    with open(a.tasks, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                (dev_images if r["split"] == "dev" else test_images).add(int(r["image_id"]))
    if dev_images & test_images:
        raise SystemExit("an image is in both splits")

    full = json.loads(Path(a.val_annotations).read_text(encoding="utf-8"))
    out = {
        "info": full.get("info", {}),
        "licenses": full.get("licenses", []),
        "categories": full["categories"],
        "images": [im for im in full["images"] if int(im["id"]) in dev_images],
        "annotations": [an for an in full["annotations"] if int(an["image_id"]) in dev_images],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"dev annotations: {len(out['images'])} images, {len(out['annotations'])} annotations -> {a.out}")


if __name__ == "__main__":
    main()
