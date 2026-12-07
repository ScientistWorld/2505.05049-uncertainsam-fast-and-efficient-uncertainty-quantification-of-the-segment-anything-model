#!/usr/bin/env python3
"""COCO train2017 annotations restricted to the first 10,000 images (sorted ids);
used to train USAM heads in the better/weaker variants."""
import json
import sys

src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10000
d = json.load(open(src))
imgs = sorted(d["images"], key=lambda x: x["id"])[:n]
ids = {i["id"] for i in imgs}
anns = [a for a in d["annotations"] if a["image_id"] in ids]
json.dump({"info": d.get("info", {}), "licenses": d.get("licenses", []), "images": imgs,
           "annotations": anns, "categories": d["categories"]}, open(dst, "w"))
print("subset", len(imgs), "images", len(anns), "annotations")
