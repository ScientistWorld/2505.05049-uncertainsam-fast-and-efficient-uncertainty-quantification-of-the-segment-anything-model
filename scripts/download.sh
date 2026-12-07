#!/bin/bash
# Fetch every external artifact into data/downloads/ (idempotent; works from an empty data/downloads/).
#   sam2.1_hiera_large.pt                      frozen SAM2.1-Large checkpoint (Meta)       ~0.9 GB
#   coco/val2017/                              COCO val2017 images (benchmark objects)     ~0.8 GB
#   coco/train2017/                            COCO train2017 images (USAM head training)  ~18 GB
#   coco/annotations/instances_train2017.json  COCO train2017 instance labels
#   coco/annotations/instances_val2017_dev.json  COCO val2017 labels of the DEV images only
# The full val2017 label file is only used transiently to cut out the dev images; the
# labels of the hidden-test images (split "test" in data/coco_val_tasks.jsonl) are not kept.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
D="${REPO_ROOT}/data/downloads"
mkdir -p "$D/coco/annotations"

if [ ! -f "$D/sam2.1_hiera_large.pt" ]; then
  wget -O "$D/sam2.1_hiera_large.pt" \
    https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
fi

cd "$D/coco"
if [ ! -d val2017 ]; then
  wget -nc http://images.cocodataset.org/zips/val2017.zip
  unzip -q val2017.zip && rm -f val2017.zip
fi
if [ ! -d train2017 ]; then
  wget -nc http://images.cocodataset.org/zips/train2017.zip
  unzip -q train2017.zip && rm -f train2017.zip
fi

if [ ! -f annotations/instances_train2017.json ] || [ ! -f annotations/instances_val2017_dev.json ]; then
  TMP="$(mktemp -d)"
  wget -O "$TMP/annotations_trainval2017.zip" \
    http://images.cocodataset.org/annotations/annotations_trainval2017.zip
  unzip -q -j "$TMP/annotations_trainval2017.zip" \
    annotations/instances_train2017.json annotations/instances_val2017.json -d "$TMP"
  [ -f annotations/instances_train2017.json ] || mv "$TMP/instances_train2017.json" annotations/
  python3 "$REPO_ROOT/data/make_dev_annotations.py" \
    --val-annotations "$TMP/instances_val2017.json" \
    --tasks "$REPO_ROOT/data/coco_val_tasks.jsonl" \
    --out annotations/instances_val2017_dev.json
  rm -rf "$TMP"
fi
echo "downloads ready in $D"
