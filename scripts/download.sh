#!/bin/bash
# Download size: approximately 2.0 GB compressed.
# Disk usage after extraction: approximately 3.0 GB.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"
mkdir -p data/downloads/coco

if [ ! -f data/downloads/sam2.1_hiera_large.pt ]; then
  wget -O data/downloads/sam2.1_hiera_large.pt \
    https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
fi

if [ ! -f data/downloads/sam2.1_hiera_tiny.pt ]; then
  wget -O data/downloads/sam2.1_hiera_tiny.pt \
    https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
fi

cd data/downloads/coco

if [ ! -d val2017 ]; then
  wget -nc http://images.cocodataset.org/zips/val2017.zip
  unzip -q val2017.zip
fi

if [ ! -f annotations/instances_val2017.json ]; then
  wget -nc http://images.cocodataset.org/annotations/annotations_trainval2017.zip
  unzip -q annotations_trainval2017.zip
fi
