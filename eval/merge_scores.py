#!/usr/bin/env python3
"""Merge multiple score JSON files into the standard scoring/scores.json shape."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("inputs", nargs="+")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merged = {"experiments": {}}
    for input_name in args.inputs:
        path = Path(input_name)
        data = json.loads(path.read_text(encoding="utf-8"))
        for experiment, payload in data.get("experiments", {}).items():
            if experiment in merged["experiments"]:
                raise ValueError(f"Duplicate experiment while merging scores: {experiment}")
            merged["experiments"][experiment] = payload
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(merged, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(merged, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
