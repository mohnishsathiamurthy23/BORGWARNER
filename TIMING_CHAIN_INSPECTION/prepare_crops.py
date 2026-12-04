"""Convert reviewed per-crop CSV annotations into the training NPZ format.

Columns: image_path,group,context,component_missing,wrong_assembly,
rivet_fault,visible_damage,bad_image. Each image is already a reviewed ROI.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from labels import CONTEXTS, DEFECTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    crops, contexts, labels, groups = [], [], [], []
    with args.manifest.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "group", "context", *DEFECTS}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest needs columns: {sorted(required)}")
        for row in reader:
            path = args.manifest.parent / row["image_path"]
            if row["context"] not in CONTEXTS or not row["group"]:
                raise ValueError("Each row needs a known context and nonempty group/lot")
            values = [int(row[name]) for name in DEFECTS]
            if any(value not in (0, 1) for value in values):
                raise ValueError(f"Labels must be 0 or 1: {path}")
            with Image.open(path) as image:
                gray = image.convert("L").resize((128, 128), Image.Resampling.BILINEAR)
                crops.append(np.asarray(gray, dtype=np.float32)[None] / 255.0)
            contexts.append(np.eye(len(CONTEXTS), dtype=np.float32)[CONTEXTS.index(row["context"])])
            labels.append(values)
            groups.append(row["group"])
    if not crops:
        raise ValueError("Manifest contains no crops")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, crops=np.stack(crops), contexts=np.stack(contexts),
                        labels=np.asarray(labels, dtype=np.float32), groups=np.asarray(groups))
    print(f"Wrote {len(crops)} reviewed crops to {args.output}")


if __name__ == "__main__":
    main()
