"""Make toy, explicitly synthetic visual-defect crops for a CNN walkthrough.

These overlays are easy visual cues, not representative automotive defects.
Use this only to exercise training, export, and the dashboard's optional CNN path.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from labels import CONTEXTS, DEFECTS

DEMO_ROIS = [
    {"view": "side", "context": "side_left", "box": [43, 48, 113, 144]},
    {"view": "side", "context": "side_right", "box": [191, 48, 261, 144]},
    {"view": "top", "context": "top_left", "box": [43, 54, 113, 124]},
    {"view": "top", "context": "top_right", "box": [191, 54, 261, 124]},
    {"view": "top", "context": "plate", "box": [105, 60, 199, 154]},
]


def crop_for(item: dict, context: str, root: Path) -> Image.Image:
    view = "top" if context.startswith("top") or context == "plate" else "side"
    with Image.open(root / item[view]) as source:
        image = source.convert("L")
        box = next(roi["box"] for roi in DEMO_ROIS if roi["context"] == context)
        return image.crop(box).resize((128, 128), Image.Resampling.BILINEAR)


def inject(image: Image.Image, defect: str, rng: np.random.Generator) -> Image.Image:
    image = image.copy()
    draw = ImageDraw.Draw(image)
    if defect == "component_missing":
        # Erase a central component-shaped region with its local surround.
        surround = int(np.median(np.asarray(image)[5:25, 5:25]))
        draw.ellipse((40, 40, 88, 88), fill=surround)
    elif defect == "wrong_assembly":
        draw.rounded_rectangle((43, 43, 85, 85), radius=6, fill=215, outline=25, width=5)
    elif defect == "rivet_fault":
        draw.line((36, 64, 92, 64), fill=15, width=9)
        draw.line((64, 37, 64, 91), fill=235, width=6)
    elif defect == "visible_damage":
        for offset in (0, 9, 17):
            draw.line((20 + offset, 27, 96 + offset // 3, 100), fill=235, width=3)
    elif defect == "bad_image":
        image = image.filter(ImageFilter.GaussianBlur(radius=5))
        image = Image.fromarray(np.uint8(np.clip(np.asarray(image, dtype=np.float32) * 0.5, 0, 255)))
    return image


def generate(data: Path, output: Path, repeats: int = 4, seed: int = 73):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("kind") != "SYNTHETIC_DEMO_ONLY":
        raise ValueError("Only the synthetic demo dataset is supported")
    rng = np.random.default_rng(seed)
    crops, contexts, labels, groups = [], [], [], []
    choices = (None, *DEFECTS)
    for item in manifest["items"]:
        for context in CONTEXTS:
            for repeat in range(repeats):
                defect = choices[(repeat + CONTEXTS.index(context) +
                                  int(item["link_id"].split("-")[-1])) % len(choices)]
                image = crop_for(item, context, data)
                if defect:
                    image = inject(image, defect, rng)
                crops.append(np.asarray(image, dtype=np.float32)[None] / 255.0)
                contexts.append(np.eye(len(CONTEXTS), dtype=np.float32)[CONTEXTS.index(context)])
                labels.append([float(defect == name) for name in DEFECTS])
                groups.append(item["link_id"])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, crops=np.stack(crops), contexts=np.stack(contexts),
                        labels=np.asarray(labels, dtype=np.float32), groups=np.asarray(groups))
    print(f"Created {len(crops)} toy visual crops at {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("data") / "demo")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("data") / "visual_demo.npz")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    generate(args.data, args.output, args.repeats, args.seed)
