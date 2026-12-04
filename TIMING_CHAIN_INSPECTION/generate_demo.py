"""Create a reproducible, balanced synthetic conveyor demo dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from inspection import MEASUREMENT_NAMES, inspect_link
from generator import LinkConfig, render_side, render_top, sample_theta, targets


def demo_recipe() -> dict:
    """Illustrative limits only; inspection.py still blocks real acceptance."""
    limits = {
        "gap_mm": (3.0, 0.05), "ext_tl_mm": (0.0, 0.05),
        "ext_tr_mm": (0.0, 0.05), "ext_bl_mm": (0.0, 0.05),
        "ext_br_mm": (0.0, 0.05), "tilt_deg": (0.0, 0.5),
        "pitch_mm": (6.0, 0.03), "conc_l_mm": (0.0, 0.05),
        "conc_r_mm": (0.0, 0.05), "skew_deg": (0.0, 0.5),
    }
    return {
        "part_number": "SYNTHETIC-DEMO-ONLY", "revision": "demo-1",
        "station_id": "SIMULATED-CONVEYOR", "drawing_reference": "PLACEHOLDER-LIMITS",
        "calibration_id_top": "SYNTHETIC-PIXELS", "calibration_id_side": "SYNTHETIC-PIXELS",
        "production_approved": True, "simulation_only": True,
        "dimensions": {name: {"nominal": nominal, "minimum": nominal - margin,
                              "maximum": nominal + margin}
                       for name, (nominal, margin) in limits.items()},
        "visible_defects_to_inspect": [], "visual_thresholds": {}, "visual_rois": [],
    }


def generate(output: Path, count: int = 24, seed: int = 42) -> dict:
    if count < 2 or count % 2:
        raise ValueError("--count must be a positive even number")
    output.mkdir(parents=True, exist_ok=True)
    cfg = LinkConfig(px_mm=0.04, side_hw=(192, 304), top_hw=(208, 304))
    recipe = demo_recipe()
    (output / "recipe.demo.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    items = []
    wanted = [False, True] * (count // 2)
    # Reject sampling retains measurable accepted examples and clear dimensional NG examples.
    for index, defect in enumerate(wanted):
        for attempt in range(100):
            rng = np.random.default_rng([seed, index, attempt])
            theta = sample_theta(rng, cfg, defect=defect)
            side, top = render_side(theta, cfg, rng), render_top(theta, cfg, rng)
            result = inspect_link(f"SIM-{index + 1:04d}", side, top, recipe,
                                  pixel_size_mm=cfg.px_mm, simulation=True)
            clear_reject = any(reason.startswith("OUT_OF_TOLERANCE:") for reason in result["reasons"])
            if (not defect and result["decision"] == "GOOD") or (defect and clear_reject):
                break
        else:
            raise RuntimeError(f"Could not make a measurable {'NG' if defect else 'OK'} link {index}")
        base = f"link_{index + 1:04d}"
        paths = {"side": f"{base}_side.png", "top": f"{base}_top.png"}
        for view, image in (("side", side), ("top", top)):
            Image.fromarray(np.uint8(np.rint(image * 255)), mode="L").save(output / paths[view])
        truth_side, truth_top = targets(theta)
        items.append({"link_id": f"SIM-{index + 1:04d}", "side": paths["side"],
                      "top": paths["top"], "injected_dimensional_defect": bool(defect),
                      "true_deviations": dict(zip(MEASUREMENT_NAMES,
                                                  [float(v) for v in np.r_[truth_side, truth_top]])),
                      "expected_decision": result["decision"]})
    manifest = {"kind": "SYNTHETIC_DEMO_ONLY", "seed": seed, "pixel_size_mm": cfg.px_mm,
                "recipe": "recipe.demo.json", "items": items}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Created {len(items)} synthetic links in {output}: {count // 2} OK, {count // 2} NG")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("data") / "demo")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.output, args.count, args.seed)
