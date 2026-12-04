"""Prototype per-link inspection core. No PLC or production camera is connected."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_ROOT = PROJECT_ROOT / "CUDA_ENABLED"
if str(LEGACY_ROOT) not in sys.path:
    sys.path.insert(0, str(LEGACY_ROOT))

from classical import measure_side, measure_top  # noqa: E402
from generator import LinkConfig  # noqa: E402


SIDE_NAMES = ("gap_mm", "ext_tl_mm", "ext_tr_mm", "ext_bl_mm", "ext_br_mm", "tilt_deg")
TOP_NAMES = ("pitch_mm", "conc_l_mm", "conc_r_mm", "skew_deg")
MEASUREMENT_NAMES = SIDE_NAMES + TOP_NAMES


@dataclass(frozen=True)
class Measurement:
    value: float
    minimum: float | None
    maximum: float | None


def load_recipe(path: str | Path) -> dict:
    recipe = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(recipe.get("dimensions", {})) != set(MEASUREMENT_NAMES):
        raise ValueError("Recipe must contain exactly the ten supported dimensions")
    return recipe


def _image_is_usable(image: np.ndarray) -> bool:
    return (
        image.ndim == 2
        and image.size > 0
        and np.issubdtype(image.dtype, np.number)
        and np.isfinite(image).all()
        and 0 <= float(image.min())
        and float(image.max()) <= 1
        and float(image.max() - image.min()) >= 0.08
    )


def inspect_link(
    link_id: str,
    side: np.ndarray,
    top: np.ndarray,
    recipe: dict,
    *,
    pixel_size_mm: float,
    visual_scores: dict[str, float] | None = None,
    extra_reasons: list[str] | None = None,
    simulation: bool = False,
) -> dict:
    """Measure one paired link and return a local, fail-closed sorting decision.

    `pixel_size_mm` must come from a calibrated station. The legacy geometric
    functions use placeholder part geometry and are only a prototype adapter.
    No code path here actuates a rejector or asserts production readiness.
    """
    if not np.isfinite(pixel_size_mm) or pixel_size_mm <= 0:
        raise ValueError("A positive calibrated pixel size is required")
    if set(recipe.get("dimensions", {})) != set(MEASUREMENT_NAMES):
        raise ValueError("Invalid recipe dimensions")

    reasons: list[str] = list(extra_reasons or [])
    if not simulation:
        reasons.append("PROTOTYPE_GEOMETRY_ADAPTER")
    measured: dict[str, dict] = {}
    if not recipe.get("production_approved", False):
        reasons.append("UNAPPROVED_RECIPE")
    if not recipe.get("calibration_id_side") or not recipe.get("calibration_id_top"):
        reasons.append("MISSING_CALIBRATION_RECORD")
    if not recipe.get("drawing_reference") or not recipe.get("part_number"):
        reasons.append("MISSING_DRAWING_OR_PART_ID")
    if not _image_is_usable(side):
        reasons.append("BAD_SIDE_IMAGE")
    if not _image_is_usable(top):
        reasons.append("BAD_TOP_IMAGE")

    if not ("BAD_SIDE_IMAGE" in reasons or "BAD_TOP_IMAGE" in reasons):
        cfg = LinkConfig(
            px_mm=pixel_size_mm,
            side_hw=side.shape,
            top_hw=top.shape,
            hole_pitch=float(6.0 if recipe["dimensions"]["pitch_mm"]["nominal"] is None
                             else recipe["dimensions"]["pitch_mm"]["nominal"]),
            gap_nom=float(3.0 if recipe["dimensions"]["gap_mm"]["nominal"] is None
                          else recipe["dimensions"]["gap_mm"]["nominal"]),
        )
        side_values = measure_side(side, cfg)
        top_values = measure_top(top, cfg)
        if side_values is None or top_values is None:
            reasons.append("UNMEASURABLE_GEOMETRY")
        else:
            for name, deviation in zip(MEASUREMENT_NAMES, np.r_[side_values, top_values]):
                spec = recipe["dimensions"][name]
                nominal, lower, upper = (spec.get(k) for k in ("nominal", "minimum", "maximum"))
                if nominal is None or lower is None or upper is None:
                    reasons.append(f"MISSING_LIMIT:{name}")
                    measured[name] = {"value": None, "deviation": float(deviation)}
                    continue
                nominal, lower, upper = float(nominal), float(lower), float(upper)
                if not all(np.isfinite(v) for v in (nominal, lower, upper)) or lower > upper:
                    reasons.append(f"INVALID_LIMIT:{name}")
                    continue
                value = nominal + float(deviation)
                measured[name] = {"value": value, "deviation": float(deviation),
                                  "minimum": lower, "maximum": upper}
                if not lower <= value <= upper:
                    reasons.append(f"OUT_OF_TOLERANCE:{name}")

    visual_scores = visual_scores or {}
    for label in recipe.get("visible_defects_to_inspect", []):
        threshold = recipe.get("visual_thresholds", {}).get(label)
        score = visual_scores.get(label)
        if threshold is None or score is None or not np.isfinite(score):
            reasons.append(f"VISUAL_CHECK_MISSING:{label}")
        elif not 0 <= float(score) <= 1 or not 0 <= float(threshold) <= 1:
            reasons.append(f"INVALID_VISUAL_SCORE:{label}")
        elif score >= threshold:
            reasons.append(f"VISUAL_DEFECT:{label}")

    return {
        "link_id": link_id,
        "part_number": recipe.get("part_number"),
        "recipe_revision": recipe.get("revision"),
        "calibration_id_side": recipe.get("calibration_id_side"),
        "calibration_id_top": recipe.get("calibration_id_top"),
        "dimensions": measured,
        "visual_scores": visual_scores,
        "simulation": simulation,
        "decision": "NOT_GOOD" if reasons else "GOOD",
        "reasons": reasons,
    }


if __name__ == "__main__":
    from generator import render_side, render_top, sample_theta

    recipe = load_recipe(Path(__file__).with_name("recipe.template.json"))
    cfg = LinkConfig(px_mm=0.04, side_hw=(192, 304), top_hw=(208, 304))
    rng = np.random.default_rng(7)
    theta = sample_theta(rng, cfg)
    result = inspect_link("synthetic-0001", render_side(theta, cfg, rng),
                          render_top(theta, cfg, rng), recipe, pixel_size_mm=cfg.px_mm)
    print(json.dumps(result, indent=2))
