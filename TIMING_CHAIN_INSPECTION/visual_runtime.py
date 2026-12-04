"""CPU inference adapters and configured image crops for the visual classifier."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from labels import CONTEXTS, DEFECTS


def make_runner(format_name: str, model_path: str | Path):
    if format_name == "onnx":
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(model_path), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        return lambda crop, context: session.run(None, {"crop": crop, "context": context})[0]
    if format_name == "executorch":
        from executorch.runtime import Runtime

        method = Runtime.get().load_program(Path(model_path)).load_method("forward")
        return lambda crop, context: np.asarray(method.execute([crop, context])[0]).copy()
    raise ValueError("format_name must be 'onnx' or 'executorch'")


def score_pair(side: np.ndarray, top: np.ndarray, rois: list[dict], runner) -> dict[str, float]:
    """Maximum per-defect probability over all configured, indexed crops."""
    if not rois:
        raise ValueError("No visual regions configured")
    scores = {name: 0.0 for name in DEFECTS}
    for roi in rois:
        if roi.get("view") not in ("side", "top") or roi.get("context") not in CONTEXTS:
            raise ValueError("Visual region needs a valid view and context")
        image = side if roi["view"] == "side" else top
        x0, y0, x1, y1 = roi["box"]
        if not all(isinstance(v, int) for v in (x0, y0, x1, y1)):
            raise ValueError("Visual region coordinates must be integers")
        if not (0 <= x0 < x1 <= image.shape[1] and 0 <= y0 < y1 <= image.shape[0]):
            raise ValueError("Visual region lies outside the captured image")
        crop = image[y0:y1, x0:x1]
        if not np.isfinite(crop).all() or crop.min() < 0 or crop.max() > 1:
            raise ValueError("Visual crop must be finite grayscale in 0..1")
        gray = Image.fromarray(np.uint8(np.rint(crop * 255)), mode="L")
        resized = gray.resize((128, 128), Image.Resampling.BILINEAR)
        tensor = np.ascontiguousarray(np.asarray(resized, dtype=np.float32)[None, None] / 255.0)
        context = np.zeros((1, len(CONTEXTS)), dtype=np.float32)
        context[0, CONTEXTS.index(roi["context"])] = 1.0
        logits = np.asarray(runner(tensor, context), dtype=np.float32)
        if logits.shape != (1, len(DEFECTS)) or not np.isfinite(logits).all():
            raise ValueError("Visual model returned invalid logits")
        probability = 1.0 / (1.0 + np.exp(-np.clip(logits[0], -50, 50)))
        for label, value in zip(DEFECTS, probability):
            scores[label] = max(scores[label], float(value))
    return scores
