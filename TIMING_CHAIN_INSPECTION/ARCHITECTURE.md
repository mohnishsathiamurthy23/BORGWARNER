# TwinView MicroGauge architecture

## Per-link signal path

```text
encoder/trigger + link ID
  -> synchronized top and side exposures with fixed backlight/ring light
  -> image quality and part-presence checks
  -> calibrated geometry: edges, circles, pose, dimensions, confidence
  -> small visual model on selected crops: missing/wrong component, visible damage, rivet state
  -> deterministic gate: drawing limits + uncertainty + visual scores + health checks
  -> GOOD or NOT_GOOD to local PLC; detailed reason and dimensions to local log
```

The same executable and model run in both deployment options. All capture, measurement, classification, and PLC control happen at the factory edge. Connectivity is for records and reviewed model updates only.

## Why the split architecture fits limited hardware

Use full-resolution pixels **only** for calibrated edge and circle measurements. Extract a few small grayscale crops around the plate edges, pin/rivet ends, and bushes for a **depthwise-separable CNN** with shared stem and small defect heads. The first implemented model has 8,109 parameters and takes 128×128 grayscale crops. Increase its capacity only if real defect recall requires it and the factory CPU can meet timing. The model predicts visible defect probabilities and image-quality flags, not millimetres from downsampled images. Its accuracy and speed are not yet established.

Concrete first model: one 3×3 grayscale stem with 16 channels; four depthwise 3×3 plus pointwise 1×1 blocks with channel widths 16, 24, 32 and 48; stride 2 at block transitions; global average pooling; a 64-unit shared layer; then heads for `component_missing`, `wrong_assembly`, `rivet_fault`, `visible_damage`, and `bad_image`. Apply the **same weights** to each fixed-size crop and aggregate crop scores by defect type (for example, maximum score over all pin-end crops). Keep position/crop identity as a small one-hot input to the final layer. Confirm parameter count and latency after implementation; reduce crops before adding a larger network. Use separate models only if one shared model demonstrably misses a defect family.

Training uses real annotated crops, with class weighting or hard-example sampling for rare defects. Keep borderline and visually ambiguous examples in validation. Compare against the geometry-only baseline and the current synthetic CNN, and tune each score threshold on held-out production lots. The small model must never override a hard dimensional rejection.

Export the same visual model for **both ONNX Runtime and ExecuTorch/XNNPACK**. Benchmark FP32 first, then calibrate INT8 with representative factory images if it preserves the required defect recall and borderline decisions. Compare p99 end-to-end latency, memory, installed footprint, operator coverage, numerical agreement and deployment effort on the actual edge PC. Use the better-qualified runtime in both connected and offline builds; the sorting contract stays identical. ([ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/quantization), [ExecuTorch XNNPACK quantization](https://docs.pytorch.org/executorch/stable/backends/xnnpack/xnnpack-quantization.html))

ExecuTorch runs **only the small visual model** in this design. Camera capture, calibrated geometry, the decision gate, logging and PLC control remain ordinary application code. See [RUNTIME_COMPARISON.md](RUNTIME_COMPARISON.md) for the selection test and Windows packaging constraint.

Start with conventional edge/circle fitting and a deterministic rules baseline. The neural model is an added detector for visual faults that geometry does not explain. If the camera or lighting cannot resolve a defect, change optics or add a view; a larger model cannot restore missing visual information.

## Existing project defect mapping

The old project defines **deviations from nominal** in `CUDA_ENABLED/branches.py`, `generator.py`, and `classical.py`. The last file's numerical reject limits are marked placeholders. For a new part recipe, convert each deviation to the corresponding **actual drawing dimension** before comparing with minimum and maximum values. Each result must also include value in mm/degrees, confidence or repeatability estimate, and image-quality status. Concentricity is a nonnegative offset; its acceptable range will usually differ from a signed deviation, so use the drawing's definition.

| Family | Existing measurements | Initial inspection method | Production decision source |
|---|---|---|---|
| Plate gap | `gap_mm` | Side-view calibrated opposing edges | Drawing gap range + gauge uncertainty |
| Bush extrusion/protrusion | `ext_tl_mm`, `ext_tr_mm`, `ext_bl_mm`, `ext_br_mm` | Side-view edge-to-bush distances | Drawing limits at each location |
| Plate tilt | `tilt_deg` | Side-view fitted plate lines | Drawing angle limit |
| Hole or pin pitch | `pitch_mm` | Top-view fitted centres | Drawing centre spacing limit |
| Bore/bush concentricity | `conc_l_mm`, `conc_r_mm` | Top-view centres and circles | Drawing concentricity limit |
| Skew | `skew_deg` | Top-view centre-line/plate axis | Drawing angular limit |

The first release should additionally label visible **missing plate/bush/pin**, wrong component/assembly, pin-end or rivet deformation, visible cracks, chips and severe surface damage where optics can see them. These require real defect examples and explicit viewing criteria. The previous generator does **not** model them. Pin protrusion, plate thickness, outer contour and hole diameter may be added as separate measurements if the drawing and camera views require them; they are not represented by the ten current targets. A manufacturer reports optical checks of missing components, short pins and riveting faults in chain production. ([FB Ketten](https://www.fb-ketten.de/en/download?cid=3240&file=files%2Ffb-ketten%2Fdownload%2Fquality_chains.pdf))

## Decision contract

Each indexed link produces `{link_id, timestamp, recipe_id, calibration_id, model_id, dimensions, defect_scores, quality_flags, decision, reasons}`. A geometric out-of-tolerance result or confirmed visible defect yields `NOT_GOOD`. Missing view, calibration failure, invalid part ID, low confidence, unmeasurable geometry, inconsistent dimensions, model/runtime failure, or deadline miss yields `NOT_GOOD` with reason `REVIEW`/`FAULT`; the line may also stop according to the factory's PLC policy. Only a complete, valid result within approved limits yields `GOOD`.

Assign each captured link an encoder index and keep the decision associated with that index through the rejector. Confirm the reject event with a sensor; log mismatches. Never send an unverified late decision to the next link. The rejector timing and fail-state must be tested on the actual machine.

The current synthetic generator is useful for code and geometry smoke tests. `inspection.py` reuses its geometry code only as a prototype adapter and never accepts a real part by default. Real-image training, a calibrated production measurement adapter, metrology validation and PLC integration are mandatory before using this design to accept product.
