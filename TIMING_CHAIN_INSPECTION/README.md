# Timing-chain link inspection: build plan

This folder specifies a new, low-compute inspection system for **one indexed chain link at a time**. It produces a measured dimension record and a `GOOD` or `NOT_GOOD` sorting signal. A `REVIEW` reason is retained in the record but routes to the `NOT_GOOD` or quarantine path until an operator resolves it. Both the connected and fully offline builds use the same local decision engine. A network outage must never delay or change the reject signal.

The architecture is **TwinView MicroGauge**: calibrated top and side image measurements, a small visual defect model, and a deterministic decision gate. See [ARCHITECTURE.md](ARCHITECTURE.md) for the pipeline and defect mapping, [RUNTIME_COMPARISON.md](RUNTIME_COMPARISON.md) for ExecuTorch versus ONNX Runtime, [ONLINE_PLAN.md](ONLINE_PLAN.md) for the connected build, and [OFFLINE_PLAN.md](OFFLINE_PLAN.md) for the air-gapped build. [recipe.template.json](recipe.template.json) lists the part-specific information needed before accepting real parts.

## Run the synthetic conveyor app

From the repository root:

```powershell
.\.venv\Scripts\python.exe TIMING_CHAIN_INSPECTION\run_demo.py
```

Open **http://127.0.0.1:8765/**. Use **Start line** for continuous inspection, **Step one** to inspect a single link, **Pause line**, **Reset**, and the speed control. The app animates each link into the scan zone, runs Python measurement and optional ONNX visual inference, then routes it to OK or NG and shows ten dimensions and the reasons. [FLOWCHARTS.md](FLOWCHARTS.md) contains the project flowchart and custom-architecture chart.

![Synthetic timing-chain inspection monitor](docs/inspection-monitor.png)

The inspection monitor shows four magnified camera regions, crosshair/ROI guides, and per-camera judged lists. Green or red guides follow the measured check result; their positions are illustrative, not measured defect contours. Restart `run_demo.py` after changing its Python files so the camera endpoints update.

The repository includes 24 paired synthetic top/side images (12 OK and 12 NG), 480 toy visual-defect crops, a small CNN checkpoint, and an ONNX model. The first run regenerates missing demo files; later runs reuse them. `generate_demo.py --count 24 --seed 42` regenerates the link dataset explicitly; `generate_visual_demo.py` makes the crop dataset. The toy visual marks are deliberately simple overlays for exercising the training and inference path, **not realistic chain defects**. The OK/NG demo uses illustrative dimensional limits and `simulation=True`; outside simulation the prototype geometry adapter blocks acceptance. The browser app has no camera, actuator, or PLC connection.

## Prototype now in this folder

`inspection.py` runs the ten existing geometry measurements through a fail-closed decision gate. `station.py` reads a top/side image pair, stores a SQLite record, and optionally uploads queued records after deciding. It prints a **simulated** sorter output; it has no camera trigger or PLC connection. The legacy geometry adapter still assumes the synthetic link shape, and the default station always marks it `NOT_GOOD` with `PROTOTYPE_GEOMETRY_ADAPTER`. `--simulation` permits a `GOOD` result only for test fixtures.

`visual_model.py` implements the 8,109-parameter crop classifier. `prepare_crops.py` accepts a reviewed CSV of cropped real images, and `train_visual.py` splits by production group/lot before training. `export_visual.py` creates ONNX or ExecuTorch/XNNPACK artifacts; `visual_runtime.py` applies either one to ROIs configured in the recipe. `benchmark_visual.py` compares runtime logits and inference latency against the same PyTorch checkpoint. The generated demo checkpoint is trained only on toy synthetic marks; no real defect dataset or production-trained checkpoint is supplied.

From the repository root, run the safe synthetic measurement demonstration and tests:

```powershell
.\.venv\Scripts\python.exe TIMING_CHAIN_INSPECTION\inspection.py
cd TIMING_CHAIN_INSPECTION
..\.venv\Scripts\python.exe -m unittest -v test_prototype.py
```

For a reviewed visual dataset, create `annotations.csv` with columns `image_path,group,context,component_missing,wrong_assembly,rivet_fault,visible_damage,bad_image`. Each row names one already cropped image, one lot/group, one context from `labels.py`, and five 0/1 labels. Then run `prepare_crops.py --manifest annotations.csv --output data/visual.npz` followed by `train_visual.py --data data/visual.npz --output artifacts/visual.pt`. The scripts reject missing fields and group splits with fewer than two lots. The export command requires that checkpoint; `--smoke` exports random weights for compatibility checks only.

`requirements-edge-onnx.txt` covers CPU inference. `requirements-export-onnx.txt` covers ONNX export. ExecuTorch 1.6 uses [its own compatible PyTorch 2.15 environment](requirements-executorch.txt); keep it apart from the existing CUDA 12.8 training environment. The selected runtime belongs in both online and offline builds. A real camera/PLC adapter, metrology validation, defect labels, and approved recipe are still required before any production sorting.

Run the file-based offline station from this folder with a top/side image pair and the template recipe:

```powershell
..\.venv\Scripts\python.exe station.py --top path\to\top.png --side path\to\side.png --recipe recipe.template.json --link-id test-001 --pixel-size-mm 0.04 --log artifacts\events.sqlite3 --mode offline
```

The template and prototype geometry keep the decision at `NOT_GOOD`; the pixel size above is an example, not a calibration. Add `--model artifacts\visual.onnx --runtime onnx` only after training and exporting a real visual model and configuring `visual_rois`, `visible_defects_to_inspect`, and thresholds in the recipe. For a connected test, run `collector.py --database artifacts\server.sqlite3 --certificate path\to\server.crt --private-key path\to\server.key` on a separate trusted host, set `TIMING_CHAIN_API_TOKEN` on both ends, and add `--mode connected --endpoint https://host:8443/events` to the station command. The station sends the local sorting decision before attempting the upload. Use a certificate trusted by the station; never disable TLS verification.

## Scope and assumptions

- Initial target: one assembled bush/plate link viewed from top and side at a repeatable inspection station. If the actual timing-chain design or fixture exposes different features, the measurement recipe and camera views must change.
- The current `CUDA_ENABLED` generator supplies **synthetic** paired images and ten measurements. Its geometry, limits, and labels are placeholders. Existing `side_branch.pt` is an experiment, not a production-ready sorter.
- The dimensions and tolerances in the engineering drawing are the source of truth. **No current numerical tolerance is authorized for production sorting.** Keep production release blocked until the recipe is filled and metrology validation passes.
- The recipe template describes actual drawing dimensions. The ten values emitted by the existing prototype are deviations, so the implementation must map them to absolute dimensions and document each sign convention before sorting.
- Optical images can check visible surfaces and geometry. Internal hardening, buried cracks, material grade, and fatigue strength need separate evidence or tests.

## Common release gates

1. Obtain drawings, part variants, critical-to-quality characteristics, permitted defect catalogue, line speed, rejector distance, and available camera/PLC hardware.
2. Calibrate each camera with a traceable target. Measure repeatability and reproducibility against a reference gauge; check lighting, lens distortion, pose, and vibration. This is necessary because millimetre decisions depend on calibrated pixels. OpenCV documents the calibration workflow, and AIAG's MSA material covers gauge studies. ([OpenCV](https://docs.opencv.org/4.10.0/d7/d21/tutorial_interactive_calibration.html), [AIAG](https://www.aiag.org/training-and-resources/elearning/details/ELMS))
3. Collect real images and ground-truth measurements for good parts, every known defect, borderline parts, and each part variant. Split validation by production lot, date, machine, and camera so near-duplicates cannot inflate performance.
4. Fix the decision recipe from drawing limits, measured gauge uncertainty, and the factory's acceptable escape/false-reject rates. Independently verify the physical rejector against part IDs and encoder positions.
5. Measure p99 time from trigger through camera, inference, decision, and actuator command at line speed. Release only if it fits the actual travel time to the rejector with margin.

An industry chain manufacturer describes optical checks for missing components, short pins, and faulty riveting; these motivate visual inspection targets but do not establish this project's tolerances. ([FB Ketten, optical component inspection](https://www.fb-ketten.de/en/download?cid=3240&file=files%2Ffb-ketten%2Fdownload%2Fquality_chains.pdf))
