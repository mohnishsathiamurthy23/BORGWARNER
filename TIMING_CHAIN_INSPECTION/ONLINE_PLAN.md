# Option 1: connected factory deployment

The edge station makes every sorting decision locally. A separate service receives records and supports reviewed updates when the network is available. This avoids placing network delay on the reject path.

## Build sequence

1. **Station and recipe:** fix the camera/lighting/trigger layout, part ID mapping, drawing-based recipe, calibration files, and PLC signal contract. Acquire a reference gauge set and real annotated link images.
2. **Common edge core:** implement image capture, quality gates, calibrated top/side measurements, local decision gate, indexed reject scheduling, durable local event queue, and operator display. Run the classical measurement baseline first.
3. **Visual model:** label defect crops, train the small CNN centrally or on a development GPU, export both ONNX and ExecuTorch/XNNPACK candidates, benchmark on the factory CPU, and retain FP32 unless INT8 passes the same release gates. Choose the qualified runtime using [RUNTIME_COMPARISON.md](RUNTIME_COMPARISON.md). Version model, recipe, calibration and training data together.
4. **Connected service:** ingest only queued results and selected evidence images over an authenticated, encrypted connection; provide lot/shift dashboards, drift alerts, searchable defect examples, and human review. Set retention and access rules with the factory.
5. **Update flow:** build a signed model/recipe bundle in a development environment, replay a fixed regression set, stage it on a pilot station, and roll it out only after quality approval. The edge station verifies the bundle before activation and keeps a rollback copy.
6. **Acceptance:** run a shadow period against manual/reference inspection; then perform defect challenges, borderline gauge tests, network-loss tests, latency tests, and physical rejector tests at production speed.

## Runtime behavior and failure cases

- Local SQLite or append-only files queue decisions when the uplink is down. Upload later with `link_id` plus station sequence as an idempotency key. Limit disk usage and raise an alarm before capacity is exhausted.
- The central service never returns a required per-link `GOOD` signal. If the service is unreachable, the local recipe and model continue. If local camera, calibration, inference, storage or PLC health fails, use the agreed safe reject/stop behavior.
- Keep raw image upload selective: every reject and sampled good links, subject to factory retention policy. The full local decision log retains recipe/model/calibration IDs for traceability.

## Done when

The connected pilot meets approved escape/false-reject limits, measurement-system capability, sustained line-rate p99 latency, correct physical sorting, recoverable queue replay, and controlled model rollback. Numerical targets must come from the factory's drawing, process risk and takt time.
