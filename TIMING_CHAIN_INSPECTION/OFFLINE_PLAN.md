# Option 2: fully offline factory deployment

Use the same TwinView MicroGauge edge code and decision recipe. The inspection PC and PLC operate on an isolated factory network or direct cable; **no internet, cloud inference or online licence check is needed to inspect links**.

## Build sequence

1. Complete the common station, measurement, visual-model and rejector work described in [ARCHITECTURE.md](ARCHITECTURE.md). Run inference with the locally qualified CPU runtime from [RUNTIME_COMPARISON.md](RUNTIME_COMPARISON.md); start with geometry-only if the visual model does not fit the target CPU or timing budget.
2. Package the exact runtime, model (`.pte` for ExecuTorch or `.onnx` for ONNX Runtime), recipe, calibration and dependencies into a versioned installer. Validate it on a clean offline machine and retain the previous working bundle. If ExecuTorch wins on Windows, package and test the matching runtime DLLs from its Windows release.
3. Store local results in SQLite or append-only files. Provide a local operator view for counts, reasons, measured dimensions, camera health and disk status. Include export of reviewed records and sampled images to removable media with checksums.
4. Bring updates in on approved removable media. Verify signature, version, recipe compatibility and checksums; run a fixed local replay test before activation. Require an operator-approved switch between links and offer immediate rollback.
5. Test with network adapters disabled, then test power loss, restart, disk pressure, camera unplugging, calibration expiry, model corruption, uncertain parts, PLC disconnects and rejector feedback failure.
6. Validate the offline line at production speed with a reference gauge set and physical challenge samples, including defects close to the drawing limits.

## Runtime behavior and failure cases

- A local watchdog supervises camera capture, model process, disk and PLC heartbeat. A missing or late result takes the approved `NOT_GOOD`/quarantine or stop path.
- Rotate logs and evidence by a documented retention policy. Alert before disk exhaustion; never silently overwrite unsent required traceability records.
- Engineers can train and test updated models elsewhere, then carry **only a reviewed release bundle** to the isolated line. The factory station does not retrain itself during production.

## Done when

The offline pilot passes the same metrology, defect and rejector gates as the connected pilot and runs for the agreed soak period with all external connectivity disabled. Numeric targets depend on the actual line speed and quality requirements.
