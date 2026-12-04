# ExecuTorch and ONNX Runtime for the factory edge

**ExecuTorch is a strong candidate for the small visual CNN**, especially on a CPU-only or embedded station. Its XNNPACK delegate supports Windows x86/x64 CPUs, FP32 and 8-bit execution. PyTorch documents a model export path to a `.pte` file and an XNNPACK-specific INT8 calibration flow. ([Windows desktop support](https://docs.pytorch.org/executorch/stable/platforms-desktop.html), [XNNPACK](https://docs.pytorch.org/executorch/stable/android-xnnpack.html), [quantization](https://docs.pytorch.org/executorch/stable/backends/xnnpack/xnnpack-quantization.html))

For this project's Windows factory PC, **ONNX Runtime is the first integration baseline**. ExecuTorch 1.6 also ships prebuilt Windows C++ runtime libraries, so both are viable candidates. Its Python export tooling requires a compatible PyTorch version; keep that in a separate environment from this project's existing CUDA training setup. ([ExecuTorch 1.6 C++ integration](https://docs.pytorch.org/executorch/1.6/using-executorch-cpp.html), [ExecuTorch 1.6 package](https://pypi.org/project/executorch/1.6.0/), [ONNX Runtime install targets](https://onnxruntime.ai/docs/install/))

| Check | ONNX Runtime candidate | ExecuTorch candidate |
|---|---|---|
| Model artifact | `.onnx` | `.pte` lowered to XNNPACK |
| CPU optimization | CPU execution provider; static INT8 calibration available | XNNPACK; backend-specific PT2E INT8 calibration available |
| Windows integration | Published CPU runtime packages | Version 1.6 publishes Windows C++ libraries; include its DLLs in the station package |
| Production role | Visual crop model inference only | Visual crop model inference only |
| Online versus offline | Same local inference in both | Same local inference in both |

## Selection experiment, after the visual model exists

1. Freeze one trained FP32 model, input crop definitions, preprocessing, and held-out real-image set. The old `side_branch.pt` is not a valid candidate for this new visual-defect model.
2. Export it to ONNX Runtime and to ExecuTorch/XNNPACK. Inspect operator coverage; a successful export alone does not prove that every operator runs through XNNPACK. Use only one fixed model version for numerical comparisons.
3. Compare logits and final `GOOD`/`NOT_GOOD` decisions with the PyTorch reference across good, defective, blurry and borderline examples. Repeat after INT8 calibration with representative factory images.
4. On the **actual factory CPU**, measure p50/p95/p99 runtime, peak RAM, startup time, installed bytes, CPU load and 8-hour stability. Also measure the full trigger-to-rejector path: camera and calibrated geometry may dominate the small CNN.
5. Choose the smallest and simplest deployment that meets the factory's approved escape/false-reject and timing limits. Record the winning runtime, build, model hash and calibration image set in each release bundle.

ExecuTorch does not replace the camera driver, geometry measurement code, local decision rules, PLC interface, or connected/offline logging. It is an inference runtime for the proposed visual model.

## Prototype smoke result (not a factory selection)

On this development PC, the same **synthetically trained smoke checkpoint** was exported to both formats and tested on two synthetic crops, with 10 warmup calls and 100 timed inference calls per runtime. ONNX Runtime measured 1.047 ms median and 3.673 ms p99; ExecuTorch measured 2.314 ms median and 3.580 ms p99. Maximum absolute logit differences from PyTorch were 7.45e-9 and 2.98e-8 respectively. The ONNX artifact was 36,871 bytes and the ExecuTorch artifact 42,772 bytes; these figures exclude runtime libraries and Python. This validates export and execution, not defect accuracy, deployed footprint, or real line speed. Keep ONNX Runtime as the initial integration baseline until a real-model, real-hardware comparison meets the selection experiment above.
