"""Compare ONNX Runtime or ExecuTorch logits with the same PyTorch checkpoint."""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from export_visual import load_model
from train_visual import load_arrays
from visual_runtime import make_runner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--format", choices=("onnx", "executorch"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    if args.samples < 1 or args.iterations < 1 or args.warmup < 0:
        parser.error("samples and iterations must be positive; warmup cannot be negative")
    crops, contexts, _, _ = load_arrays(args.data)
    reference = load_model(args.checkpoint, smoke=False)
    runner = make_runner(args.format, args.model)
    inputs_and_expected = []
    max_difference = 0.0
    for crop, context in zip(crops[:args.samples], contexts[:args.samples]):
        inputs = (np.ascontiguousarray(crop[None]), np.ascontiguousarray(context[None]))
        with torch.no_grad():
            expected = reference(*(torch.from_numpy(x) for x in inputs)).numpy()
        inputs_and_expected.append((inputs, expected))
    if not inputs_and_expected:
        raise ValueError("No samples to benchmark")
    for index in range(args.warmup):
        runner(*inputs_and_expected[index % len(inputs_and_expected)][0])
    times = []
    for index in range(args.iterations):
        inputs, expected = inputs_and_expected[index % len(inputs_and_expected)]
        started = time.perf_counter_ns()
        actual = runner(*inputs)
        times.append((time.perf_counter_ns() - started) / 1e6)
        if actual.shape != expected.shape or not np.isfinite(actual).all():
            raise RuntimeError("Runtime output has wrong shape or non-finite values")
        max_difference = max(max_difference, float(np.max(np.abs(actual - expected))))
    print(f"{args.format}: {len(inputs_and_expected)} distinct crops, {len(times)} timed calls, "
          f"median {statistics.median(times):.3f} ms, "
          f"p95 {np.percentile(times, 95):.3f} ms, p99 {np.percentile(times, 99):.3f} ms, "
          f"max logit difference {max_difference:.6g}, model {args.model.stat().st_size} bytes")
    print("Inference-only timings. Camera, geometry, decision and actuator time are additional.")


if __name__ == "__main__":
    main()
