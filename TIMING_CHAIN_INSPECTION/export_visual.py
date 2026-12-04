"""Export the same frozen crop classifier to ONNX or ExecuTorch/XNNPACK."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

from labels import CONTEXTS, DEFECTS
from visual_model import MicroGaugeVisual


def load_model(checkpoint: Path | None, smoke: bool) -> MicroGaugeVisual:
    if checkpoint is None and not smoke:
        raise ValueError("Provide --checkpoint from reviewed training data, or --smoke for a random model")
    model = MicroGaugeVisual().eval()
    if checkpoint is not None:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if tuple(payload["defects"]) != DEFECTS or tuple(payload["contexts"]) != CONTEXTS:
            raise ValueError("Checkpoint class or context order differs from this model")
        model.load_state_dict(payload["state_dict"])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--format", choices=("onnx", "executorch"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Export random weights for compatibility testing only")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = load_model(args.checkpoint, args.smoke)
    sample = (torch.zeros(1, 1, 128, 128), torch.zeros(1, len(CONTEXTS)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.format == "onnx":
        try:
            import onnx  # noqa: F401
        except ImportError as exc:
            raise SystemExit("ONNX export needs: pip install onnx") from exc
        torch.onnx.export(model, sample, str(args.output), input_names=["crop", "context"],
                          output_names=["defect_logits"], opset_version=18, dynamo=False,
                          dynamic_axes={"crop": {0: "batch"}, "context": {0: "batch"},
                                        "defect_logits": {0: "batch"}})
    else:
        # ExecuTorch invokes the flatc executable from the active environment.
        os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
        try:
            from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
            from executorch.backends.xnnpack.utils.configs import get_transform_passes
            from executorch.exir import to_edge_transform_and_lower
        except ImportError as exc:
            raise SystemExit("ExecuTorch export needs a compatible executorch and torch environment") from exc
        program = to_edge_transform_and_lower(
            torch.export.export(model, sample), partitioner=[XnnpackPartitioner()],
            transform_passes=get_transform_passes()).to_executorch()
        args.output.write_bytes(program.buffer)
    print(f"Wrote {args.output} ({args.output.stat().st_size} bytes)"
          + (" [RANDOM WEIGHTS - NOT FOR SORTING]" if args.smoke else ""))


if __name__ == "__main__":
    main()
