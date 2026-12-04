"""One-command synthetic dataset, toy CNN, ONNX export, and conveyor app."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from demo_app import main as serve
from generate_demo import generate as generate_links
from generate_visual_demo import generate as generate_visual


HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "demo"
VISUAL_DATA = HERE / "data" / "visual_demo.npz"
CHECKPOINT = HERE / "artifacts" / "demo_visual.pt"
ONNX = HERE / "artifacts" / "demo_visual.onnx"


if __name__ == "__main__":
    if not (DATA / "manifest.json").exists():
        generate_links(DATA)
    if not VISUAL_DATA.exists():
        generate_visual(DATA, VISUAL_DATA)
    if not CHECKPOINT.exists():
        subprocess.run([sys.executable, str(HERE / "train_visual.py"),
                        "--data", str(VISUAL_DATA), "--output", str(CHECKPOINT),
                        "--epochs", "6", "--batch-size", "32"], check=True)
    if not ONNX.exists():
        subprocess.run([sys.executable, str(HERE / "export_visual.py"), "--format", "onnx",
                        "--checkpoint", str(CHECKPOINT), "--output", str(ONNX)], check=True)
    serve()
