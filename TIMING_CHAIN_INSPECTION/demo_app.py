"""Local browser conveyor: inspect one synthetic link per request."""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from generate_demo import generate
from generate_visual_demo import DEMO_ROIS, crop_for
from inspection import inspect_link, load_recipe
from labels import DEFECTS
from visual_runtime import make_runner, score_pair


HERE = Path(__file__).resolve().parent
STATIC = HERE / "demo_ui"


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


class DemoState:
    def __init__(self, data: Path, model: Path | None):
        if not (data / "manifest.json").exists():
            generate(data)
        self.data = data.resolve()
        self.manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("kind") != "SYNTHETIC_DEMO_ONLY":
            raise ValueError("This application only accepts a synthetic demo manifest")
        self.recipe = load_recipe(data / self.manifest["recipe"])
        if not self.recipe.get("simulation_only"):
            raise ValueError("Demo recipe must be explicitly simulation-only")
        self.runner = make_runner("onnx", model) if model else None
        if self.runner:
            self.recipe["visual_rois"] = DEMO_ROIS
            self.recipe["visible_defects_to_inspect"] = list(DEFECTS)
            self.recipe["visual_thresholds"] = {name: 0.95 for name in DEFECTS}
        self.lock = threading.Lock()
        self.index = 0
        self.history: list[dict] = []

    def summary(self) -> dict:
        upcoming = self.manifest["items"][self.index] if self.index < len(self.manifest["items"]) else None
        return {"total": len(self.manifest["items"]), "processed": self.index,
                "ok": sum(x["decision"] == "GOOD" for x in self.history),
                "ng": sum(x["decision"] == "NOT_GOOD" for x in self.history),
                "model": "geometry + visual CNN" if self.runner else "geometry",
                "finished": self.index >= len(self.manifest["items"]),
                "upcoming": {"link_id": upcoming["link_id"],
                             "top_image": "/data/" + upcoming["top"]} if upcoming else None,
                "history": self.history[-8:]}

    def next(self) -> dict:
        with self.lock:
            if self.index >= len(self.manifest["items"]):
                return {"finished": True, "state": self.summary()}
            item = self.manifest["items"][self.index]
            side = load_image(self.data / item["side"])
            top = load_image(self.data / item["top"])
            visual_scores = None
            extra_reasons = []
            if self.runner and self.recipe.get("visual_rois"):
                try:
                    visual_scores = score_pair(side, top, self.recipe["visual_rois"], self.runner)
                except Exception as exc:
                    extra_reasons.append(f"VISUAL_RUNTIME_FAULT:{type(exc).__name__}")
            result = inspect_link(item["link_id"], side, top, self.recipe,
                                  pixel_size_mm=self.manifest["pixel_size_mm"],
                                  visual_scores=visual_scores, extra_reasons=extra_reasons,
                                  simulation=True)
            result["expected_decision"] = item["expected_decision"]
            result["injected_dimensional_defect"] = item["injected_dimensional_defect"]
            result["top_image"] = "/data/" + item["top"]
            result["side_image"] = "/data/" + item["side"]
            self.index += 1
            self.history.append({"link_id": item["link_id"], "decision": result["decision"],
                                 "reasons": result["reasons"]})
            return {"result": result, "state": self.summary()}

    def reset(self) -> dict:
        with self.lock:
            self.index = 0
            self.history.clear()
            return self.summary()


def handler_for(state: DemoState):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, payload: dict, status: int = 200):
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def serve_file(self, path: Path, content_type: str):
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def serve_crop(self, item: dict, context: str):
            if context.startswith("side_"):
                # Wider display crop keeps both plate edges visible; inference uses DEMO_ROIS.
                box = (18, 10, 130, 182) if context == "side_left" else (174, 10, 286, 182)
                with Image.open(state.data / item["side"]) as source:
                    image = source.convert("L").crop(box).resize((128, 128), Image.Resampling.BILINEAR)
            else:
                image = crop_for(item, context, state.data)
            output = BytesIO()
            image.save(output, format="PNG")
            body = output.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/state":
                self.send_json(state.summary())
                return
            static_files = {"/": ("index.html", "text/html; charset=utf-8"),
                            "/app.css": ("app.css", "text/css; charset=utf-8"),
                            "/app.js": ("app.js", "text/javascript; charset=utf-8")}
            if path in static_files:
                filename, content_type = static_files[path]
                self.serve_file(STATIC / filename, content_type)
                return
            if path.startswith("/crop/"):
                parts = path.split("/")
                if len(parts) == 4 and parts[3] in {roi["context"] for roi in DEMO_ROIS}:
                    item = next((item for item in state.manifest["items"]
                                 if item["link_id"] == parts[2]), None)
                    if item:
                        self.serve_crop(item, parts[3])
                        return
            if path.startswith("/data/"):
                filename = path.removeprefix("/data/")
                allowed = {i[view] for i in state.manifest["items"] for view in ("top", "side")}
                if filename in allowed:
                    self.serve_file(state.data / filename, "image/png")
                    return
            self.send_error(404)

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                if path == "/api/next":
                    self.send_json(state.next())
                elif path == "/api/reset":
                    self.send_json(state.reset())
                else:
                    self.send_error(404)
            except Exception as exc:
                self.send_json({"error": f"Inspection failed: {type(exc).__name__}: {exc}"}, 500)

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=HERE / "data" / "demo")
    parser.add_argument("--model", type=Path, help="Trained ONNX visual CNN; defaults to artifacts/demo_visual.onnx if present")
    parser.add_argument("--geometry-only", action="store_true", help="Ignore the available visual CNN")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    default_model = HERE / "artifacts" / "demo_visual.onnx"
    selected_model = None if args.geometry_only else args.model or (default_model if default_model.exists() else None)
    state = DemoState(args.data, selected_model)
    server = ThreadingHTTPServer((args.host, args.port), handler_for(state))
    print(f"Synthetic inspection demo: http://{args.host}:{args.port}/")
    print(f"{state.summary()['total']} links | {state.summary()['model']} | Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
