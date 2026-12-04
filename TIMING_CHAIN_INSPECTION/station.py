"""File-based station prototype: local decision and optional queued HTTPS upload.

This does not control a physical rejector. Camera/PLC adapters are future work.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from inspection import inspect_link, load_recipe
from visual_runtime import make_runner, score_pair


def load_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def open_log(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE IF NOT EXISTS events ("
                       "event_id TEXT PRIMARY KEY, recorded_utc TEXT NOT NULL, "
                       "payload TEXT NOT NULL, uploaded INTEGER NOT NULL DEFAULT 0)")
    connection.commit()
    return connection


def record(connection, payload: dict):
    event_id = str(uuid.uuid4())
    payload["event_id"] = event_id
    payload["recorded_utc"] = datetime.now(timezone.utc).isoformat()
    with connection:
        connection.execute("INSERT INTO events VALUES (?, ?, ?, 0)",
                           (event_id, payload["recorded_utc"], json.dumps(payload)))


def upload_pending(connection, endpoint: str, token: str):
    if not endpoint.startswith("https://"):
        raise ValueError("Connected mode requires an HTTPS endpoint")
    for event_id, payload in connection.execute(
            "SELECT event_id, payload FROM events WHERE uploaded=0 ORDER BY recorded_utc"):
        request = Request(endpoint, data=payload.encode("utf-8"), method="POST",
                          headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}",
                                   "Idempotency-Key": event_id})
        with urlopen(request, timeout=3) as response:
            if not 200 <= response.status < 300:
                raise RuntimeError(f"Upload returned HTTP {response.status}")
        with connection:
            connection.execute("UPDATE events SET uploaded=1 WHERE event_id=?", (event_id,))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", type=Path, required=True)
    parser.add_argument("--top", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--link-id", required=True)
    parser.add_argument("--pixel-size-mm", type=float, required=True)
    parser.add_argument("--log", type=Path, default=Path("inspection.sqlite3"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--runtime", choices=("onnx", "executorch"))
    parser.add_argument("--mode", choices=("offline", "connected"), default="offline")
    parser.add_argument("--endpoint", help="HTTPS records endpoint for connected mode")
    parser.add_argument("--simulation", action="store_true",
                        help="Allow GOOD in synthetic tests; never use for factory sorting")
    args = parser.parse_args()
    if bool(args.model) != bool(args.runtime):
        parser.error("--model and --runtime must be supplied together")
    connection = open_log(args.log)
    try:
        recipe = load_recipe(args.recipe)
        side, top = load_gray(args.side), load_gray(args.top)
        scores, extra = None, []
        if args.model and recipe.get("visual_rois"):
            try:
                scores = score_pair(side, top, recipe["visual_rois"],
                                    make_runner(args.runtime, args.model))
            except Exception as exc:
                extra.append(f"VISUAL_RUNTIME_FAULT:{type(exc).__name__}")
        result = inspect_link(args.link_id, side, top, recipe,
                              pixel_size_mm=args.pixel_size_mm,
                              visual_scores=scores, extra_reasons=extra,
                              simulation=args.simulation)
    except Exception as exc:
        result = {"link_id": args.link_id, "decision": "NOT_GOOD",
                  "reasons": [f"INSPECTION_FAULT:{type(exc).__name__}"], "dimensions": {},
                  "visual_scores": {}}
    if args.model and args.model.is_file():
        with args.model.open("rb") as model_file:
            result["model_sha256"] = hashlib.file_digest(model_file, "sha256").hexdigest()
    else:
        result["model_sha256"] = None
    record(connection, result)
    print(json.dumps(result, indent=2))
    print("SIMULATED sorter output:", result["decision"], "(no PLC attached)")
    if args.mode == "connected":
        token = os.environ.get("TIMING_CHAIN_API_TOKEN")
        if args.endpoint and token:
            try:
                upload_pending(connection, args.endpoint, token)
            except Exception as exc:
                print(f"Upload deferred; local record retained: {type(exc).__name__}", file=sys.stderr)
        else:
            print("Upload deferred; set --endpoint and TIMING_CHAIN_API_TOKEN", file=sys.stderr)
    connection.close()


if __name__ == "__main__":
    main()
