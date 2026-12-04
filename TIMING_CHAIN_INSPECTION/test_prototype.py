"""Safety and interface checks for the file-based inspection prototype."""

import json
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from inspection import MEASUREMENT_NAMES, inspect_link, load_recipe
from collector import make_handler
from demo_app import DemoState
from generate_demo import generate
from train_visual import split_by_group
from visual_runtime import score_pair

from generator import LinkConfig, render_side, render_top, sample_theta


class InspectionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = LinkConfig(px_mm=.04, side_hw=(192, 304), top_hw=(208, 304))
        rng = np.random.default_rng(7)
        theta = sample_theta(rng, cls.cfg)
        cls.side = render_side(theta, cls.cfg, rng)
        cls.top = render_top(theta, cls.cfg, rng)
        cls.template = load_recipe(Path(__file__).with_name("recipe.template.json"))

    def make_test_recipe(self):
        recipe = json.loads(json.dumps(self.template))
        recipe.update(part_number="SYNTHETIC-TEST", drawing_reference="TEST-ONLY",
                      calibration_id_side="SIMULATED", calibration_id_top="SIMULATED",
                      production_approved=True)
        for name in MEASUREMENT_NAMES:
            nominal = self.cfg.gap_nom if name == "gap_mm" else self.cfg.hole_pitch if name == "pitch_mm" else 0.0
            recipe["dimensions"][name].update(nominal=nominal, minimum=nominal-1,
                                               maximum=nominal+1)
        return recipe

    def test_template_never_accepts(self):
        result = inspect_link("one", self.side, self.top, self.template,
                              pixel_size_mm=self.cfg.px_mm)
        self.assertEqual(result["decision"], "NOT_GOOD")
        self.assertIn("UNAPPROVED_RECIPE", result["reasons"])

    def test_dimension_rejects_and_bad_image_rejects(self):
        recipe = self.make_test_recipe()
        good = inspect_link("one", self.side, self.top, recipe, pixel_size_mm=self.cfg.px_mm,
                            simulation=True)
        self.assertEqual(good["decision"], "GOOD")
        recipe["dimensions"]["gap_mm"]["maximum"] = self.cfg.gap_nom - .01
        bad = inspect_link("one", self.side, self.top, recipe, pixel_size_mm=self.cfg.px_mm,
                           simulation=True)
        self.assertIn("OUT_OF_TOLERANCE:gap_mm", bad["reasons"])
        self.assertEqual(bad["decision"], "NOT_GOOD")
        blank = inspect_link("one", np.zeros_like(self.side), self.top,
                             self.make_test_recipe(), pixel_size_mm=self.cfg.px_mm,
                             simulation=True)
        self.assertIn("BAD_SIDE_IMAGE", blank["reasons"])
        self.assertEqual(blank["decision"], "NOT_GOOD")

    def test_missing_visual_check_rejects(self):
        recipe = self.make_test_recipe()
        recipe["visible_defects_to_inspect"] = ["rivet_fault"]
        recipe["visual_thresholds"] = {"rivet_fault": .7}
        missing = inspect_link("one", self.side, self.top, recipe, pixel_size_mm=self.cfg.px_mm)
        self.assertIn("VISUAL_CHECK_MISSING:rivet_fault", missing["reasons"])
        detected = inspect_link("one", self.side, self.top, recipe,
                                pixel_size_mm=self.cfg.px_mm,
                                visual_scores={"rivet_fault": .8})
        self.assertIn("VISUAL_DEFECT:rivet_fault", detected["reasons"])

    def test_crop_scoring_and_group_split(self):
        roi = [{"view": "side", "context": "side_left", "box": [0, 0, 64, 64]}]
        scores = score_pair(self.side, self.top, roi,
                            lambda crop, context: np.ones((1, 5), dtype=np.float32))
        self.assertEqual(set(scores), {"component_missing", "wrong_assembly",
                                       "rivet_fault", "visible_damage", "bad_image"})
        groups = np.array(["lot-a", "lot-a", "lot-b", "lot-b", "lot-c"])
        train, val = split_by_group(groups)
        self.assertTrue(set(groups[train]).isdisjoint(set(groups[val])))

    def test_connected_collector_auth_and_idempotency(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "events.sqlite3"
            with closing(sqlite3.connect(database)) as connection:
                with connection:
                    connection.execute("CREATE TABLE events (event_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(database, "test-token"))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/events"
                payload = json.dumps({"event_id": "evt-1", "decision": "NOT_GOOD"}).encode()
                def send(token):
                    return urlopen(Request(url, data=payload, method="POST", headers={
                        "Authorization": f"Bearer {token}", "Idempotency-Key": "evt-1"}), timeout=2)
                with self.assertRaises(HTTPError) as error:
                    send("wrong-token")
                self.assertEqual(error.exception.code, 401)
                error.exception.close()
                for _ in range(2):
                    with send("test-token") as response:
                        self.assertEqual(response.status, 200)
                with closing(sqlite3.connect(database)) as connection:
                    count = connection.execute("SELECT COUNT(*) FROM events").fetchone()[0]
                self.assertEqual(count, 1)
            finally:
                server.shutdown()
                thread.join(timeout=2)
                server.server_close()

    def test_synthetic_conveyor_decides_each_link(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = generate(root, count=4, seed=21)
            app = DemoState(root, model=None)
            results = [app.next()["result"] for _ in manifest["items"]]
            self.assertEqual([r["decision"] for r in results],
                             [i["expected_decision"] for i in manifest["items"]])
            self.assertEqual(app.summary()["ok"], 2)
            self.assertEqual(app.summary()["ng"], 2)
            self.assertTrue(app.next()["finished"])
            self.assertEqual(app.reset()["processed"], 0)


if __name__ == "__main__":
    unittest.main()
