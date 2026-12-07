"""The web export uses camera look headings and the repository's Unity axes."""
import base64
from http.client import HTTPConnection
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from heightmap_image.geometry_detail_study import _digest
from heightmap_image.studio_server import StudioServer
from heightmap_image.terrain_studio import generate, stage09_checkpoint


STATUS = dict(model="fixture", device="cpu", native_size=5, image_size=16,
              default_extent_m=128., checkpoint_sha256="1" * 64)


def view(heading, color):
    stream = BytesIO()
    Image.new("RGB", (12, 10), color).save(stream, format="PNG")
    return {"name": f"view-{color}", "heading": heading,
            "image": "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()}


class StudioTests(unittest.TestCase):
    def test_rotated_camera_frames_are_aligned_before_median_and_unity_flip(self):
        # Distinct spots at every edge; labels in the predictions below come
        # from each camera's own far/top, near/bottom, left and right.
        world = np.zeros((5, 5), np.float32)
        world[0, 2], world[2, -1], world[-1, 2], world[2, 0] = 10, 20, -30, -40
        frames = []
        for top, right, bottom, left in [(10, 20, -30, -40), (20, -30, -40, 10),
                                         (-30, -40, 10, 20), (-40, 10, 20, -30)]:
            frame = np.zeros_like(world)
            frame[0, 2], frame[2, -1], frame[-1, 2], frame[2, 0] = top, right, bottom, left
            frames.append(frame)
        inputs = [view(h, c) for h, c in zip("NESW", ("red", "green", "blue", "black"))]
        result, content = generate({"resolution": 33, "views": inputs}, STATUS, lambda *_: frames.pop(0))
        self.assertEqual(result["spread_max_m"], 0.)
        self.assertTrue(result["disagreement"].startswith("data:image/png;"))
        with ZipFile(BytesIO(content)) as archive:
            self.assertIsNone(archive.testzip())
            self.assertEqual(len(archive.read("heightmap.raw")), 2 * 33**2)
            for name in ["height_m.npy"] + [item["height_file"] for item in result["views"]]:
                np.testing.assert_array_equal(np.load(BytesIO(archive.read(name))), world)
            raw = np.frombuffer(archive.read("heightmap.raw"), "<u2").reshape(33, 33)
            png = np.asarray(Image.open(BytesIO(archive.read("heightmap.png"))))
            np.testing.assert_array_equal(raw, png[::-1])
            meta = json.loads(archive.read("unity.json"))
            self.assertEqual(meta["terrain_size_x_m"], 128.)
            self.assertFalse(meta["unity_flip_vertically"])
            decoded = meta["terrain_position_y_m"] + raw.astype(np.float32) * meta["terrain_size_y_m"] / 65535.
            np.testing.assert_allclose(decoded[::-1][::8, ::8], world, atol=meta["quantization_step_m"])

    def test_single_view_keeps_original_metres_and_omits_interview_disagreement(self):
        grid = np.arange(25, dtype=np.float32).reshape(5, 5)
        result, content = generate({"views": [view("N", "blue")]}, STATUS, lambda *_: grid)
        self.assertIsNone(result["spread_mean_m"])
        self.assertIsNone(result["disagreement"])
        with ZipFile(BytesIO(content)) as archive:
            self.assertNotIn("spread_m.npy", archive.namelist())
            np.testing.assert_array_equal(np.load(BytesIO(archive.read("height_m.npy"))), grid)

    def test_outlier_view_is_visible_in_spread_and_does_not_override_majority(self):
        frames = iter([np.full((5, 5), h) for h in (3., 5., 800.)])
        views = [view("N", c) for c in ("red", "blue", "purple")]
        result, content = generate({"views": views}, STATUS, lambda *_: next(frames))
        self.assertEqual(result["spread_p95_m"], 797.)
        with ZipFile(BytesIO(content)) as archive:
            np.testing.assert_array_equal(np.load(BytesIO(archive.read("height_m.npy"))), np.full((5, 5), 5))
            np.testing.assert_array_equal(np.load(BytesIO(archive.read("spread_m.npy"))), np.full((5, 5), 797))

    def test_bad_image_duplicate_or_request_never_runs_inference(self):
        valid = view("N", "red")
        cases = ([], {"views": []}, {"views": [valid, valid]}, {"views": [{**valid, "heading": "NW"}]},
                 {"views": [valid], "resolution": True}, {"views": [valid], "extent_m": float("nan")},
                 {"views": [valid] * 5}, {"views": [{**valid, "image": "data:image/png;base64,!aaa"}]})
        for request in cases:
            with self.subTest(request=str(request)[:60]), self.assertRaises(ValueError):
                generate(request, STATUS, lambda *_: self.fail("invalid request reached predictor"))
        with patch("heightmap_image.terrain_studio.MAX_PIXELS", 100), self.assertRaisesRegex(ValueError, "пикселей"):
            generate({"views": [valid]}, STATUS, lambda *_: self.fail("oversized image passed"))

    def test_relocated_stage09_pointer_uses_current_checkout(self):
        with TemporaryDirectory() as tmp:
            stage = Path(tmp) / "runs/island_generalization"
            request = {"data_spec": {"extent_m": 768.}}
            data_id, study_id = _digest(request["data_spec"])[:16], _digest(request)[:16]
            work = stage / "pilot" / data_id / study_id
            work.mkdir(parents=True)
            (stage / "latest.json").write_text(json.dumps({"protocol": "island_generalization_v1",
                "profile": "pilot", "data_id": data_id, "study_id": study_id}))
            (work / "study.json").write_text(json.dumps({"status": "training_complete", "study_id": study_id,
                "models": {"joint": {"checkpoint": "/old/machine/model.pt", "checkpoint_sha256": "d"*64}},
                "request": request}))
            checkpoint, digest, extent = stage09_checkpoint(tmp)
            self.assertEqual(checkpoint, work / "models/joint/checkpoints/last.pt")
            self.assertEqual((digest, extent), ("d"*64, 768.))

    def test_http_upload_download_errors_and_cache_eviction(self):
        grid = np.arange(25, dtype=np.float32).reshape(5, 5)
        with TemporaryDirectory() as tmp, StudioServer(0, tmp, STATUS, lambda *_: grid) as server:
            Path(tmp, "index.html").write_text("<title>Test</title>")
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                def fetch(method, url, body=None, headers=None):
                    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
                    try:
                        conn.request(method, url, body, headers=headers or {})
                        response = conn.getresponse()
                        return response.status, response.read()
                    finally:
                        conn.close()
                self.assertEqual(fetch("GET", "/")[0], 200)
                self.assertEqual(json.loads(fetch("GET", "/api/status")[1]), STATUS)
                body = json.dumps({"views": [view("N", "red")]})
                self.assertEqual(fetch("POST", "/api/predict", body)[0], 415)
                self.assertEqual(fetch("GET", "/api/status", headers={"Host": "example.com"})[0], 403)
                headers = {"Content-Type": "application/json"}
                self.assertEqual(fetch("POST", "/api/predict", '{"views":[]}', headers)[0], 400)
                code, response = fetch("POST", "/api/predict", body, headers)
                self.assertEqual(code, 200)
                url = json.loads(response)["download_url"]
                with ZipFile(BytesIO(fetch("GET", url)[1])) as z:
                    self.assertIn("heightmap.raw", z.namelist())
                for _ in range(4):
                    server.remember(b"later")
                self.assertEqual(fetch("GET", url)[0], 404)
            finally:
                server.shutdown()
                thread.join()
