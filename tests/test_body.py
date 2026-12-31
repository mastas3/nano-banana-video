"""Offline solver invariants and command integration tests."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from nb3_body import bake, controls, pose
from nb3_fabric import Fabric
from nb3_stage import render


class BodyTest(unittest.TestCase):
    def test_known_lengths_and_world_contacts(self):
        keys = [
            {
                "f": 0,
                "root": [0, 0.79, 0],
                "ankle_l": [0.3, 0.075, 0.1],
                "wrist_l": [0.39, 1.28, 0.2],
                "twist": -19,
            },
            {"f": 31, "root": [0.21, 0.63, 0.01], "twist": 20, "lean": 14},
            {"f": 46, "root": [0.11, 0.74, 0]},
        ]
        for frame in controls(keys, 47):
            v, _, misses = pose(frame)
            self.assertLess(max(misses.values()), 1e-10)
            np.testing.assert_allclose(v["ankle_l"], keys[0]["ankle_l"], atol=1e-10)
            np.testing.assert_allclose(v["wrist_l"], keys[0]["wrist_l"], atol=1e-10)
            for side in ("_l", "_r"):
                for a, b, length in [
                    ("shoulder", "elbow", 0.316),
                    ("elbow", "wrist", 0.281),
                    ("hip", "knee", 0.451),
                    ("knee", "ankle", 0.441),
                ]:
                    self.assertAlmostEqual(
                        np.linalg.norm(v[a + side] - v[b + side]), length
                    )

    def test_sweeping_blades_and_clearance(self):
        # Mirror a fencer in a floor plane view, then move each root so the
        # two authored blade markers agree. Check the contact after clearance.
        for angle in range(-110, 170, 9):
            hit = []
            for yaw in (0, 180):
                q = {
                    "root": [0, 0.52, 0],
                    "yaw": yaw,
                    "blade": angle,
                    "arm_l": [-87, -89, 0, 0],
                    "ankle_r": [-0.4 if yaw == 0 else 0.4, 0.073, 0],
                    "ankle_l": [0.38 if yaw == 0 else -0.38, 0.073, 0],
                    "foot_l": -43,
                }
                a = pose(q, floor=0.0)[0]
                m = (a["sword"] + a["wrist_l"]) * 0.5
                delta = np.array([-m[0], 0, -m[2]])
                for k in ("root", "ankle_r", "ankle_l"):
                    q[k] = q[k] + delta
                v = pose(q, floor=0.0)[0]
                self.assertGreaterEqual(min(x[1] for x in v.values()), -1e-10)
                for start, end, length in [
                    ("wrist_l", "sword", 1.055),
                    ("hip_r", "knee_r", 0.451),
                    ("knee_r", "ankle_r", 0.441),
                ]:
                    self.assertAlmostEqual(np.linalg.norm(v[start] - v[end]), length)
                hit.append(0.5 * (v["sword"] + v["wrist_l"]))
            np.testing.assert_allclose(*hit, atol=1e-10)

    def test_reject_bad_positions(self):
        with self.assertRaises(ValueError):
            pose({"ankle_l": [100, 0, 0]})
        self.assertGreater(
            pose({"ankle_l": [100, 0, 0]}, strict=False)[2]["ankle_l"], 90
        )
        for keys in [
            [{"f": 1}, {"f": 1}],
            [{"f": 0, "missing": 2}],
            [{"f": 0, "lean": float("nan")}],
            [{"f": 0, "root": [0, 1]}],
        ]:
            with self.assertRaises(ValueError):
                controls(keys, 3)

    def test_pinned_mesh_motion_and_repeatability(self):
        pieces = [
            {"type": "hair", "rows": 6},
            {"type": "cape", "cols": 4, "rows": 7},
            {"type": "scarf"},
        ]
        keys = [
            {"f": 0, "wind": [-15, 4, 0]},
            {"f": 14, "wind": [-15, 4, 0]},
            {"f": 15, "wind": [0, 0, 4]},
            {"f": 33, "wind": [0, 0, 4]},
        ]

        def run():
            return list(bake(controls(keys, 34), 60, pieces, preroll=4))

        a, b = run(), run()
        self.assertEqual(a[0][1][1].shape, (7, 4, 3))
        self.assertLess(max(qa["pin_error"] for _, _, qa in a), 1e-10)
        self.assertLess(max(qa["peak_strain"] for _, _, qa in a), 0.1)
        for i in range(len(pieces)):
            np.testing.assert_array_equal(a[-1][1][i], b[-1][1][i])
            self.assertGreater(np.linalg.norm(a[15][1][i][-1] - a[-1][1][i][-1]), 0.01)

    def test_floor_and_capsule(self):
        grid = np.array([[[0.0, 0.9, 0]], [[0, 0.45, 0]], [[0.0, 0.0, 0]]])
        f = Fabric([grid])
        f.advance(
            grid[0],
            0.01,
            acceleration=[0, 0, 0],
            ground=0.02,
            capsules=[([0, 0.45, 0], [0, 0.45, 0], 0.11)],
        )
        self.assertGreaterEqual(f.x[-1, 1], 0.02)
        self.assertGreaterEqual(np.linalg.norm(f.x[1] - grid[1, 0]), 0.109)
        with self.assertRaises(ValueError):
            Fabric([grid * 0])
        with self.assertRaises(ValueError):
            f.advance([[0, np.nan, 0]], 0.01)

    def test_command_with_plate_head_tracks_and_two_actors(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            Image.new("RGBA", (16, 16), "orange").save(p / "head.png")
            Image.new("RGB", (96, 54), "navy").save(p / "plate.png")
            plan = {
                "width": 192,
                "height": 108,
                "frames": 8,
                "plate": "plate.png",
                "actors": [
                    {
                        "id": "west",
                        "head": "head.png",
                        "pieces": [{"type": "skirt"}],
                        "keys": [{"f": 0, "root": [-1, 0.89, 0]}, {"f": 7, "lean": 25}],
                    },
                    {"id": "east", "keys": [{"f": 0, "yaw": 180, "root": [1, 0.9, 0]}]},
                ],
            }
            src = p / "body.json"
            src.write_text(json.dumps(plan))
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/nb3_video.py"),
                    "body",
                    str(src),
                    "-o",
                    str(p / "test.mp4"),
                    "--report",
                    str(p / "qa.json"),
                    "--tracks",
                    str(p / "t.npz"),
                ],
                check=True,
                capture_output=True,
            )
            self.assertEqual(json.loads((p / "qa.json").read_text())["frames"], 8)
            with np.load(p / "t.npz", allow_pickle=False) as data:
                self.assertEqual(data["west.piece_0"].shape, (8, 7, 4, 3))
                self.assertEqual(data["east.head"].shape, (8, 3))
            frames = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=nb_frames",
                    "-of",
                    "csv=p=0",
                    str(p / "test.mp4"),
                ]
            )
            self.assertEqual(int(frames), 8)
            with self.assertRaises(ValueError):
                render(src, p / "test.mp4", p / "head.png")
            plan["actors"][1]["keys"][0]["wrist_l"] = [88, 0, 0]
            src.write_text(json.dumps(plan))
            before = (p / "test.mp4").read_bytes()
            with self.assertRaises(ValueError):
                render(src, p / "test.mp4")
            self.assertEqual(before, (p / "test.mp4").read_bytes())
