"""Motion, continuity, local clip import and optional spatial mix regression tests."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import nb3_motion as motion


class MotionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.path = self.base / "plan.json"
        self.out = self.base / "render.mp4"
        for name in ("red", "blue"):
            Image.new("RGBA", (14, 14), name).save(self.base / (name + ".png"))
        self.plan = {
            "width": 64,
            "height": 48,
            "fps": 12,
            "sections": [{"name": "reach", "frames": 8}, {"name": "drop", "frames": 8}],
            "layers": [
                {
                    "id": "joint",
                    "keys": [{"f": 0, "x": 10}, {"f": "drop", "x": 32}, {"f": 16, "x": 54}],
                },
                {
                    "id": "hand",
                    "parent": "joint",
                    "poses": ["red.png", "blue.png"],
                    "keys": [{"f": "drop", "pose": 1}],
                },
            ],
        }
        self.save()

    def save(self):
        self.path.write_text(json.dumps(self.plan))

    def call(self, mode, *args):
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "nb3_video.py"),
                mode,
                str(self.path),
                "-o",
                str(self.out),
                *map(str, args),
            ],
            check=False,
            capture_output=True,
            text=True,
        )

    def test_registration_under_parent_with_trim(self):
        joint, actor = self.plan["layers"]
        joint["keys"] = [{"f": 0, "x": 22, "angle": 90, "scale": 2}]
        actor.update({"in": 2, "out": 15, "register": {"marks": [[3, 6], [9, 7]]}})
        self.save()
        *_, tracks, _ = motion.load_plan(self.path, "continuous")
        def sample(t):
            parents = {}
            motion.world(tracks[0], t, parents)
            return motion.world(tracks[1], t, parents)
        self.assertEqual(sample(1)[2], 0)
        self.assertEqual(sample(2)[0], 22 + 24j)
        pos, basis, alpha, i = sample(7)
        self.assertGreater(pos.imag, 24)
        self.assertLess(pos.real, 22)
        self.assertEqual((alpha, i), (1., 0))
        self.assertEqual(sample(8), (22 + 24j, basis, 1., 1))
        self.assertEqual(sample(15)[2], 0)
        r = self.call("continuous")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_reject_invalid_registration(self):
        actor = self.plan["layers"][1]
        for reg in ({"marks": [[5, 6]]}, {"marks": [[1, 2], [15, 8]]},
                    {"marks": [[5, 6], [3, 5]], "window": 0}, {"wrong": True}):
            actor["register"] = reg
            self.save()
            with self.assertRaises(ValueError):
                motion.load_plan(self.path, "continuous")

    def test_seam_moves_and_parent_chain(self):
        *_, tracks, boundaries = motion.load_plan(self.path, "continuous")
        self.assertEqual(boundaries["drop"], 8)
        x = tracks[0]["curves"][0]
        self.assertAlmostEqual(x(9) - x(8), x(8) - x(7))
        self.assertGreater(x(9) - x(8), 0)
        state = {}
        motion.world(tracks[0], 8, state)
        p, _, _, idx = motion.world(tracks[1], 8, state)
        self.assertEqual((p, idx), (32 + 24j, 1))

    def test_continuous_and_hybrid_pixel_playback(self):
        qa = self.base / "review.json"
        r = self.call("continuous", "--report", qa)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(qa.read_text())["frames"], 16)
        self.out.rename(self.base / "clip.mp4")
        self.plan["layers"] = [{"id": "plate", "video": "clip.mp4"}]
        self.save()
        self.assertNotEqual(self.call("continuous").returncode, 0)
        r = self.call("hybrid")
        self.assertEqual(r.returncode, 0, r.stderr)
        frames = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(self.out),
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "-",
            ]
        )
        self.assertEqual(len(frames), 16 * 64 * 48 * 3)
        for t, x, ch in ((0, 10, 0), (8, 32, 2), (15, 54, 2)):
            self.assertGreater(frames[((t * 48 + 24) * 64 + x) * 3 + ch], 175)
        original = self.out.read_bytes()
        self.plan["layers"][0]["trim"] = 8
        self.save()
        self.assertNotEqual(self.call("hybrid").returncode, 0)
        self.assertEqual(original, self.out.read_bytes())

    def test_nested_rotation_and_hold(self):
        self.plan["layers"][0]["keys"] = [{"f": 0, "x": 20, "y": 20, "angle": 90, "scale": 2}]
        self.plan["layers"][1]["keys"] = [{"f": 0, "x": 5}]
        self.plan["layers"][1]["cycle"] = 2
        self.save()
        *_, layers, _ = motion.load_plan(self.path, "motion")
        state = {}
        motion.world(layers[0], 2, state)
        pt, _, _, pose = motion.world(layers[1], 2, state)
        self.assertAlmostEqual(abs(pt - (20 + 30j)), 0)
        self.assertEqual(pose, 1)

    def test_ik_contact_clamping_and_attachments(self):
        for bend in (-1, 1):
            origin, basis = 9 + 7j, 2j
            for dist, reach in ((0, 1), (0.5, 1), (4, 4), (9, 5)):
                arm, elbow, forearm, tip = motion.solve_reach(
                    origin, basis, origin + basis * dist, [3, 2], bend
                )
                self.assertAlmostEqual(abs(arm), 2)
                self.assertAlmostEqual(abs(forearm), 2)
                self.assertAlmostEqual(abs(elbow - origin), 6)
                self.assertAlmostEqual(abs(tip - elbow), 4)
                self.assertAlmostEqual(abs(tip - origin - basis * reach), 0)
                if dist == 4:
                    self.assertGreater(((elbow - origin) / basis).imag * bend, 0)
        self.plan["layers"] = [
            {"id": "goal", "keys": [{"f": 0, "x": 32, "y": 20}, {"f": 15, "x": 56}]},
            {
                "id": "arm",
                "ik": {"target": "goal", "lengths": [9, 9]},
                "keys": [{"f": 0, "x": 32, "y": 20}],
            },
            {"id": "palm", "parent": "arm.tip", "image": "blue.png"},
        ]
        self.save()
        *_, layers, _ = motion.load_plan(self.path, "motion")
        state = {}
        for layer in layers:
            motion.world(layer, 0, state)
        self.assertAlmostEqual(abs(state["palm"][0] - (32 + 20j)), 0)
        qa = motion.render(self.path, "motion", self.out)
        self.assertGreater(qa["unreachable"]["arm"], 0)
        self.plan["layers"][1]["ik"]["target"] = "palm"
        self.save()
        self.assertRaises(ValueError, motion.load_plan, self.path, "motion")

    def test_bad_inputs_and_source_preservation(self):
        self.assertRaises(ValueError, motion.render, self.path, "motion", self.base / "red.png")
        for key, value in [
            ("parent", "hand"),
            ("poses", []),
            ("keys", [{"f": 3, "pose": 9}]),
            ("keys", [{"f": 3}, {"f": 3}]),
            ("out", 20),
        ]:
            prior = self.plan["layers"][1].copy()
            self.plan["layers"][1][key] = value
            self.save()
            with self.assertRaises(ValueError):
                motion.load_plan(self.path, "motion")
            self.plan["layers"][1] = prior

    def test_audio_and_frame_count(self):
        import wave

        wav = self.base / "guide.wav"
        with wave.open(str(wav), "wb") as stream:
            stream.setparams((1, 2, 48000, 0, "NONE", ""))
            stream.writeframes(bytes(9600))
        r = self.call("motion", "--audio", wav)
        self.assertEqual(r.returncode, 0, r.stderr)
        meta = json.loads(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(self.out)]
            )
        )
        self.assertEqual(meta["streams"][0]["nb_frames"], "16")
        self.assertAlmostEqual(float(meta["streams"][1]["duration"]), 16 / 12, places=2)


class SpatialTest(unittest.TestCase):
    def test_ear_mirroring_and_travel_time(self):
        import io
        import zipfile

        try:
            import numpy as np
            from nb3_spatial import Ears, mix, moving
            from scipy.io import wavfile
        except ImportError:
            self.skipTest("Optional scipy unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with zipfile.ZipFile(p / "ears.zip", "w") as z:
                for az in (0, 90, 180):
                    data = np.zeros((12, 2), dtype=np.float32)
                    data[0] = [0.1 if az == 90 else 0.9, 0.9]
                    f = io.BytesIO()
                    wavfile.write(f, 48000, data)
                    z.writestr(f"elev0/H0e{az:03d}a.wav", f.getvalue())
            ears = Ears(p / "ears.zip")
            x = np.zeros(2000)
            x[10] = 1
            y = moving(x, [[0, 1, 0, 0]], ears)
            self.assertAlmostEqual(int(np.argmax(y[:, 1])), 150, delta=1)
            self.assertGreater(y[:, 1].max(), y[:, 0].max() * 5)
            np.testing.assert_allclose(y[:, ::-1], moving(x, [[0, -1, 0, 0]], ears), atol=1e-7)
            with self.assertRaises(ValueError):
                moving(x, [[0, 0, 0, 0]], ears)
            wavfile.write(p / "pulse.wav", 48000, x)
            (p / "scene.json").write_text(
                json.dumps(
                    {
                        "seconds": 0.1,
                        "sources": [
                            {"file": "pulse.wav", "path": [[0, -1, 0, 0], [0.04, 1, 1, 0]], "db": 6}
                        ],
                    }
                )
            )
            mix(p / "scene.json", p / "ears.zip", p / "out.wav")
            r, stereo = wavfile.read(p / "out.wav")
            self.assertEqual((r, *stereo.shape), (48000, 4800, 2))
            self.assertLessEqual(np.max(np.abs(stereo)), 0.861)
