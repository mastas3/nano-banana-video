"""Drift review: colour, palette, slow drift and technical flags on generated art."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drift_art as art  # noqa: E402  (also puts scripts/ on the path)
import nb3_drift as drift  # noqa: E402
import nb3_drift_video as video  # noqa: E402


class CelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.base = Path(temp.name)
        cls.path, cls.truth = art.cel_set(cls.base, seed=3)
        cls.report = drift.run(cls.path, cls.base / "out.json", cls.base / "sheet.png")

    def test_injected_faults_are_listed_with_reasons(self):
        result = art.score(self.report, self.truth)
        self.assertTrue(result["hue"] and result["scarf"] and result["drift"], result)
        self.assertLessEqual(result["false_shots"], 3)
        kind = {v: k for k, v in self.truth["faults"].items()}
        listed = {r["shot"]: " ".join(r["reasons"]) for r in self.report["ranked"]}
        self.assertIn("blue", listed[kind["hue"]])
        self.assertIn("red covers", listed[kind["scarf"]])

    def test_outputs(self):
        self.assertEqual(json.loads((self.base / "out.json").read_text()), self.report)
        with Image.open(self.base / "sheet.png") as sheet:
            self.assertGreater(sheet.width, 600)
        again = drift.run(self.path)
        self.assertEqual(again, self.report)

    def test_refuses_to_overwrite_an_input(self):
        for target in (self.path, self.base / "ref0.png", self.base / "cels" / "c00.png"):
            with self.assertRaisesRegex(ValueError, "would replace"):
                drift.run(self.path, target)
            other = target.with_name(target.name.upper())
            if other.exists():  # this disk ignores case
                with self.assertRaisesRegex(ValueError, "would replace"):
                    drift.run(self.path, other)
        with self.assertRaisesRegex(ValueError, "same file"):
            drift.run(self.path, self.base / "both.png", self.base / "BOTH.png")
        with self.assertRaisesRegex(ValueError, "folder of frames or cels"):
            drift.run(self.path, None, self.base / "cels" / "sheet.png")

    def test_unreadable_references_are_reported(self):
        rng = np.random.RandomState(4)
        noise = Image.fromarray(rng.randint(0, 255, (90, 90, 3)).astype(np.uint8))
        noise.save(self.base / "noise.png")
        Image.new("RGBA", (90, 90)).save(self.base / "blank.png")
        doc = json.loads(self.path.read_text())
        hero = doc["characters"][0]
        kept = hero["refs"]
        hero["refs"] = [*kept, "noise.png", "blank.png"]
        path = self.base / "some.json"
        path.write_text(json.dumps(doc))
        warned = " ".join(drift.run(path)["warnings"])
        self.assertIn("noise.png", warned)
        self.assertIn("blank.png", warned)
        self.assertNotIn(kept[0], warned)
        hero["refs"] = ["noise.png", "blank.png"]
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "mira.*noise.png.*blank.png"):
            drift.run(path)

    def test_supplied_embeddings_are_used(self):
        unit = np.eye(4)
        near = {"ref:mira": unit[:1] + 0.01 * unit[1:4], "mira:c00": unit[1:2]}
        np.savez(self.base / "embed.npz", **near)
        doc = json.loads(self.path.read_text())
        doc["embeddings"] = "embed.npz"
        path = self.base / "embedded.json"
        path.write_text(json.dumps(doc))
        first = drift.run(path)["ranked"]
        entry = next(r for r in first if r["shot"] == "c00.png")
        self.assertIn("embedding", entry["features"])

    def test_cusum_finds_a_small_steady_change(self):
        profile = drift.Review(self.path).profiles["mira"]
        centre, scale, labels, usable = profile.track_model()
        column = int(np.where(usable)[0][0])
        records = []
        for i in range(20):
            track = centre.copy()
            track[column] += (1.8 if i >= 10 else 0.0) * scale[column]
            records.append({"track": track})
        alarm = drift.cusum(profile, records)[0]
        self.assertEqual(alarm["from"], 10)
        self.assertIn(labels[column], alarm["features"][0])
        self.assertEqual(drift.cusum(profile, records[:10]), [])


class FilmTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)

    def small_film(self, backdrop, extra):
        """Three encoded shots of a plain stage; the third has a recoloured jacket."""
        rng = np.random.RandomState(5)
        frames = []
        for shot, hue in enumerate((0, 0, 60)):
            a, b = art.random_pose(rng), art.random_pose(rng)
            for f in range(12):
                canvas = Image.new("RGB", (art.W + 40, art.H), backdrop)
                cel = art.character(a + (b - a) * f / 30.0, hue=hue)
                canvas.paste(cel, (10 + f, 0), cel)
                frames.append(np.array(canvas))
        frames[7] = np.zeros_like(frames[7])
        frames[18] = np.full_like(frames[18], 255)
        film = self.base / "film.mp4"
        size = "%dx%d" % (art.W + 40, art.H)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size, "-r",
             "24", "-i", "pipe:0", "-pix_fmt", "yuv420p", "-crf", "12", str(film)],
            input=b"".join(f.tobytes() for f in frames), check=True)
        shots = [{"id": "s%d" % i, "start": 12 * i, "end": 12 * i + 12,
                  "characters": {"mira": dict(extra)}} for i in range(3)]
        doc = {"characters": [{"name": "mira", "refs": art.references(self.base, 5)}],
               "film": "film.mp4", "shots": shots}
        (self.base / "review.json").write_text(json.dumps(doc))
        return self.base / "review.json"

    def test_box_on_a_plain_background_from_an_encoded_film(self):
        path = self.small_film((150, 165, 140), {"box": [0, 0, art.W + 40, art.H]})
        report = drift.run(path, sheet=self.base / "sheet.png")
        kinds = {(r["kind"], r["frame"]) for r in report["ranked"]}
        self.assertIn(("black", 7), kinds)
        self.assertIn(("flash", 18), kinds)
        listed = {r["shot"] for r in report["ranked"] if r["kind"] == "character"}
        self.assertEqual(listed, {"s2"})
        self.assertEqual(report["frames"], 36)
        self.assertIn("background was guessed", report["warnings"][0])
        self.assertTrue((self.base / "sheet.png").is_file())

    def test_no_box_means_unchecked_not_passed(self):
        report = drift.run(self.small_film((150, 165, 140), {}))
        self.assertEqual(len(report["unchecked"]), 3)
        self.assertFalse([r for r in report["ranked"] if r["kind"] == "character"])

    def test_busy_background_is_not_guessed(self):
        rng = np.random.RandomState(1)
        noisy = rng.randint(0, 255, (60, 60, 3)).astype(np.uint8)
        self.assertIsNone(drift.features.estimate_mask(noisy))

    def test_frozen_run_and_bad_input(self):
        tech = video.Technical(cuts={0}, freeze=6)
        rng = np.random.RandomState(2)
        held = rng.randint(30, 200, (72, 96, 3)).astype(np.uint8)
        for i in range(20):
            tech.push(held if 5 <= i < 15 else np.roll(held, i, axis=1))
        self.assertEqual([(e["kind"], e["frame"], e["frames"]) for e in tech.finish()],
                         [("frozen", 5, 10)])
        path = self.base / "bad.json"
        path.write_text(json.dumps({"characters": [{"name": "a", "refs": ["missing.png"]}]}))
        with self.assertRaisesRegex(ValueError, "Missing reference of a"):
            drift.run(path)

    def test_frames_of_mixed_size_name_the_file(self):
        for i, size in enumerate([(64, 48), (64, 48), (32, 24)]):
            Image.new("RGB", size, (40 * i, 90, 90)).save(self.base / ("%06d.png" % i))
        with self.assertRaisesRegex(ValueError, "000002.png is 32x24.*64x48"):
            list(video.frames(self.base))


if __name__ == "__main__":
    unittest.main()
