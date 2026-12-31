"""Weight, automatic camera and film graph working together through the public commands."""

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import nb3_dynamics  # noqa: E402
import nb3_film  # noqa: E402
import nb3_moves  # noqa: E402
import nb3_poses  # noqa: E402
import nb3_stage as stage  # noqa: E402

CLI = [sys.executable, str(ROOT / "scripts" / "nb3_video.py")]


def hop(**more):
    """A swordsman who crouches, jumps with a raised blade and lands."""
    stand = {"ankle_l": [0.25, 0.075, 0.1], "ankle_r": [-0.25, 0.075, -0.1]}
    air = {"ankle_l": [0.45, 0.35, 0.1], "ankle_r": [0.0, 0.35, -0.1]}
    land = {"ankle_l": [0.65, 0.075, 0.1], "ankle_r": [0.15, 0.075, -0.1]}
    keys = [
        {"f": 0, "root": [0, 0.86, 0], "blade": 43, **stand},
        {"f": 16, "root": [0, 0.7, 0], "blade": 60, **stand},
        {"f": 32, "root": [0.2, 1.15, 0], "blade": 90, "arm_l": [70, 80, 0, 0], **air},
        {"f": 48, "root": [0.4, 0.72, 0], "blade": 20, **land},
        {"f": 71, "root": [0.4, 0.86, 0], "blade": 30, **land},
    ]
    scarf = {"type": "scarf", "rows": 5, "cols": 2, "length": 0.6}
    actor = {"id": "hero", "sword": True, "keys": keys, "pieces": [scarf]}
    return {"width": 320, "height": 180, "fps": 60, "frames": 72, "actors": [actor], **more}


def pixels(movie, first=0, count=None):
    cut = f"select='between(n,{first},{first + (count or 10**6) - 1})'"
    data = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(movie), "-vf", cut, "-fps_mode", "passthrough",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    return hashlib.sha256(data).hexdigest(), len(data) // (320 * 180 * 3)


def difference(a, b, frame):
    """Mean difference per channel of one frame of two movies."""
    out = [subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(m), "-vf", f"select='eq(n,{frame})'",
                           "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                          check=True, capture_output=True).stdout for m in (a, b)]
    return np.abs(np.subtract(*(np.frombuffer(o, np.uint8).astype(int) for o in out))).mean()


class Studio(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def save(self, name, doc):
        (self.dir / name).write_text(json.dumps(doc))
        return self.dir / name

    def test_body_command_applies_weight_and_camera(self):
        doc = hop(camera="auto")
        doc["actors"][0]["dynamics"] = {}
        plan = self.save("hop.json", doc)
        subprocess.run([*CLI, "body", str(plan), "-o", str(self.dir / "a.mp4"), "--report", str(self.dir / "r.json"),
                        "--tracks", str(self.dir / "t.npz")], check=True, capture_output=True)
        report = json.loads((self.dir / "r.json").read_text())
        self.assertTrue(report["actors"]["hero"]["dynamics"]["flights"])
        self.assertEqual(report["camera"]["violations"], 0)
        with np.load(self.dir / "t.npz") as tracks:
            shot = stage.scene(doc, self.dir)
            named = {k: tracks[k] for k in tracks.files if k != "fps"}
        stage.aim(doc, shot, named)
        for name, path in named.items():
            for t in range(72):
                xy = stage.project(path[t].reshape(-1, 3), shot.lens.origin[t], shot.lens.ppm[t], shot.yaw)
                self.assertTrue(((xy > 0) & (xy < [320, 180])).all(), f"{name} leaves the picture on frame {t}")

    def test_plans_without_the_new_fields_are_drawn_as_before(self):
        doc = hop()
        shot = stage.scene(doc, self.dir)
        self.assertIsNone(shot.lens)
        notes = {}
        frames = next(iter(stage.perform(doc, notes)))
        self.assertEqual(notes, {})
        self.assertEqual(stage.picture(shot, frames).tobytes(), stage.picture(shot, frames, 5).tobytes())

    def test_plate_stays_locked_to_the_figure(self):
        # A mark painted on the plate where the fixed view puts the world point (0.5, 1).
        doc = hop(plate="plate.png", pixels_per_metre=40,
                  camera={"pins": [{"f": 0, "half_height": 1.7}, {"f": 71, "half_height": 2.1}]})
        plate = Image.new("RGB", (1280, 720), "#203040")
        x, y = stage.scene(hop(pixels_per_metre=40), self.dir).view(np.array([0.5, 1.0, 0.0])) * 4
        ImageDraw.Draw(plate).ellipse([x - 12, y - 12, x + 12, y + 12], fill="#ff0000")
        plate.save(self.dir / "plate.png")
        shot, whole = stage.scene(doc, self.dir), {}
        for frames in stage.perform(doc):
            stage.log_frame(whole, "hero", *frames[0][:2])
        stage.aim(doc, shot, {k: np.array(v) for k, v in whole.items()})
        shot.cast = []
        self.assertGreater(np.ptp(shot.lens.origin, axis=0).max(), 1)
        for t in (0, 32, 71):
            red = np.asarray(stage.picture(shot, [], t)).astype(int)
            rows, cols = np.nonzero(red[..., 0] - red[..., 1] > 120)
            want = stage.project(np.array([0.5, 1.0, 0.0]), shot.lens.origin[t], shot.lens.ppm[t], shot.yaw)
            np.testing.assert_allclose([cols.mean() + 0.5, rows.mean() + 0.5], want, atol=0.6)

    def film(self, cut=40, **camera):
        doc = hop()
        doc["actors"][0]["dynamics"] = {}
        self.save("hop.json", doc)
        shots = [{"id": "wide", "kind": "body", "plan": "hop.json", "start": 0, "set": {"camera": "auto"}},
                 {"id": "near", "take": "wide", "start": cut, "set": {"camera": {"stillness": 1, **camera}}}]
        return self.save("film.json", {"width": 320, "height": 180, "fps": 60, "frames": 72, "shots": shots})

    def test_film_reuses_the_movement_and_solves_each_shot_alone(self):
        out = self.dir / "film.mp4"
        first = nb3_film.render(self.film(), out, workers=2)
        self.assertEqual((first["simulated"], first["reused"]), (1, 0))
        picture, count = pixels(out)
        self.assertEqual(count, 72)
        # Another camera draws one shot again and simulates nothing.
        second = nb3_film.render(self.film(margin=0.15), out, workers=2)
        self.assertEqual(second["simulated"], 0)
        self.assertGreater(second["reused"], 0)
        self.assertNotEqual(pixels(out)[0], picture)
        # Going back is free, and another cut changes the framing on both sides of it.
        self.assertEqual(nb3_film.render(self.film(), out, workers=1)["drawn"], 0)
        moved = nb3_film.render(self.film(cut=44), out, workers=2)
        self.assertEqual((moved["simulated"], moved["reused"]), (0, 0))
        fresh = self.dir / "fresh.mp4"
        nb3_film.render(self.dir / "film.json", fresh, workers=1, cache=self.dir / "other")
        self.assertEqual(pixels(out), pixels(fresh))

    def drawn_hop(self):
        """The hop with a pose sheet whose drawings are the keyed reference renders."""
        doc = hop()
        plan = self.save("hop.json", doc)
        subprocess.run([*CLI, "poses", str(plan), "-o", str(self.dir / "sheet"), "--count", "3"],
                       check=True, capture_output=True)
        sheet = json.loads((self.dir / "sheet" / "poses.json").read_text())
        for item in sheet["drawings"]:
            art = np.asarray(Image.open(self.dir / "sheet" / item["reference"]).convert("RGB")).astype(int)
            alpha = np.abs(art - art[0, 0]).max(-1) > 60
            file = self.dir / "sheet" / item["drawing"]
            file.parent.mkdir(exist_ok=True)
            Image.fromarray(np.dstack([art, alpha * 255]).astype(np.uint8), "RGBA").save(file)
        doc["actors"][0]["drawings"] = "sheet/poses.json"
        self.save("hop.json", doc)
        return doc, self.dir / "sheet" / sheet["drawings"][0]["drawing"]

    def test_drawings_perform_the_scene_with_cloth_sword_and_camera(self):
        doc, _ = self.drawn_hop()
        doc["camera"] = {"pins": [{"f": 0, "half_height": 1.6}, {"f": 71, "half_height": 1.9}]}
        plan = self.save("hop.json", doc)
        subprocess.run([*CLI, "body", str(plan), "-o", str(self.dir / "a.mp4"), "--report", str(self.dir / "r.json")],
                       check=True, capture_output=True)
        note = json.loads((self.dir / "r.json").read_text())["actors"]["hero"]["drawings"]
        self.assertEqual(note["frames"], 72)
        self.assertLess(note["worst_joint_miss_px"], 1)
        # The drawn figure covers what the mannequin covers, at the same place and size.
        shot, plain, whole = stage.scene(doc, self.dir), hop(camera=doc["camera"]), {}
        frames = [f for f in stage.perform(doc)]
        for f in frames:
            stage.log_frame(whole, "hero", *f[0][:2])
        whole = {k: np.array(v) for k, v in whole.items()}
        other = stage.scene(plain, self.dir)
        for s, d in ((shot, doc), (other, plain)):
            stage.aim(d, s, whole)
        for t in (0, 30, 71):
            a, b = (np.asarray(stage.picture(s, frames[t], t)).astype(int) for s in (shot, other))
            empty = np.asarray(Image.new("RGB", (320, 180), "#142033")).astype(int)
            a, b = (np.abs(v - empty).max(-1) > 40 for v in (a, b))
            self.assertGreater((a & b).sum() / (a | b).sum(), 0.8, f"frame {t}")

    def test_film_redraws_when_one_drawing_changes(self):
        _, art = self.drawn_hop()
        film = self.save("film.json", {"width": 320, "height": 180, "fps": 60, "frames": 72,
                                       "shots": [{"id": "hop", "kind": "body", "plan": "hop.json", "start": 0}]})
        out = self.dir / "film.mp4"
        first = nb3_film.render(film, out, workers=2)
        self.assertEqual(nb3_film.render(film, out, workers=2)["drawn"], 0)
        Image.open(art).transpose(Image.Transpose.ROTATE_180).save(art)
        again = nb3_film.render(film, out, workers=2)
        self.assertEqual((again["simulated"], again["drawn"]), (0, first["parts"]))
        art.unlink()
        with self.assertRaisesRegex(ValueError, "missing drawing"):
            nb3_film.render(film, out)

    def test_film_asks_for_drawings_and_refuses_broken_ones(self):
        _, art = self.drawn_hop()
        shots = [{"id": "side", "kind": "body", "plan": "hop.json", "start": 0},
                 {"id": "front", "take": "side", "start": 20, "set": {"camera_yaw": 100}}]
        film = self.save("film.json", {"width": 320, "height": 180, "fps": 60, "frames": 72, "shots": shots})
        for _ in range(2):  # The second time every part comes from the cache.
            told = []
            nb3_film.render(film, workers=2, say=told.append)
            told = [t for t in told if "another drawing" in t]
            self.assertTrue(told and all(t.startswith("front: hero needs another drawing on plan frames ") for t in told))
            spans = [tuple(map(int, s.split("-"))) for s in told[0].split("frames ")[1].split(" (")[0].split(", ") if s != "..."]
            self.assertTrue(all(20 <= a <= b <= 71 for a, b in spans), spans)
        Image.open(art).convert("RGB").save(art)
        done = []
        with self.assertRaisesRegex(ValueError, art.name):
            nb3_film.render(film, workers=2, say=done.append)
        self.assertEqual(done, [])

    def test_poses_are_chosen_from_the_corrected_motion(self):
        doc = hop()
        doc["actors"][0]["dynamics"] = {}
        fixed = nb3_dynamics.correct_plan(doc)[0]
        (_, a), (_, b), (_, c) = (nb3_poses.performance(d) for d in (doc, fixed, hop()))
        np.testing.assert_allclose(a["pelvis"], b["pelvis"], atol=1e-3)
        self.assertGreater(np.abs(a["pelvis"] - c["pelvis"]).max(), 0.01)

    def test_mistakes_are_one_readable_line(self):
        doc = hop(camera="auto")
        doc["actors"][0]["dynamics"] = {"contacts": [{"foot": "x", "from": 0, "to": 9}]}
        plan = self.save("bad.json", doc)
        done = subprocess.run([*CLI, "dynamics", str(plan)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 1)
        self.assertNotIn("Traceback", done.stderr)
        self.assertRegex(done.stderr.lower(), "^dynamics.*contact foot must be l or r")
        with self.assertRaisesRegex(ValueError, "camera must be"):
            stage.scene(hop(camera=3), self.dir)
        with self.assertRaisesRegex(ValueError, "hero: "):
            stage.perform(copy.deepcopy(doc))

    def test_every_studio_command_is_listed(self):
        text = subprocess.run([*CLI, "--help"], capture_output=True, text=True, check=True).stdout
        for name in ("moves", "timeline", "film", "dynamics", "camera", "poses", "drawn", "drift", "body", "cinema"):
            self.assertIn(name, text)

    def test_a_fight_written_as_moves_becomes_a_film(self):
        red = {"id": "red", "sword": True, "moves": ["guard", "slash", "guard"]}
        blue = {"id": "blue", "sword": True, "moves": ["guard", "parry", "guard"],
                "pieces": [{"type": "scarf", "rows": 5, "cols": 2, "length": 0.6}]}
        plan = self.save("fight.json", {"width": 320, "height": 180, "fps": 30, "actors": [red, blue],
                                        "meet": [{"a": "red.slash.hit", "b": "blue.parry.hit"}]})
        out, note = self.dir / "body.json", self.dir / "note.json"
        subprocess.run([*CLI, "moves", "expand", str(plan), "-o", str(out), "--report", str(note)],
                       check=True, capture_output=True)
        frames = json.loads(out.read_text())["frames"]
        hit = json.loads(note.read_text())["meetings"]["contacts"][0]
        self.assertLess(hit["miss_m"], 0.02)
        shots = [{"id": "wide", "kind": "body", "plan": "body.json", "start": 0, "set": {"camera": "auto"}},
                 {"id": "hit", "take": "wide", "start": hit["frame"] - 5, "set": {"camera": {"stillness": 1}}}]
        film = self.save("film.json", {"width": 320, "height": 180, "fps": 30, "frames": frames, "shots": shots})
        made = nb3_film.render(film, self.dir / "fight.mp4", workers=2)
        self.assertEqual(made["simulated"], 1)
        self.assertEqual(pixels(self.dir / "fight.mp4")[1], frames)

    def test_blows_follow_the_cues_or_the_film_says_so(self):
        def cues(seconds):
            self.save("cues.json", {"cues": [{"id": "bell", "seconds": seconds}, {"id": "clash", "seconds": 1.5}],
                                    "rules": [{"from": "bell.end", "to": "clash.start", "min": 1.6, "max": 1.6}]})

        cues(0.4)
        shots = [{"id": "wide", "kind": "body", "plan": "body.json", "start": 0},
                 {"id": "close", "take": "wide", "start": "clash.start-6", "set": {"camera_yaw": -30}}]
        film = self.save("film.json", {"width": 320, "height": 180, "fps": 30, "timeline": "cues.json", "shots": shots})
        fight = {"width": 320, "height": 180, "fps": 30, "timeline": "film.json", "frames": "@film.end",
                 "actors": [{"id": "red", "sword": True, "moves": ["guard", "slash", "guard"]},
                            {"id": "blue", "sword": True, "moves": ["guard", "parry", "guard"]}],
                 "meet": [{"a": "red.slash.hit", "b": "blue.parry.hit", "at": "@clash.start"}]}
        plan, report = nb3_moves.expand(fight, self.dir)
        self.save("body.json", plan)
        self.assertEqual(report["meetings"]["contacts"][0]["frame"], 60)
        self.assertEqual(plan["cues"], {"@clash.start": 60})
        self.assertEqual(nb3_film.render(film, workers=2)["frames"], 105)
        cues(0.7)
        with self.assertRaisesRegex(ValueError, "@clash.start on frame 60, which is now frame 69.*moves expand"):
            nb3_film.render(film, workers=2)
        self.save("body.json", nb3_moves.expand(fight, self.dir)[0])
        self.assertEqual(nb3_film.render(film, workers=2)["frames"], 114)
        del fight["timeline"]
        with self.assertRaisesRegex(ValueError, 'frames: .*"timeline"'):
            nb3_moves.expand(fight, self.dir)

    def test_framing_by_hand_needs_the_automatic_camera_off(self):
        def film(**fields):
            self.save("hop.json", hop(camera="auto"))
            shots = [{"id": "wide", "kind": "body", "plan": "hop.json", "start": 0},
                     {"id": "near", "take": "wide", "start": 40, "set": fields}]
            return self.save("film.json", {"width": 320, "height": 180, "fps": 60, "frames": 72, "shots": shots})

        close = {"origin": [100, 300], "pixels_per_metre": 160}
        with self.assertRaisesRegex(ValueError, '"near".*origin.*"camera": null'):
            nb3_film.render(film(**close), workers=1)
        nb3_film.render(film(**close, camera=None), self.dir / "film.mp4", workers=1)
        by_hand = hop(**close)
        subprocess.run([*CLI, "body", str(self.save("hand.json", by_hand)), "-o", str(self.dir / "hand.mp4")],
                       check=True, capture_output=True)
        self.assertLess(difference(self.dir / "film.mp4", self.dir / "hand.mp4", 50), 1.5)
        with self.assertRaisesRegex(ValueError, "camera_yaaw.*camera_yaw"):
            nb3_film.render(film(camera_yaaw=-40), workers=1)

    def test_moves_that_were_not_expanded_are_explained(self):
        plan = self.save("fight.json", {"width": 320, "height": 180, "fps": 60, "frames": 72,
                                        "actors": [{"id": "red", "moves": ["guard"]}]})
        done = subprocess.run([*CLI, "body", str(plan), "-o", str(self.dir / "a.mp4")], capture_output=True, text=True)
        self.assertEqual(done.returncode, 1)
        self.assertNotIn("Traceback", done.stderr)
        self.assertRegex(done.stderr, "^body: red .*moves expand")
        shots = [{"id": "wide", "kind": "body", "plan": "fight.json", "start": 0}]
        film = self.save("film.json", {"width": 320, "height": 180, "fps": 60, "frames": 72, "shots": shots})
        with self.assertRaisesRegex(ValueError, '"wide": red .*moves expand'):
            nb3_film.status(nb3_film.read_film(film), nb3_film.Cache(self.dir / "c"))


if __name__ == "__main__":
    unittest.main()
