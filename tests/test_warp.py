"""Cutting, bending and painting a drawing. Generates its own art, no network."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "examples"))
from drawings import artist, draw_sheet
from nb3_body import controls, pose
from nb3_cutout import premultiply, resize, segment, split, straight, widest
from nb3_drawn import adjust, load_drawings, overlay, paint_actor, render, summary
from nb3_poses import write_sheet
from nb3_skeleton import JOINTS, depths, paint_order
from nb3_stage import project
from nb3_warp import Puppet

PPM, YAW, SIZE, ORIGIN = 150, 12, (260, 300), np.array([110.0, 285.0])
STANCE = {
    "root": [0, 0.85, 0], "arm_l": [-70, -35, 0, 0], "arm_r": [-120, -100, 0, 0],
    "leg_l": [-70, -100, 0, 0], "leg_r": [-105, -115, 0, 0],
}  # fmt: skip


def view(p):
    return project(p, ORIGIN, PPM, YAW)


def marks(joints):
    return {n: view(joints[n]) for n in JOINTS}


def drawing(q):
    joints = pose({**STANCE, **q})[0]
    return joints, artist(joints, ORIGIN, PPM, YAW, SIZE)


def spread_out(patch, corner):
    """A warp result on the full canvas."""
    out = np.zeros((SIZE[1], SIZE[0], 4), np.float32)
    h, w = patch.shape[:2]
    x, y = corner
    x0, y0, x1, y1 = max(0, x), max(0, y), min(SIZE[0], x + w), min(SIZE[1], y + h)
    out[y0:y1, x0:x1] = patch[y0 - y : y1 - y, x0 - x : x1 - x]
    return out


def overlap(a, b):
    a, b = a[..., 3] > 128, b[..., 3] > 128
    return (a & b).sum() / (a | b).sum()


class Warp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.joints, cls.image = drawing({})
        cls.z = depths(cls.joints, YAW)
        cls.marks = marks(cls.joints)
        cls.puppet = Puppet(cls.image, cls.marks, PPM, cls.z)

    def test_unmoved_target_returns_the_drawing(self):
        patch, corner, report = self.puppet.warp(self.marks)
        self.assertEqual(corner, (0, 0))
        np.testing.assert_array_equal(np.asarray(straight(patch)), np.asarray(self.image))
        self.assertEqual((report["fold"], report["miss_px"]), (0, 0))
        # And there is no jump when it starts to move.
        near = {n: p + 1e-4 for n, p in self.marks.items()}
        patch, corner, _ = self.puppet.warp(near)
        self.assertLess(abs(spread_out(patch, corner) - premultiply(self.image)).max(), 2.0)

    def test_joints_meet_targets_and_beat_a_hold(self):
        for change in (
            {"arm_l": [-30, 20, 0, 0]},
            {"leg_l": [-50, -90, 0, 0], "leg_r": [-120, -140, 0, 0], "lean": 20},
            {"root": [0.2, 0.8, 0], "arm_l": [-110, -80, 0, 0], "nod": 20},
        ):
            joints, true = drawing(change)
            true = premultiply(true)
            patch, corner, report = self.puppet.warp(marks(joints), paint_order(depths(joints, YAW)))
            self.assertLess(report["miss_px"], 0.5)
            self.assertLess(report["fold"], 0.02)
            self.assertGreater(overlap(spread_out(patch, corner), true), 0.90)
            slide = np.rint(view(joints["pelvis"]) - self.marks["pelvis"]).astype(int)
            held = np.roll(premultiply(self.image), slide[::-1], (0, 1))
            self.assertGreater(overlap(spread_out(patch, corner), true), overlap(held, true) + 0.1)

    def test_arm_over_the_torso_is_not_glued_to_it(self):
        joints, image = drawing({"arm_l": [-85, -80, 0, 0]})
        puppet = Puppet(image, marks(joints), PPM, depths(joints, YAW))
        away = pose({**STANCE, "arm_l": [-10, 20, 0, 0]})[0]
        now, _ = puppet.pose(marks(away))
        tris = puppet.parts["torso"][3]
        self.assertLess(abs(now[tris] - puppet.rest[tris]).max(), 1.5)
        # The torso has been filled in where the arm used to be.
        patch, corner, _ = puppet.warp(marks(away), paint_order(depths(away, YAW)))
        x, y = np.rint((view(joints["pelvis"]) * 0.45 + view(joints["chest"]) * 0.55)).astype(int)
        self.assertGreater(spread_out(patch, corner)[y, x, 3], 250)

    def test_twisting_shoulders_do_not_tear_the_torso(self):
        # Side on, both shoulders are drawn on the spine. The twist then pulls them apart.
        joints, image = drawing({"twist": -YAW})
        puppet = Puppet(image, marks(joints), PPM, depths(joints, YAW))
        room = abs(marks(joints)["shoulder_l"][0] - marks(joints)["shoulder_r"][0]) / PPM
        self.assertLess(room, 0.01)
        aim = marks(pose({**STANCE, "twist": 20})[0])
        _, _, report = puppet.warp(aim)
        self.assertEqual(report["fold"], 0)
        self.assertLess(report["stretch"], 1.4)
        _, miss = puppet.pose(aim)
        self.assertLess(max(miss.values()), 0.5)

    def test_rotation_and_zoom_keep_the_shape(self):
        a = np.exp(1j * np.radians(50))
        middle = complex(*self.marks["pelvis"])

        def turned(p):
            z = (complex(*p) - middle) * a * 1.3 + 150 + 150j
            return z.real, z.imag

        aim = {n: turned(p) for n, p in self.marks.items()}
        patch, _, report = self.puppet.warp(aim, zoom=1.3)
        self.assertLess(report["miss_px"], 0.05)
        self.assertAlmostEqual(report["stretch"], 1.3, places=2)
        self.assertAlmostEqual(report["squeeze"], 1.3, places=2)
        ink = premultiply(self.image)[..., 3].sum()
        self.assertAlmostEqual(patch[..., 3].sum() / ink / 1.69, 1, places=2)

    def test_limb_drawn_end_on_stays_a_stub_and_says_so(self):
        joints, image = drawing({"arm_l": [-20, 0, -85, -85]})
        puppet = Puppet(image, marks(joints), PPM, depths(joints, YAW))
        out = pose({**STANCE, "arm_l": [-20, 0, 0, 0]})[0]
        _, _, report = puppet.warp(marks(out), paint_order(depths(out, YAW)))
        self.assertIn("wrist_l", report["short"])
        self.assertLess(report["stretch"], 2.0)

    def test_hidden_arm_can_come_from_another_drawing(self):
        joints, image = drawing({"arm_r": [-90, -90, 0, 0]})
        puppet = Puppet(image, marks(joints), PPM, depths(joints, YAW))
        self.assertLess(puppet.seen["forearm_r"], 0.4)
        joints, image = drawing({"arm_r": [-20, 0, 0, 0]})
        lender = Puppet(image, marks(joints), PPM, depths(joints, YAW))
        goal, true = drawing({"arm_r": [-40, -10, 0, 0]})
        order = paint_order(depths(goal, YAW))
        alone = spread_out(*puppet.warp(marks(goal), order)[:2])
        helped = spread_out(*puppet.warp(marks(goal), order, lenders={"arm_r": lender})[:2])
        true = premultiply(true)
        self.assertGreater(overlap(helped, true), overlap(alone, true) + 0.02)

    def test_bad_input_names_the_problem(self):
        fewer = {n: p for n, p in self.marks.items() if n != "elbow_l"}
        for words, args in (
            ("elbow_l", (self.image, fewer, PPM, self.z)),
            ("toe_r", (self.image, {**self.marks, "toe_r": [np.nan, 1]}, PPM, self.z)),
            ("scale", (self.image, self.marks, 0, self.z)),
            ("depth", (self.image, self.marks, PPM)),
            ("empty", (Image.new("RGBA", SIZE), self.marks, PPM, self.z)),
        ):
            with self.assertRaisesRegex(ValueError, words):
                Puppet(*args)
        with self.assertRaisesRegex(ValueError, "every body segment"):
            Puppet(self.image, self.marks, PPM, order=["torso"])


class Cutout(unittest.TestCase):
    def test_layers_rebuild_the_drawing(self):
        joints, image = drawing({"arm_l": [-85, -60, 0, 0]})
        pre = premultiply(image)
        at = {n: np.asarray(p) for n, p in marks(joints).items()}
        order = paint_order(depths(joints, YAW))
        out = np.zeros_like(pre)
        for texture, _ in (layers := split(pre, at, PPM, order)).values():
            out = texture + out * (1 - texture[..., 3:] / 255)
        self.assertLess(abs(out - pre).max(), 1.5)
        self.assertEqual(list(layers), order)
        label = segment(pre, np.zeros(pre.shape[:2], bool), at, PPM, order)
        x, y = np.rint(at["elbow_l"] * 0.5 + at["wrist_l"] * 0.5).astype(int)
        self.assertEqual(order[label[y, x]], "forearm_l")

    def test_filters(self):
        a = np.zeros((9, 11), int)
        a[4, 5] = 3
        np.testing.assert_array_equal(np.argwhere(widest(a, 2) == 3).min(0), [2, 3])
        np.testing.assert_array_equal(np.argwhere(widest(a, 2) == 3).max(0), [6, 7])
        flat = np.zeros((40, 40, 4), np.float32)
        flat[10:30, 10:30] = [100, 50, 25, 255]
        half = resize(flat, (20, 20))
        self.assertTrue((half[..., :3] <= half[..., 3:]).all())
        np.testing.assert_allclose(half[10, 10], [100, 50, 25, 255], atol=1)


class Round(unittest.TestCase):
    """Sheet, artist, marks, frames."""

    @classmethod
    def setUpClass(cls):
        cls.keys = [
            {"f": 0, **STANCE},
            {"f": 19, "root": [0.3, 0.8, 0], "arm_l": [-20, 10, 0, 0], "leg_l": [-55, -95, 0, 0]},
        ]
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name)
        cls.seq = [pose(q)[0] for q in controls(cls.keys, 20)]
        cls.tracks = {n: np.array([j[n] for j in cls.seq]) for n in JOINTS}
        doc = {"camera_yaw": YAW}
        spans = [(4, 0, 10), (15, 10, 20)]
        cls.sheet = write_sheet(doc, cls.folder, spans, {"id": "hero"}, cls.tracks, 384)
        draw_sheet(cls.sheet, cls.folder)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def paint(self, t, drawn=None, at=view):
        canvas = Image.new("RGB", SIZE, "#cfd6dd")
        drawn = drawn or load_drawings(self.folder / "poses.json", PPM)
        return canvas, paint_actor(canvas, drawn, t, self.seq[t], at, YAW)

    def test_painted_frames_match_the_true_ones(self):
        drawn = load_drawings(self.folder / "poses.json", PPM)
        for t in (0, 9, 10, 19):
            canvas, report = self.paint(t, drawn)
            true = Image.new("RGB", SIZE, "#cfd6dd")
            art = artist(self.seq[t], ORIGIN, PPM, YAW, SIZE)
            true.paste(art, (0, 0), art)
            figure = np.asarray(art)[..., 3] > 0
            gap = abs(np.asarray(canvas, int) - np.asarray(true, int)).mean(-1)[figure].mean()
            self.assertLess(gap, 16)
            self.assertLess(report["miss_px"], 0.5)
            self.assertIsNone(report["ask"])
        # Frames do not depend on what was painted before.
        self.assertEqual(self.paint(19)[0].tobytes(), canvas.tobytes())

    def test_both_drawings_put_joints_on_the_same_targets_at_a_change(self):
        drawn = load_drawings(self.folder / "poses.json", PPM)
        for k in (0, 1):
            puppet = drawn.build(k, 0)
            _, miss = puppet.pose(marks(self.seq[10]))
            self.assertLess(max(miss.values()), 0.5)

    def test_zoom_and_clipping(self):
        canvas, report = self.paint(5, at=lambda p: project(p, [40.0, 250.0], 1.7 * PPM, YAW))
        self.assertAlmostEqual(report["miss_px"], 0, delta=0.5)
        self.assertGreater(np.asarray(canvas).std(), 5)
        away = np.array([4000.0, 250.0])
        canvas, _ = self.paint(5, at=lambda p: project(p, away, PPM, YAW))
        self.assertEqual(np.ptp(np.asarray(canvas).reshape(-1, 3), axis=0).max(), 0)

    def test_asks_for_a_drawing_when_the_body_turns(self):
        drawn = load_drawings(self.folder / "poses.json", PPM)
        turned = pose({**STANCE, "yaw": 70})[0]
        report = paint_actor(Image.new("RGB", SIZE), drawn, 4, turned, view, YAW)
        self.assertIn("faces another way", report["ask"])
        rows = [paint_actor(Image.new("RGB", SIZE), drawn, t, self.seq[t], view, YAW) for t in (3, 4)]
        self.assertEqual(summary(rows)["asks"], [])
        self.assertEqual([a["from"] for a in summary([*rows, report])["asks"]], [4])

    def test_fit_finds_a_shifted_and_smaller_drawing(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            sheet = json.loads(json.dumps(self.sheet))
            for item in sheet["drawings"]:
                (folder / item["reference"]).write_bytes((self.folder / item["reference"]).read_bytes())
                with Image.open(self.folder / item["drawing"]) as im:
                    small = im.resize((330, 330), Image.Resampling.LANCZOS)
                moved = Image.new("RGBA", (384, 384))
                moved.paste(small, (40, 12))
                (folder / "drawn").mkdir(exist_ok=True)
                moved.save(folder / item["drawing"])
            (folder / "poses.json").write_text(json.dumps(sheet))
            drawn = load_drawings(folder / "poses.json", PPM)
            before = {n: np.array(p) for n, p in sheet["drawings"][0]["marks"].items()}
            lines, poor = adjust(drawn)
            self.assertEqual((len(lines), poor), (2, []))
            after = drawn.sheet["drawings"][0]["marks"]
            for name, p in before.items():
                self.assertLess(np.hypot(*(p * 330 / 384 + [40, 12] - after[name])), 7, name)
            once = json.dumps(drawn.sheet)
            adjust(drawn)
            self.assertEqual(json.dumps(drawn.sheet), once)
            self.assertEqual(overlay(drawn, 200).size, (400, 200))

    def test_problems_name_the_drawing(self):
        sheet = json.loads(json.dumps(self.sheet))
        sheet["drawings"][1]["drawing"] = "drawn/none.png"
        with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
            bad = Path(tmp) / "poses.json"
            (Path(tmp) / "drawn").symlink_to(self.folder / "drawn")
            bad.write_text(json.dumps(sheet))
            with self.assertRaisesRegex(ValueError, "drawing 1 .*missing"):
                load_drawings(bad, PPM)
            sheet = json.loads(json.dumps(self.sheet))
            sheet["spans"][1]["from"] = 11
            bad.write_text(json.dumps(sheet))
            with self.assertRaisesRegex(ValueError, "follow each other"):
                load_drawings(bad, PPM)
        flat = Image.new("RGB", (384, 384), "white")
        kept = (self.folder / self.sheet["drawings"][0]["drawing"]).read_bytes()
        try:
            flat.save(self.folder / self.sheet["drawings"][0]["drawing"])
            with self.assertRaisesRegex(ValueError, "key the background"):
                self.paint(3)
        finally:
            (self.folder / self.sheet["drawings"][0]["drawing"]).write_bytes(kept)
        with self.assertRaisesRegex(ValueError, "outside"):
            self.paint_outside()

    def paint_outside(self):
        load_drawings(self.folder / "poses.json", PPM).span(20)

    def test_preview_movie(self):
        plan = self.folder / "scene.json"
        actor = {"id": "hero", "keys": self.keys}
        scene = {"width": 260, "height": 300, "fps": 20, "frames": 20, "pixels_per_metre": PPM}
        plan.write_text(json.dumps({**scene, "origin": [110, 285], "camera_yaw": YAW, "actors": [actor]}))
        out = self.folder / "hero.mp4"
        report = render(plan, self.folder / "poses.json", out)
        self.assertEqual(report["frames"], 20)
        self.assertGreater(out.stat().st_size, 1000)
        with self.assertRaisesRegex(ValueError, "would replace"):
            render(plan, self.folder / "poses.json", self.folder / "poses.json")


if __name__ == "__main__":
    unittest.main()
