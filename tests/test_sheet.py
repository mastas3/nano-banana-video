"""Finished drawings, corrected marks and input files must survive every command."""

import argparse
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "examples"))
import nb3_drawn
import nb3_poses
from drawings import draw_sheet
from nb3_body import controls, pose
from nb3_drawn import load_drawings, paint_actor, summary
from nb3_poses import choose
from nb3_skeleton import JOINTS
from nb3_stage import project

YAW = 12
KEYS = [
    {"f": 0, "root": [0, 0.85, 0], "arm_l": [-70, -35, 0, 0], "leg_l": [-70, -100, 0, 0]},
    {"f": 20, "root": [0.3, 0.8, 0], "arm_l": [-20, 10, 0, 0], "leg_l": [-55, -95, 0, 0]},
    {"f": 39, "root": [0.5, 0.8, 0], "arm_l": [-120, -60, 0, 0], "leg_l": [-70, -95, 0, 0]},
]


def scene(keys=KEYS, frames=40):
    actor = {"id": "hero", "keys": keys}
    size = {"width": 260, "height": 300, "fps": 20, "pixels_per_metre": 110}
    return {**size, "origin": [90, 285], "camera_yaw": YAW, "frames": frames, "actors": [actor]}


def call(module, *words):
    """Run a command as the shell would. Returns what it printed, or raises SystemExit."""
    parser = argparse.ArgumentParser()
    module.add_parser(parser.add_subparsers())
    options = parser.parse_args([str(w) for w in words])
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        options.func(options)
    return text.getvalue()


class Work(unittest.TestCase):
    """A scene with four finished drawings. Every test gets its own copy."""

    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.master = Path(temp.name)
        (cls.master / "scene.json").write_text(json.dumps(scene()))
        frames = ["--count", 4, "--require", 4, 14, 26, 36, "--size", 256]
        call(nb3_poses, "poses", cls.master / "scene.json", "-o", cls.master / "sheet", *frames)
        draw_sheet(json.loads((cls.master / "sheet/poses.json").read_text()), cls.master / "sheet")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name) / "work"
        shutil.copytree(self.master, self.dir)
        self.plan, self.folder = self.dir / "scene.json", self.dir / "sheet"
        self.file = self.folder / "poses.json"

    def sheet(self):
        return json.loads(self.file.read_text())

    def change(self, edit):
        sheet = self.sheet()
        edit(sheet)
        self.file.write_text(json.dumps(sheet))

    def drawing(self, k, edit):
        path = self.folder / self.sheet()["drawings"][k]["drawing"]
        with Image.open(path) as im:
            edit(im.convert("RGBA")).save(path)

    def finish(self, t):
        """The artist delivers the drawing of frame t."""
        text = self.file.read_text()
        sheet = json.loads(text)
        draw_sheet({**sheet, "drawings": [d for d in sheet["drawings"] if d["frame"] == t]}, self.folder)
        self.file.write_text(text)

    def files(self):
        return {p: p.read_bytes() for p in sorted(self.dir.rglob("*")) if p.is_file()}

    def refuse(self, words, module, *args):
        before = self.files()
        with self.assertRaisesRegex(SystemExit, words):
            call(module, *args)
        self.assertEqual(self.files(), before)

    def paint(self, t, **kw):
        seq = [pose(q)[0] for q in controls(KEYS, 40)]
        canvas, origin = Image.new("RGB", (260, 300), "#cfd6dd"), np.array([90.0, 285.0])
        drawn = load_drawings(self.file, 110, **kw)
        report = paint_actor(canvas, drawn, t, seq[t], lambda p: project(p, origin, 110, YAW), YAW)
        return np.asarray(canvas, int), report


class Outputs(Work):
    def test_drawn_never_replaces_an_input(self):
        item = self.sheet()["drawings"][1]
        movie = self.dir / "movie.mp4"
        make = ["drawn", self.file, "--plan", self.plan, "-o"]
        for target in (self.file, self.folder / item["reference"], self.folder / item["drawing"]):
            self.refuse("would replace", nb3_drawn, "drawn", self.file, "--check", target)
            self.refuse("would replace", nb3_drawn, *make, movie, "--report", target)
            self.refuse("would replace", nb3_drawn, *make, target)
        self.refuse("would replace", nb3_drawn, *make, movie, "--report", self.plan)
        self.refuse("same file", nb3_drawn, *make, movie, "--report", movie)
        self.refuse("same file", nb3_drawn, *make, movie, "--report", self.dir / "MOVIE.mp4")
        self.refuse("is a folder", nb3_drawn, "drawn", self.file, "--check", self.folder)
        self.refuse("--output", nb3_drawn, "drawn", self.file, "--fit", "--report", self.dir / "r.json")
        self.assertFalse(movie.exists())

    def test_other_names_of_an_input_are_seen(self):
        (self.dir / "link.json").symlink_to(self.file)
        self.refuse("would replace", nb3_drawn, "drawn", self.file, "--check", self.dir / "link.json")
        other = self.folder / "POSES.JSON"
        if other.exists():  # this disk ignores case
            self.refuse("would replace", nb3_drawn, "drawn", self.file, "--check", other)

    def test_poses_never_replaces_its_scene_or_finished_drawings(self):
        plan = self.dir / "new" / "poses.json"
        plan.parent.mkdir()
        plan.write_text(self.plan.read_text())
        self.refuse("would replace", nb3_poses, "poses", plan, "-o", plan.parent, "--redo")
        self.refuse("finished drawings", nb3_poses, "poses", self.plan, "-o", self.folder / "drawn")


class Extend(Work):
    def correct(self):
        """A hand correction, a hand order and a drawing in another size."""

        def edit(sheet):
            sheet["drawings"][2]["marks"]["wrist_l"][0] += 9
            sheet["drawings"][1]["order"] = ["torso", "head"] + [
                part + side for part in ("thigh", "calf", "upperarm", "forearm") for side in ("_r", "_l")
            ]

        self.change(edit)
        self.drawing(3, lambda im: im.resize((512, 512)))

    def test_files_are_named_by_frame(self):
        names = [d["drawing"] for d in self.sheet()["drawings"]]
        self.assertEqual(names, [f"drawn/pose_f{t:04d}.png" for t in (4, 14, 26, 36)])

    def test_adding_a_frame_keeps_everything_else(self):
        self.correct()
        before, files = self.sheet(), self.files()
        text = call(nb3_poses, "poses", self.plan, "-o", self.folder, "--add", 20)
        after = self.sheet()
        self.assertEqual([d["frame"] for d in after["drawings"]], [4, 14, 20, 26, 36])
        for old in before["drawings"]:
            new = next(d for d in after["drawings"] if d["frame"] == old["frame"])
            self.assertEqual(new, old)
        for path, data in files.items():
            if path != self.file:
                self.assertEqual(path.read_bytes(), data, path.name)
        self.assertIn("drawn/pose_f0020.png", text)
        self.assertNotIn("drawn/pose_f0014.png", text)
        used = [after["drawings"][s["drawing"]]["frame"] for s in after["spans"]]
        self.assertEqual(used, [4, 14, 20, 26, 36])
        self.assertEqual([after["spans"][0]["from"], after["spans"][-1]["to"]], [0, 40])
        with self.assertRaisesRegex(ValueError, "pose_f0020.png"):
            load_drawings(self.file, 110)
        self.finish(20)
        self.assertIsNone(self.paint(20)[1]["ask"])

    def test_old_names_still_work(self):
        def rename(sheet):
            for k, item in enumerate(sheet["drawings"]):
                stem = f"pose_{k:02d}_f{item['frame']:04d}"
                for field, folder in (("reference", self.folder), ("drawing", self.folder / "drawn")):
                    old = self.folder / item[field]
                    old.rename(folder / f"{stem}.png")
                    item[field] = str((folder / f"{stem}.png").relative_to(self.folder))
                item.pop("reference_pixels_per_metre", None)
            sheet.pop("character", None)

        self.change(rename)
        picture = self.paint(14)[0]
        call(nb3_poses, "poses", self.plan, "-o", self.folder, "--add", 20)
        sheet = self.sheet()
        names = [d["drawing"] for d in sheet["drawings"]]
        self.assertEqual(names[1:3], ["drawn/pose_01_f0014.png", "drawn/pose_f0020.png"])
        self.finish(20)
        np.testing.assert_array_equal(self.paint(14)[0], picture)

    def test_a_changed_pose_asks_for_a_new_drawing(self):
        keys = json.loads(json.dumps(KEYS))
        keys[2]["arm_l"] = [-20, -10, 0, 0]
        self.plan.write_text(json.dumps(scene(keys)))
        self.correct()
        before, files = self.sheet(), self.files()
        text = call(nb3_poses, "poses", self.plan, "-o", self.folder, "--add")
        after = {d["frame"]: d for d in self.sheet()["drawings"]}
        for old in before["drawings"][:2]:
            self.assertEqual(after[old["frame"]], old)
        for t in (26, 36):
            self.assertEqual(after[t]["drawing"], f"drawn/pose_f{t:04d}_2.png")
            self.assertIn(f"drawn/pose_f{t:04d}_2.png", text)
            self.assertRegex(text, f"frame {t}.*pose changed")
        for path, data in files.items():
            if path != self.file:
                self.assertEqual(path.read_bytes(), data, path.name)
        # The sheet with the corrected marks of the old drawings is still there.
        self.assertEqual(json.loads((self.folder / "poses_before_1.json").read_text()), before)
        with self.assertRaisesRegex(ValueError, "missing"):
            load_drawings(self.file, 110)

    def test_a_moved_actor_keeps_its_drawings(self):
        keys = [{**k, "root": [k["root"][0] + 2, *k["root"][1:]]} for k in KEYS]
        self.plan.write_text(json.dumps(scene(keys)))
        before = self.sheet()["drawings"]
        call(nb3_poses, "poses", self.plan, "-o", self.folder, "--add")
        self.assertEqual(self.sheet()["drawings"], before)

    def test_redo_keeps_finished_drawings_of_the_same_poses(self):
        self.correct()
        before = {d["frame"]: d for d in self.sheet()["drawings"]}
        text = call(nb3_poses, "poses", self.plan, "-o", self.folder, "--redo", "--count", 2)
        after = {d["frame"]: d for d in self.sheet()["drawings"]}
        for t, item in before.items():
            self.assertEqual(after[t], item)
        self.assertIn("not used", text)
        call(nb3_poses, "poses", self.plan, "-o", self.folder, "--add", 26, "--hold", 2)
        used = {self.sheet()["drawings"][s["drawing"]]["frame"] for s in self.sheet()["spans"]}
        self.assertIn(26, used)

    def test_a_finished_file_without_an_entry_is_not_trusted(self):
        self.file.unlink()
        call(nb3_poses, "poses", self.plan, "-o", self.folder, "--count", 1, "--require", 14)
        self.assertEqual(self.sheet()["drawings"][0]["drawing"], "drawn/pose_f0014_2.png")

    def test_bad_requests(self):
        command = ["poses", self.plan, "-o", self.folder, "--add"]
        self.refuse("outside", nb3_poses, *command, 40)
        self.refuse("13, 14 and 15 .*--hold", nb3_poses, *command, 15, 13)
        self.refuse("--count", nb3_poses, *command, 20, "--count", 3)
        self.refuse("no pose sheet", nb3_poses, "poses", self.plan, "-o", self.dir / "x", "--add", 3)
        self.refuse("--add", nb3_poses, "poses", self.plan, "-o", self.folder)


class Fit(Work):
    def test_corrected_marks_are_kept_unless_forced(self):
        def edit(sheet):
            sheet["drawings"][2]["marks"]["wrist_l"][0] += 9

        guide = self.sheet()["drawings"][2]["marks"]["wrist_l"]
        self.change(edit)
        hand = self.sheet()["drawings"][2]
        self.drawing(1, lambda im: shifted(im, 20))
        text = call(nb3_drawn, "drawn", self.file, "--fit")
        self.assertEqual(self.sheet()["drawings"][2], hand)
        self.assertRegex(text, "drawing 2 .*frame 26.*corrected.*--force")
        moved = self.sheet()["drawings"][1]
        self.assertAlmostEqual(moved["marks"]["head"][0] - moved["reference_marks"]["head"][0], 20, delta=3)
        # What a fit wrote is not a correction, so fitting again is allowed and gives the same.
        call(nb3_drawn, "drawn", self.file, "--fit")
        self.assertEqual(self.sheet()["drawings"][1], moved)
        call(nb3_drawn, "drawn", self.file, "--fit", "--force")
        self.assertAlmostEqual(self.sheet()["drawings"][2]["marks"]["wrist_l"][0], guide[0], delta=2)

    def test_unkeyed_pictures_and_bad_matches_are_refused(self):
        self.drawing(0, on_green)
        self.refuse("drawing 0 .*frame 4.*background", nb3_drawn, "drawn", self.file, "--fit")
        shutil.copy(self.master / "sheet/drawn/pose_f0004.png", self.folder / "drawn")
        self.drawing(3, bar)
        before = self.sheet()["drawings"][3]
        with self.assertRaisesRegex(SystemExit, "drawing 3 .*frame 36.*overlap"):
            call(nb3_drawn, "drawn", self.file, "--fit")
        self.assertEqual(self.sheet()["drawings"][3], before)


def shifted(im, dx):
    out = Image.new("RGBA", im.size)
    out.paste(im, (dx, 0))
    return out


def on_green(im):
    out = Image.new("RGBA", im.size, "#00ff00")
    out.alpha_composite(im)
    return out


def bar(im):
    out = Image.new("RGBA", im.size)
    out.paste("#883311", (30, 20, 230, 50))
    return out


def alpha(change):
    def edit(im):
        a = np.array(im)
        a[..., 3] = np.rint(change(a[..., 3].astype(float))).clip(0, 255)
        return Image.fromarray(a)

    return edit


class Pictures(Work):
    def test_a_background_that_was_not_keyed_is_refused(self):
        self.drawing(1, on_green)
        with self.assertRaisesRegex(ValueError, "drawing 1 .*frame 14.*background"):
            self.paint(14)
        self.assertIsNone(self.paint(4)[1]["ask"])

    def test_a_nearly_solid_inside_leaves_no_gaps(self):
        true = self.paint(20)[0]
        figure = abs(true - [207, 214, 221]).max(-1) > 40
        for level in (250, 240, 200):
            with self.subTest(level=level):
                shutil.copytree(self.master / "sheet/drawn", self.folder / "drawn", dirs_exist_ok=True)
                self.drawing(1, alpha(lambda a, level=level: a * level / 255))
                self.drawing(2, alpha(lambda a, level=level: a * level / 255))
                gap = abs(self.paint(20)[0] - true).max(-1)[figure]
                self.assertLess(gap.mean(), 2)
                self.assertLess((gap > 60).mean(), 0.01)

    def test_soft_edges_stay_soft(self):
        path = self.folder / self.sheet()["drawings"][1]["drawing"]
        with Image.open(path) as im:
            before = np.array(im.convert("RGBA"))
        after = np.array(load_drawings(self.file, 110).picture(1)[0])
        np.testing.assert_array_equal(after, before)
        self.assertGreater(((before[..., 3] > 0) & (before[..., 3] < 255)).sum(), 100)

    def test_a_see_through_character_is_refused(self):
        self.drawing(1, alpha(lambda a: a / 2))
        with self.assertRaisesRegex(ValueError, "drawing 1 .*see-through"):
            self.paint(14)

    def test_an_empty_drawing_is_named(self):
        self.drawing(1, alpha(lambda a: a * 0))
        with self.assertRaisesRegex(ValueError, "drawing 1 .*empty"):
            self.paint(14)

    def test_bad_marks_are_named(self):
        for value, words in (
            ([-120, 300], "outside.*wrist_l"),
            ([4000, 30], "outside.*wrist_l"),
            (None, "wrist_l"),
            ([1], "wrist_l"),
            (["a", 2], "wrist_l"),
            ([float("nan"), 2], "wrist_l"),
        ):
            with self.subTest(value=value):
                self.change(lambda s, value=value: s["drawings"][1]["marks"].update(wrist_l=value))
                with self.assertRaisesRegex(ValueError, "drawing 1 .*frame 14.*" + words):
                    load_drawings(self.file, 110)
                # The check picture is how one finds the mistake, so it must still be possible.
                text = call(nb3_drawn, "drawn", self.file, "--check", self.dir / "check.png")
                self.assertRegex(text, "drawing 1 .*wrist_l")
        self.change(lambda s: s["drawings"][1]["marks"].pop("wrist_l"))
        with self.assertRaisesRegex(ValueError, "drawing 1 .*wrist_l"):
            load_drawings(self.file, 110)

    def test_the_command_checks_every_drawing_before_it_renders(self):
        self.drawing(3, on_green)
        movie = self.dir / "movie.mp4"
        self.refuse("drawing 3", nb3_drawn, "drawn", self.file, "--plan", self.plan, "-o", movie)


class Memory(Work):
    def test_only_a_few_bent_drawings_are_kept(self):
        drawn = load_drawings(self.file, 60)
        seq = [pose(q)[0] for q in controls(KEYS, 40)]
        most = 0
        for zoom in (1.0, 1.4, 2.0):
            for t in range(0, 40, 4):
                at = lambda p, ppm=60 * zoom: project(p, np.array([60.0, 150.0]), ppm, YAW)  # noqa: E731
                paint_actor(Image.new("RGB", (120, 160)), drawn, t, seq[t], at, YAW)
                most = max(most, len(drawn.built))
        self.assertLessEqual(most, nb3_drawn.KEEP)

    def test_what_is_needed_next_stays(self):
        drawn = load_drawings(self.file, 60)
        drawn.sheet["spans"] = [
            {"drawing": k, "from": 4 * i, "to": 4 * i + 4, "borrow": {}}
            for i, k in enumerate([0, 1, 0, 1, 2, 3, 0, 1, 2, 3])
        ]
        built = []
        drawn.build = lambda k, level: built.append(k) or object()
        for t in range(40):
            drawn.cast(t, 0)
        self.assertEqual(built, [0, 1, 2, 3])
        old, nb3_drawn.KEEP = nb3_drawn.KEEP, 2
        self.addCleanup(setattr, nb3_drawn, "KEEP", old)
        drawn.built.clear()
        built.clear()
        for t in range(16):
            drawn.cast(t, 0)
        self.assertEqual(built, [0, 1])


class Asks(Work):
    def test_a_part_reports_scene_frames(self):
        turned = pose({**KEYS[0], "yaw": 80})[0]
        drawn, canvas = load_drawings(self.file, 60), Image.new("RGB", (120, 160))
        at = lambda p: project(p, np.array([60.0, 150.0]), 60, YAW)  # noqa: E731
        rows = [paint_actor(canvas, drawn, t, turned, at, YAW) for t in (14, 15, 16)]
        (ask,) = summary(rows)["asks"]
        self.assertEqual((ask["from"], ask["to"]), (14, 16))


class Reasons(unittest.TestCase):
    def test_a_fast_frame_is_named_with_a_way_out(self):
        x = np.repeat([0.0, 30.0, 60.0, 90.0], [20, 1, 1, 20])
        cost = abs(x[:, None] - x)
        with self.assertRaisesRegex(ValueError, "frame 20 .*4 frames.*--hold 1.*--tolerance") as caught:
            choose(cost, tolerance=10, required=[20], hold=4)
        limit = float(str(caught.exception).split("--tolerance ")[1].split()[0].rstrip(",."))
        choose(cost, tolerance=limit, required=[20], hold=4)
        with self.assertRaises(ValueError):
            choose(cost, tolerance=limit - 1, required=[20], hold=4)

    def test_frames_too_close_together(self):
        cost = np.zeros((30, 30))
        with self.assertRaisesRegex(ValueError, "10, 11 and 12.*--hold 1"):
            choose(cost, tolerance=1, required=[10, 11, 12], hold=4)

    def test_too_few_or_too_many_drawings(self):
        cost = np.zeros((30, 30))
        with self.assertRaisesRegex(ValueError, "--count 2.*3 required"):
            choose(cost, count=2, required=[2, 10, 20], hold=4)
        with self.assertRaisesRegex(ValueError, "--count 9.*--hold 3"):
            choose(cost, count=9, hold=4)


if __name__ == "__main__":
    unittest.main()
