"""Framing guarantees, solver oracles and the behaviour a director asked for."""

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from nb3_camera import (
    Camera,
    add_parser,
    measure,
    overshoot,
    plan_camera,
    plate_boxes,
    solve_camera,
    stage_view,
)
from nb3_body import controls, pose
from nb3_dynamics import correct_plan
from nb3_follow import body_points, quick_tracks, view_plane
from nb3_framing import Framing, safe_reach
from nb3_pathsolve import back_substitute, factor, minimise
from nb3_stage import project

WIDE = 16 / 9


def ease(t, start, length):
    u = np.clip((t - start) / length, 0, 1)
    return u * u * (3 - 2 * u)


def actor(x, y, angle):
    """Feet, head and a 1.4 m blade held at shoulder height. Angle in degrees."""
    a = np.radians(angle)
    dots = [(-0.25, 0), (0.25, 0), (-0.15, 1.8), (0.15, 1.8)]
    body = [np.stack([x + dx, y + dy], 1) for dx, dy in dots]
    tip = np.stack([x + 1.4 * np.cos(a), y + 1.35 + 1.4 * np.sin(a)], 1)
    return np.stack([*body, tip], 1)


def fight(fps=60):
    """Approach, clash with blades up, one leap, one exit. Ten seconds."""
    t = np.arange(10 * fps) / fps
    up = 95 * (ease(t, 2.8, 0.3) - ease(t, 3.5, 0.4))
    leap = 1.7 * np.maximum(0, 1 - ((t - 5) / 0.55) ** 2)
    hero = actor(-5 + 4.3 * ease(t, 0, 3), 0 * t, 10 + up)
    away = 2 * ease(t, 4.5, 1) + 7 * ease(t, 6.5, 2)
    rival = actor(5 - 4.3 * ease(t, 0, 3) + away, leap, 170 - up)
    rival[t > 7.5] = np.nan
    return np.concatenate([hero, rival], 1)


def tight(points, aspect, margin=0.08):
    low, high = np.nanmin(points, 1), np.nanmax(points, 1)
    size = (high - low) / (2 * (1 - 2 * margin) * np.array([aspect, 1]))
    return Camera((low + high) / 2, size.max(axis=1), aspect, {})


def smoothed(camera, width):
    def mean(v):
        padded = np.pad(v, (width // 2, width - 1 - width // 2), mode="edge")
        return np.convolve(padded, np.ones(width) / width, mode="valid")

    centre = np.column_stack([mean(v) for v in camera.centre.T])
    return Camera(centre, mean(camera.half_height), camera.aspect, {})


class SolverTest(unittest.TestCase):
    def test_block_reduction_matches_dense(self):
        rng = np.random.default_rng(4)
        for count in (1, 2, 3, 4, 7, 8, 21):
            full = np.eye(9 * count)
            for b in range(count - 1):
                part = rng.normal(size=(18, 18))
                full[9 * b : 9 * b + 18, 9 * b : 9 * b + 18] += part @ part.T
            cut = full.reshape(count, 9, count, 9).swapaxes(1, 2)
            at = np.arange(count)
            rhs = rng.normal(size=(count, 9))
            x = back_substitute(factor(cut[at, at], cut[at[:-1], at[1:]]), rhs)
            np.testing.assert_allclose(full @ x.ravel(), rhs.ravel(), atol=1e-10)

    def test_first_difference_matches_dynamic_programming(self):
        # With velocity cost alone an optimum only takes values found in the data, so
        # trying them all with dynamic programming is exact.
        rng = np.random.default_rng(8)
        for frames in (1, 2, 9, 60):
            goal = np.cumsum(rng.integers(-2, 3, frames)).astype(float)
            floor = goal + rng.integers(-3, 1, frames)
            values = np.unique([*goal, *floor])
            cost = np.zeros(len(values))
            step = 1.7 * np.abs(values[:, None] - values)
            for g, f in zip(goal, floor):
                cost = (cost + step).min(axis=1) + np.abs(values - g) + 0.3 * values
                cost[values < f] = np.inf
            x, info = minimise(
                goal[:, None] + 1,
                [(1, np.full((frames - 1, 1), 1.7), 0.0)],
                np.eye(1),
                goal[:, None],
                np.ones((frames, 1)),
                np.full((frames, 1), 0.3),
                -np.eye(1),
                -floor[:, None],
            )
            x = x[:, 0]
            value = 1.7 * np.abs(np.diff(x)).sum() + np.abs(x - goal).sum() + 0.3 * x.sum()
            self.assertTrue(info["converged"])
            self.assertGreaterEqual((x - floor).min(), -1e-5)
            self.assertAlmostEqual(value, cost.min(), delta=1e-4 * (1 + abs(value)))

    def test_all_orders_match_linear_program(self):
        try:
            from scipy.optimize import linprog
        except ImportError:
            self.skipTest("SciPy is optional and only checks this solver")
        rng = np.random.default_rng(2)
        for frames in (3, 4, 31):
            goal = np.cumsum(rng.normal(size=(frames, 1)), axis=0)
            limit = goal + rng.uniform(-1, 2, (frames, 1))
            smooth = [(k, np.full((frames - k, 1), w), s) for k, w, s in
                      [(1, 2.0, 0.0), (1, 3.0, 0.2), (2, 5.0, 0.0), (3, 9.0, 0.0)] if frames > k]
            x, info = minimise(goal, smooth, np.eye(1), goal, np.ones((frames, 1)),
                               np.zeros((frames, 1)), np.eye(1), limit)
            eye = np.eye(frames)
            rows = np.vstack([np.diff(eye, k, axis=0) for k, _, _ in smooth] + [eye])
            shift = np.concatenate([np.full(frames - k, s) for k, _, s in smooth] + [goal[:, 0]])
            weight = np.concatenate([w[:, 0] for _, w, _ in smooth] + [np.ones(frames)])
            bound = -np.eye(len(rows))
            table = np.vstack([np.hstack([rows, bound]), np.hstack([-rows, bound]),
                               np.hstack([eye, np.zeros((frames, len(rows)))])])
            best = linprog(np.concatenate([np.zeros(frames), weight]), A_ub=table,
                           b_ub=np.concatenate([shift, -shift, limit[:, 0]]), bounds=(None, None))
            value = weight @ np.abs(rows @ x[:, 0] - shift)
            self.assertTrue(info["converged"])
            self.assertAlmostEqual(value, best.fun, delta=1e-5 * (1 + best.fun))


class FramingTest(unittest.TestCase):
    def assert_framed(self, points, camera, margin=0.08):
        """Independent check in output pixels through the stage projection."""
        height = 1080
        width = camera.aspect * height
        origin, ppm = stage_view(camera, width, height)
        for f, row in enumerate(points):
            row = row[~np.isnan(row).any(axis=1)]
            if len(row):
                xy = project(np.column_stack([row, 0 * row[:, 0]]), origin[f], ppm[f], 0)
                rim = np.array([width, height]) * margin
                self.assertTrue((xy >= rim - 1e-6).all(), f)
                self.assertTrue((xy <= [width, height] - rim + 1e-6).all(), f)

    def test_fight_is_framed_and_calm(self):
        points = fight()
        camera = solve_camera(points, WIDE)
        self.assertTrue(camera.report["solver"]["converged"])
        self.assertEqual(camera.report["violations"], 0)
        self.assertEqual(overshoot(points, camera).max(), 0)
        self.assert_framed(points, camera)
        fitted = tight(points, WIDE)
        mean = smoothed(fitted, 31)
        ours, shaky, soft = (measure(c, 60) for c in (camera, fitted, mean))
        self.assertGreater((overshoot(points, mean) > 1e-6).sum(), 60)
        self.assertLess(ours["acceleration"], 0.1 * shaky["acceleration"])
        self.assertLess(ours["acceleration"], 0.6 * soft["acceleration"])
        self.assertGreater(ours["still_share"], 0.3)
        # Closer framing is worth having: the size stays near what the points need.
        self.assertLess(camera.half_height.mean(), 1.5 * fitted.half_height.mean())

    def test_entrance_is_prepared_without_a_jump(self):
        t = np.arange(360) / 60
        guest = actor(5 - 2 * ease(t, 3, 2), 0 * t, 160)
        points = np.concatenate([actor(0 * t, 0 * t, 20), guest], 1)
        seen = np.ones(points.shape[:2], bool)
        seen[:150, 5:] = False
        camera = solve_camera(points, WIDE, mask=seen)
        hidden = points.copy()
        hidden[~seen] = np.nan
        same = solve_camera(hidden, WIDE)
        np.testing.assert_array_equal(camera.centre, same.centre)
        self.assert_framed(hidden, camera)
        self.assertLess(measure(camera, 60)["peak_speed"], 4)
        self.assertGreater(measure(tight(hidden, WIDE), 60)["peak_speed"], 40)
        change = np.abs(np.diff(camera.half_height)) / camera.half_height[1:]
        self.assertLess(change.max(), 0.05)

    def test_frames_without_anybody(self):
        points = fight()
        points[:40] = points[300:360] = points[-30:] = np.nan
        camera = solve_camera(points, WIDE)
        self.assert_framed(points, camera)
        self.assertLess(measure(camera, 60)["peak_speed"], 4)
        with self.assertRaisesRegex(ValueError, "at least one visible"):
            solve_camera(points * np.nan, WIDE)

    def test_short_shots(self):
        for frames in (1, 2, 3, 4, 5, 7):
            camera = solve_camera(fight()[:frames], WIDE)
            self.assertEqual(camera.centre.shape, (frames, 2))
            self.assertEqual(overshoot(fight()[:frames], camera).max(), 0)

    def test_limits_name_frame_and_reason(self):
        points = fight()
        parts = ("toe_l", "toe_r", "head", "neck", "sword")
        names = [f"{who}.{part}" for who in ("hero", "rival") for part in parts]
        toes = "^frame 0: .*hero.toe_l and rival.toe_r"
        off = {"f": 30, "centre": [-9, 1], "half_height": 3}
        for options, words in [
            ({"zoom": (None, 2)}, toes + " .*zoom limits need .*at most 2"),
            ({"bounds": [-12, -8, 16, 2.7]}, r"^frame 1\d\d: .*sword near the top plate"),
            ({"bounds": [-9, -9, 9, 9], "zoom": (10, None)}, "^frame 0: .*zoom limits.*plate bounds"),
            ({"pins": [off]}, "^frame 30: .*rival.toe_r with the pinned"),
            ({"pins": [{"f": 600, "half_height": 3}]}, "pin frame 600"),
        ]:
            with self.assertRaisesRegex(ValueError, words):
                solve_camera(points, WIDE, names=names, **options)

    def test_relax_returns_least_overshoot(self):
        points = fight()
        bounds = np.array([-9.0, -0.4, 9.0, 3.1])
        camera = solve_camera(points, WIDE, zoom=(None, 1.6), bounds=bounds, relax=True)
        # Brute force: the smallest possible overshoot per frame over a grid of sizes.
        framing = Framing(np.nan_to_num(points), ~np.isnan(points).any(axis=2), [""] * 10,
                          WIDE, safe_reach(0.08), bounds.reshape(2, 2))
        least = np.full(len(points), np.inf)
        for h in np.linspace(0.5, 1.6, 1101):
            need = np.zeros(len(points))
            for axis in (0, 1):
                below, above = framing.limits(axis)
                for kind, a, u in below:
                    for other, b, v in above:
                        share = (kind == "point") + (other == "point")
                        if share:
                            need = np.maximum(need, (a + u * h - b - v * h) / share)
            least = np.minimum(least, need)
        actual = overshoot(points, camera)
        self.assertTrue((actual >= least - 2e-3).all())
        near = np.convolve(least > 1e-9, np.ones(121), mode="same") > 0
        self.assertFalse(actual[~near].any())
        self.assertLess(actual.sum(), 1.5 * least.sum())
        self.assertAlmostEqual(actual.max(), least.max(), delta=1e-3)
        self.assertEqual(camera.report["violations"], int((actual > 1e-9).sum()))
        self.assertEqual(camera.report["worst_frame"], int(actual.argmax()))
        self.assert_inside(camera, bounds)
        self.assertLessEqual(camera.half_height.max(), 1.6)
        self.assertLess(measure(camera, 60)["peak_speed"], 6)

    def assert_inside(self, camera, bounds):
        reach = camera.half_height[:, None] * [camera.aspect, 1]
        self.assertTrue((camera.centre - reach >= bounds[:2] - 1e-9).all())
        self.assertTrue((camera.centre + reach <= bounds[2:] + 1e-9).all())

    def test_plate_pins_and_margins(self):
        points = fight()
        bounds = np.array([-8.0, -1.2, 11.0, 6.0])
        pins = [{"f": 100, "half_height": 3.3}, {"f": 400, "centre": [1.25, 2.0]}]
        margin = {"left": 0.05, "right": 0.02, "top": 0.12, "bottom": 0.03}
        camera = solve_camera(points, WIDE, bounds=bounds, pins=pins, margin=margin)
        self.assertEqual(camera.half_height[100], 3.3)
        self.assertEqual(camera.centre[400].tolist(), [1.25, 2.0])
        self.assertLess(overshoot(points, camera, margin=margin).max(), 1e-12)
        self.assert_inside(camera, bounds)
        self.assertLess(measure(camera, 60)["peak_speed"], 4)
        boxes = plate_boxes(camera, bounds, (1900, 720))
        self.assertTrue((boxes[:, :2] >= 0).all() and (boxes[:, 2:] <= [1900, 720]).all())
        # A plate at 100 pixels per metre: the crop is as large as the view.
        np.testing.assert_allclose(boxes[:, 3] - boxes[:, 1], 200 * camera.half_height)
        left = camera.centre[:, 0] - WIDE * camera.half_height
        np.testing.assert_allclose(boxes[:, 0], 100 * (left + 8))


class TasteTest(unittest.TestCase):
    def shift(self, seconds, fps=60, **options):
        t = np.arange(9 * fps) / fps
        x = np.where((t >= 4) & (t < 4 + seconds), 0.4, 0)
        points = np.stack([np.stack([x + dx, 0 * x + dy], 1) for dx, dy in [(-1, 0), (1, 2)]], 1)
        return solve_camera(points, WIDE, fps=fps, margin=0, zoom=(2, 5), **options)

    def test_stillness_is_a_duration(self):
        for seconds in (0.2, 0.9, 1.9):
            self.assertEqual(self.shift(seconds).report["still_share"], 1.0)
        self.assertGreater(np.ptp(self.shift(4).centre[:, 0]), 0.35)
        self.assertGreater(np.ptp(self.shift(1.9, stillness=0.4, ease=0.4).centre[:, 0]), 0.35)

    def test_result_does_not_depend_on_rate_or_units(self):
        slow, fast = fight(30), fight(60)
        a, b = solve_camera(slow, WIDE, fps=30), solve_camera(fast, WIDE)
        np.testing.assert_allclose(a.half_height, b.half_height[::2], rtol=0.04)
        c = solve_camera(100 * fast, WIDE)
        np.testing.assert_allclose(c.half_height, 100 * b.half_height, rtol=0.002)

    def test_steady_run_gets_a_steady_pan_with_lead_room(self):
        t = np.arange(480) / 60
        points = actor(3 * t, 0.05 * np.abs(np.sin(9 * t)), 0 * t + 90)
        for lead, low, high in ((0, -0.2, 0.2), (0.5, 1.2, 1.8)):
            camera = solve_camera(points, WIDE, lead=lead)
            ahead = camera.centre[120:360, 0] - 3 * t[120:360]
            self.assertTrue(low < ahead.min() and ahead.max() < high, lead)
            speed = np.diff(camera.centre[120:360, 0]) * 60
            np.testing.assert_allclose(speed, 3, atol=0.02)
            self.assertLess(np.ptp(camera.half_height[120:360]), 1e-2)

    def test_deterministic_and_long(self):
        points = np.concatenate([fight()] * 5)
        a, b = solve_camera(points, WIDE), solve_camera(points, WIDE)
        self.assertEqual(a.centre.tobytes(), b.centre.tobytes())
        self.assertEqual(a.half_height.tobytes(), b.half_height.tobytes())
        self.assertTrue(a.report["solver"]["converged"])
        self.assertEqual(a.report["violations"], 0)

    def test_invalid_settings(self):
        points = fight()[:9]
        for options in (
            {"margin": 0.5}, {"margin": {"side": 0.1}}, {"zoom": (3, 1)}, {"zoom": (-1, 2)},
            {"bounds": [0, 0, 0, 1]}, {"stillness": 0}, {"ease": "slow"}, {"pace": np.inf},
            {"lead": -1}, {"balance": (0.5, 2)}, {"names": ["one"]},
            {"mask": np.ones((9, 3), bool)},
            {"pins": [{"f": 1}]}, {"pins": [{"f": 1, "centre": [1]}]},
        ):
            with self.assertRaises(ValueError, msg=options):
                solve_camera(points, WIDE, **options)
        with self.assertRaisesRegex(ValueError, "no extent"):
            solve_camera(points[:, 0], WIDE)
        with self.assertRaisesRegex(ValueError, "frame 2: .*infinite"):
            solve_camera(np.where(np.arange(9)[:, None, None] == 2, np.inf, points), WIDE)


class BodySceneTest(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads((ROOT / "examples" / "body.json").read_text(encoding="utf8"))
        self.tracks = quick_tracks(self.doc)

    def test_points_follow_the_stage_projection(self):
        origin, ppm = np.array([480.0, 496.0]), 180.0
        xyz = self.tracks["fencer.sword"]
        flat = view_plane(xyz, 18)
        np.testing.assert_allclose(origin + flat * [ppm, -ppm], project(xyz, origin, ppm, 18))
        points, names = body_points(self.tracks, 18, actors=self.doc["actors"])
        tip = [i for i, name in enumerate(names) if name == "fencer.sword"]
        np.testing.assert_allclose(points[:, tip].mean(axis=1), flat, atol=1e-12)
        cloth = np.zeros((181, 4, 2, 3))
        cloth[:, 3, 1] = [7, 8, 0]
        tracks = {**self.tracks, "fps": np.array(60), "fencer.piece_0": cloth}
        self.assertEqual(np.nanmax(body_points(tracks, 0)[0][..., 1]), 8)
        self.assertLess(np.nanmax(body_points(tracks, 0, cloth=0.75)[0][..., 1]), 4)
        self.assertNotIn("fencer.piece_0", body_points(tracks, 0, cloth=0)[1])

    def test_blade_spans_and_floor(self):
        bare = [{**self.doc["actors"][0], "sword": False}]
        self.assertNotIn("fencer.sword", body_points(self.tracks, 18, actors=bare)[1])
        points, _ = body_points(self.tracks, 18, spans={"fencer": [[0, 9], [50, 60]]})
        gone = np.isnan(points).all(axis=(1, 2))
        self.assertEqual(np.flatnonzero(~gone).tolist(), [*range(10), *range(50, 61)])
        lifted = {key: value + [0, 5, 0] for key, value in self.tracks.items()}
        self.assertEqual(np.nanmin(body_points(lifted, 18)[0][..., 1]), 0)
        self.assertGreater(np.nanmin(body_points(lifted, 18, ground=None)[0][..., 1]), 4)
        for spans in ({"ghost": [0, 5]}, {"fencer": [9, 5]}):
            with self.assertRaises(ValueError):
                body_points(self.tracks, 18, spans=spans)

    def test_scene_solves_with_defaults(self):
        camera = plan_camera({**self.doc, "camera": "auto"})
        points, _ = body_points(self.tracks, 18, actors=self.doc["actors"])
        self.assertEqual(overshoot(points, camera).max(), 0)
        fitted = tight(points, WIDE)
        calm, shaky = (measure(c, 60)["acceleration"] for c in (camera, fitted))
        self.assertLess(calm, 0.05 * shaky)
        self.assertGreater((overshoot(points, smoothed(fitted, 31)) > 1e-6).sum(), 30)
        pins = [{"f": 50, "half_height": 2}, {"f": 5, "half_height": 3}]
        part = plan_camera({**self.doc, "camera": {"pins": pins}}, first=40, last=99)
        self.assertEqual((len(part.centre), part.half_height[10]), (60, 2))
        with self.assertRaisesRegex(ValueError, r"^frame 1\d\d: .*fencer.sword"):
            plan_camera({**self.doc, "camera": {"zoom": [None, 1.45]}}, first=80)
        with self.assertRaisesRegex(ValueError, "unknown camera options"):
            plan_camera({**self.doc, "camera": {"stilness": 2}})
        # A plate stays where the fixed camera showed it, so the blade runs off its top.
        with self.assertRaisesRegex(ValueError, "fencer.sword near the top plate edge"):
            plan_camera({**self.doc, "plate": "studio.png", "origin": [480, 440]})

    def test_the_corrected_motion_is_framed(self):
        """Gravity turns a jump drawn 17 cm high into one of 68 cm. The camera has to know."""
        def stand(x, y=0.85, foot=0.075):
            return {"root": [x, y, 0], "ankle_l": [x + 0.2, foot, 0.1], "ankle_r": [x - 0.2, foot, -0.1]}

        contacts = [{"foot": s, "from": a, "to": b} for s in "lr" for a, b in ((0, 30), (75, 129))]
        keys = [{"f": 0, **stand(0)}, {"f": 30, **stand(0)}, {"f": 52, **stand(1.2, 1, 0.35)}, {"f": 75, **stand(2.4)}]
        actor = {"id": "x", "sword": True, "keys": keys, "dynamics": {"contacts": contacts}}
        doc = {"width": 1280, "height": 720, "fps": 60, "frames": 130, "actors": [actor]}
        drawn = quick_tracks(correct_plan(doc)[0])
        self.assertGreater(np.ptp(drawn["x.head"][:, 1]), 0.5)
        camera = plan_camera(doc)
        self.assertLess(overshoot(body_points(drawn, 12, actors=doc["actors"])[0], camera).max(), 1e-6)
        self.assertEqual(quick_tracks(doc).keys(), drawn.keys())
        plain = {**doc, "actors": [{k: v for k, v in actor.items() if k != "dynamics"}]}
        for name, value in quick_tracks(plain).items():  # Without the block nothing changes.
            part = name.split(".")[1]
            np.testing.assert_array_equal(value, [pose(s, 1)[0][part] for s in controls(keys, 130)])

    def test_command(self):
        parser = argparse.ArgumentParser()
        add_parser(parser.add_subparsers(required=True))
        with tempfile.TemporaryDirectory() as temp:
            files = ("scene.json", "out/camera.json", "body.npz")
            plan, output, tracks = (Path(temp) / name for name in files)
            plan.write_text(json.dumps(self.doc), encoding="utf8")
            np.savez_compressed(tracks, fps=60, **self.tracks)
            for extra in ([], ["--tracks", str(tracks)]):
                args = parser.parse_args(["camera", str(plan), "-o", str(output), *extra])
                with open(Path(temp) / "log", "w", encoding="utf8") as log:
                    old, sys.stdout = sys.stdout, log
                    try:
                        args.func(args)
                    finally:
                        sys.stdout = old
                result = json.loads(output.read_text(encoding="utf8"))
                self.assertEqual(len(result["origin"]), 181)
                self.assertEqual(len(result["pixels_per_metre"]), 181)
                self.assertEqual(result["report"]["violations"], 0)
            before = plan.read_bytes()
            with self.assertRaisesRegex(ValueError, "distinct"):
                args = parser.parse_args(["camera", str(plan), "-o", str(plan)])
                args.func(args)
            self.assertEqual(plan.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
