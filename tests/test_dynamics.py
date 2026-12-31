"""Physical checks on corrected body motion, measured with nb3_body.pose rather than the solver."""

import argparse
import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nb3_dynamics as dynamics
import nb3_mass as mass
from nb3_body import bake, controls, pose
from nb3_chain import SECOND, THIRD, Nodes, minimise, stencil

FPS, G, SOLE = 60, 9.81, 0.075


def feet(x, y=SOLE):
    return {"ankle_l": [x + 0.05, y, 0.12], "ankle_r": [x - 0.05, y, -0.12]}


def arms(upper, lower):
    return {"arm_l": [upper, lower, 0, 0], "arm_r": [upper, lower, 0, 0]}


def hop(up=26, down=50, height=1.12, x=0.0, floor=0.0):
    """Stand, crouch, jump from `up` to `down`, absorb, stand. `x`, `floor`: where it lands."""
    top = (up + down) // 2
    return down + 45, [
        {"f": 0, "root": [0, 0.86, 0], **feet(0), **arms(-82, -62)},
        {"f": 16, "root": [-0.03, 0.62, 0], "lean": 30, **arms(-140, -130)},
        {"f": up, "root": [0, 0.85, 0], "lean": 8, **feet(0), "foot_l": 0, "foot_r": 0},
        {"f": top, "root": [x / 2, height, 0], **arms(70, 80), **feet(x / 2, height - 0.72), "foot_l": -40, "foot_r": -40},
        {"f": down, "root": [x, 0.82 + floor, 0], **feet(x, SOLE + floor), "foot_l": 0, "foot_r": 0},
        {"f": down + 10, "root": [x - 0.02, 0.64 + floor, 0], "lean": 28, **arms(-60, -20)},
        {"f": down + 34, "root": [x, 0.86 + floor, 0], "lean": 4, **arms(-82, -62)},
    ]


def backflip(up=24, down=66):
    """A tucked back flip with authored leg angles instead of ankle targets."""
    top = (up + down) // 2
    rows = [
        (0, [0, 0.89, 0], 0, 4, (-85, -70), (-86, -94)),
        (14, [-0.05, 0.63, 0], 0, 35, (-140, -130), (-35, -130)),
        (up, [0, 0.89, 0], 0, 0, (80, 85), (-88, -92)),
        (top, [-0.2, 1.45, 0], None, 35, (-30, -90), (35, -110)),
        (down, [-0.4, 0.83, 0], 360, 10, (-40, -20), (-70, -100)),
        (down + 10, [-0.4, 0.65, 0], 360, 35, (-40, -20), (-35, -130)),
        (down + 40, [-0.4, 0.89, 0], 360, 4, (-85, -70), (-86, -94)),
    ]
    keys = []
    for f, root, roll, lean, arm, leg in rows:
        key = {"f": f, "root": root, "lean": lean, **arms(*arm)}
        key.update({"leg_" + s: [*leg, 0, 0] for s in "lr"})
        if roll is not None:
            key["roll"] = roll
        keys.append(key)
    contacts = [{"foot": s, "from": a, "to": b} for s in "lr" for a, b in ((0, up), (down, down + 45))]
    return down + 46, keys, contacts


def path(frames, steps, speed, heights, lift, lean):
    """Travel along +X over a list of (foot, first, last) steps."""
    keys = {}

    def put(f, **channels):
        if 0 <= f < frames:
            keys.setdefault(f, {"f": f}).update(channels)

    for i, (side, a, b) in enumerate(steps):
        z, x = (0.09 if side == "l" else -0.09), speed * (a + b) / 2
        for f in (max(a, 0), b):
            put(f, **{"ankle_" + side: [x, SOLE, z]})
        later = [s for s in steps[i + 1 :] if s[0] == side]
        end = (speed * (later[0][1] + later[0][2]) / 2, later[0][1]) if later else (x + 1.2, b + 24)
        put((b + end[1]) // 2, **{"ankle_" + side: [(x + end[0]) / 2, SOLE + lift, z]})
        swing = 1 if side == "l" else -1
        put((a + b) // 2, arm_l=[-90 - 30 * swing, -50 - 30 * swing, 0, 0], arm_r=[-90 + 30 * swing, -50 + 30 * swing, 0, 0])
    for f, y in heights:
        put(f, root=[speed * f, y, 0], lean=lean)
    return frames, [keys[f] for f in sorted(keys)]


def running_jump():
    steps = [("r", 0, 10), ("l", 18, 28), ("r", 36, 47), ("l", 78, 90), ("r", 98, 109), ("l", 117, 128)]
    heights = [(0, 0.84), (5, 0.80), (14, 0.86), (23, 0.79), (32, 0.86), (41, 0.76), (62, 1.15), (84, 0.74),
               (94, 0.84), (103, 0.79), (113, 0.85), (122, 0.79), (128, 0.82)]
    frames, keys = path(129, steps, 5 / 60, heights, 0.35, 12)
    keys[0]["ankle_l"] = [-0.3, 0.4, 0.09]
    return frames, keys, steps


def walk():
    steps = [("lr"[s % 2], 30 * s - 5, 30 * s + 35) for s in range(-1, 8)]
    return path(211, steps, 0.68 / 30, [(f, 0.84) for f in range(0, 211, 30)], 0.09, 4)


class DynamicsTest(unittest.TestCase):
    def play(self, frames, keys, spec=None, floor=None, **actor):
        """Correct a clip and pose every frame with the strict solver."""
        actor = {"id": "a", "keys": keys, "dynamics": spec or {}, **actor}
        samples, report = dynamics.perform(actor, frames, FPS)
        rigs = [pose(s, actor.get("scale", 1), True, floor)[0] for s in samples]
        return samples, report, {name: np.array([r[name] for r in rigs]) for name in rigs[0]}

    def check(self, report, joints, tolerance=0.5):
        """Gravity in flight, planted feet, and a ground that only pushes, from posed joints."""
        body = mass.centre(joints)
        acc = np.zeros_like(body)
        acc[1:-1] = np.diff(body, 2, axis=0) * FPS**2
        for flight in report["flights"]:
            inner = acc[flight["from"] + 1 : flight["to"]] + [0, G * flight["gravity"], 0]
            self.assertLess(np.linalg.norm(inner, axis=1).max(), tolerance)
        stand = np.zeros(len(body), bool)
        for c in report["contacts"]:
            planted = joints["ankle_" + c["foot"]][c["from"] : c["to"] + 1]
            self.assertLess(np.ptp(planted, axis=0).max(), 1e-3)
            stand[c["from"] : c["to"] + 1] = True
        stand[[0, -1]] = False
        force = acc[stand] / G + [0, 1, 0]
        self.assertGreater(force[:, 1].min(), -0.05)
        self.assertLess(force[:, 1].max(), 5.05)
        self.assertLess((np.linalg.norm(force[:, [0, 2]], axis=1) - 0.9 * force[:, 1]).max(), 0.05)
        self.assertLess(report["after"]["off_balance_m"], 0.03)
        self.assertEqual(report["conflicts"], [])
        return acc

    def test_batch_kinematics_match_the_rig(self):
        self.assertAlmostEqual(sum(mass.JOINT_MASS.values()), 1.0)
        self.assertAlmostEqual(mass.POINT_MASS.sum(), 1.0)
        rng = np.random.default_rng(4)
        for targets in (False, True):
            keys = []
            for f in (0, 9, 20, 34):
                key = {"f": f, "root": [float(v) for v in rng.normal(size=3) * 0.2 + [0, 1, 0]]}
                key.update({n: float(rng.uniform(-90, 200)) for n in ("yaw", "roll", "twist", "lean", "nod", "foot_l")})
                for s in "lr":
                    key["arm_" + s] = [float(v) for v in rng.uniform(-90, 90, 4)]
                    key["leg_" + s] = [float(v) for v in rng.uniform([-110, -170, -20, -20], [20, -70, 20, 20])]
                if targets:
                    key["ankle_l"] = [key["root"][0] + 0.2, key["root"][1] - 0.7, 0.1]
                    key["wrist_r"] = [key["root"][0] + 0.2, key["root"][1] + 0.4, -0.2]
                keys.append(key)
            samples = controls(keys, 35)
            q = mass.stack(samples)
            rig = mass.Rig(q, 1.3)
            found = rig.joints(q, q["root"], rig.authored_ankles())
            rigs = [pose(s, 1.3, strict=False)[0] for s in samples]
            for name in found:  # Legs written as angles must keep their authored knees too.
                np.testing.assert_allclose(found[name], [r[name] for r in rigs], atol=1e-9)

    def test_chain_solver_against_dense_algebra_and_limits(self):
        n = 47
        goal = np.cumsum(np.random.default_rng(2).normal(size=(n, 2)), axis=0) * 0.1
        fixed = np.arange(n) == 30
        k = np.arange(1, 9) / 9
        arch = (k * (1 - k))[:, None] * [0.0, 1.0]
        nodes = Nodes(n, 2, fixed, goal, [(10, 19, k, arch)])
        ones = np.ones((n, 2))
        costs = [(stencil(n, 2, {0: 1.0}), goal, ones), (stencil(n, 2, THIRD), 0 * ones, 40 * ones)]
        found, _ = minimise(nodes, costs)
        spread = np.stack([nodes.expand(row.reshape(-1, 1).repeat(2, 1))[:, 0] for row in np.eye(nodes.count)], 1)
        spread -= nodes.offset[:, :1]
        third = np.diff(np.eye(n), 3, axis=0)
        left = np.vstack([spread, np.sqrt(40) * third @ spread])
        for axis in range(2):
            right = np.r_[goal[:, axis] - nodes.offset[:, axis], -np.sqrt(40) * third @ nodes.offset[:, axis]]
            dense = spread @ np.linalg.lstsq(left, right, rcond=None)[0] + nodes.offset[:, axis]
            np.testing.assert_allclose(found[:, axis], dense, atol=1e-9)
        np.testing.assert_allclose(found[11:19] - (1 - k[:, None]) * found[10] - k[:, None] * found[19], arch, atol=1e-12)
        # Bounded second differences, then a contradiction, which must report its excess.
        rows = np.concatenate([stencil(n, 2, SECOND), -stencil(n, 2, SECOND)], axis=1)
        free = Nodes(n, 2)
        bounded, excess = minimise(free, costs, (rows, np.full((n, 4), 0.01), np.full((n, 4), 50.0)))
        self.assertLess(excess.max(), 1e-6)
        self.assertLess(abs(np.diff(bounded, 2, axis=0)).max(), 0.01 + 1e-6)

        def value(p):
            return 0.5 * ((p - goal) ** 2).sum() + 20 * (np.diff(p, 3, axis=0) ** 2).sum() + 50 * np.maximum(
                0, abs(np.diff(p, 2, axis=0)) - 0.01).sum()
        rng = np.random.default_rng(3)
        for size in (1e-2, 1e-3, 1e-4):
            for _ in range(40):
                self.assertGreater(value(bounded + size * rng.normal(size=(n, 2))), value(bounded) - 1e-6)
        _, excess = minimise(free, costs, (rows, np.full((n, 4), -0.02), np.full((n, 4), 50.0)))
        self.assertGreater(excess.max(), 0.01)

    def test_fencer(self):
        plan = json.loads((ROOT / "examples/body.json").read_text())
        actor = plan["actors"][0]
        frames, before = plan["frames"], controls(actor["keys"], plan["frames"])
        self.assertIsNone(dynamics.perform(actor, frames, FPS)[1])
        _, report, joints = self.play(frames, actor["keys"], floor=0.0)
        acc = self.check(report, joints)
        self.assertGreater(report["before"]["flight_error_m_s2"], 30)
        (flight,) = report["flights"]
        self.assertTrue(41 - 4 <= flight["from"] <= 41 + 4 and 61 <= flight["to"] <= 66)
        self.assertLess(acc[flight["from"] + 1 : flight["to"], 1].max(), -9.8)
        moved = np.linalg.norm(joints["pelvis"] - [s["root"] for s in before], axis=1)
        self.assertLess(moved.mean(), 0.04)
        self.assertLess(moved.max(), 0.2)
        self.assertLess(moved[100:].max(), 0.05)

    def test_hop_gravity_and_landing_on_a_box(self):
        frames, keys = hop()
        _, report, joints = self.play(frames, keys)
        self.check(report, joints)
        self.assertTrue(report["contacts_inferred"])
        at = (report["flights"][0]["from"] + report["flights"][0]["to"]) // 2
        _, light, joints = self.play(frames, keys, {"flights": [{"at": at, "gravity": 0.4}]})
        self.check(light, joints)
        self.assertLess(light["flights"][0]["rise_m"], 0.6 * report["flights"][0]["rise_m"])
        frames, keys = hop(26, 52, 1.35, 0.6, 0.4)
        contacts = [{"foot": s, "from": a, "to": b} for s in "lr" for a, b in ((0, 26), (52, frames - 1))]
        _, report, joints = self.play(frames, keys, {"contacts": contacts})
        self.check(report, joints)
        self.assertAlmostEqual(joints["ankle_l"][-1, 1], SOLE + 0.4, places=6)

    def test_heading_does_not_matter_and_scale_does(self):
        frames, keys = hop()
        turned = copy.deepcopy(keys)
        for key in turned:
            for name in ("root", "ankle_l", "ankle_r"):
                if name in key:
                    key[name] = [-key[name][0], key[name][1], -key[name][2]]
        turned[0]["yaw"] = 180
        a, b = (self.play(frames, k)[2]["pelvis"] for k in (keys, turned))
        np.testing.assert_allclose(a, b * [-1, 1, -1], atol=1e-6)
        for key in keys:
            for name in ("root", "ankle_l", "ankle_r"):
                if name in key:
                    key[name] = [1.6 * v for v in key[name]]
        _, report, joints = self.play(frames, keys, scale=1.6)
        self.check(report, joints)

    def test_running_jump_infers_its_steps(self):
        frames, keys, steps = running_jump()
        _, report, joints = self.play(frames, keys)
        self.check(report, joints)
        found = sorted((c["from"], c["to"], c["foot"]) for c in report["contacts"])
        self.assertEqual([f[2] for f in found], [s[0] for s in steps])
        for (a, b, _), (_, c, d) in zip(found, steps):
            self.assertLessEqual(max(abs(a - c), abs(b - d)), 2)
        self.assertEqual(len(report["flights"]), 5)

    def test_walk_keeps_a_foot_down(self):
        frames, keys = walk()
        _, report, joints = self.play(frames, keys)
        acc = self.check(report, joints)
        self.assertEqual(report["flights"], [])
        self.assertLess(acc[40:-40, 1].max(), 0.8 * G)
        self.assertLess(report["pelvis_moved"]["max_m"], 0.1)

    def test_backflip_keeps_angular_momentum(self):
        frames, keys, contacts = backflip()
        samples, report, joints = self.play(frames, keys, {"contacts": contacts})
        self.check(report, joints)
        (flight,) = report["flights"]
        a, b = flight["from"], flight["to"]
        # Momentum of the posed point masses about their centre, from finite differences.
        points = mass.masses(joints)[a : b + 1]
        points = points - np.einsum("p,tpd->td", mass.POINT_MASS, points)[:, None]
        middle, step = (points[1:] + points[:-1]) / 2, np.diff(points, axis=0) * FPS
        spin = np.einsum("p,tp->t", mass.POINT_MASS, middle[..., 0] * step[..., 1] - middle[..., 1] * step[..., 0])
        self.assertLess(np.ptp(spin) / spin.mean(), 0.05)
        self.assertGreater(flight["spin"]["authored_momentum_spread"], 0.5)
        rate = np.diff([s["roll"] for s in samples])
        size = np.linalg.norm(points, axis=2).mean(axis=1)
        self.assertGreater(rate[a : b][np.argmin(size[:-1])], 1.3 * rate[a + 1])
        self.assertAlmostEqual(samples[-1]["roll"], 360, places=6)
        for c in contacts:  # Soles stay flat while the body starts and stops turning.
            toe = joints["toe_" + c["foot"]][c["from"] : c["to"] + 1]
            self.assertLess(np.ptp(toe, axis=0).max(), 1e-3)
        still, report, _ = self.play(frames, keys, {"contacts": contacts, "spin": False})
        self.assertEqual([s["roll"] for s in still], [s["roll"] for s in controls(keys, frames)])
        self.assertNotIn("spin", report["flights"][0])

    def test_impossible_requests_say_what_to_change(self):
        frames, keys = hop(26, 120, 1.6)
        actor = {"id": "a", "keys": keys, "dynamics": {}}
        with self.assertRaisesRegex(ValueError, r"must rise .* m .*Shorten it to \d+ frames, set its gravity to 0\.\d+"):
            dynamics.perform(actor, frames, FPS)
        _, report = dynamics.perform({**actor, "allow_miss": True}, frames, FPS)
        self.assertIn("Shorten", report["conflicts"][0])
        frames, keys = hop(26, 50, 1.12, 5.0)
        contacts = [{"foot": s, "from": a, "to": b} for s in "lr" for a, b in ((0, 26), (50, frames - 1))]
        with self.assertRaisesRegex(ValueError, "(grip|reach|push|pull)"):
            dynamics.perform({"keys": keys, "dynamics": {"contacts": contacts}}, frames, FPS)
        # A hand held high in the world cannot follow a body that physics keeps lower.
        frames, keys = hop()
        for key in keys:
            key["lean"], key["wrist_l"] = 0, [key["root"][0], key["root"][1] + 1.06, 0.2]
        self.assertEqual(len([pose(s) for s in controls(keys, frames)]), frames)
        with self.assertRaisesRegex(ValueError, "wrist_l .* cm out of reach"):
            dynamics.perform({"keys": keys, "dynamics": {}}, frames, FPS)

    def test_untouched_repeatable_and_ready_to_bake(self):
        frames, keys = hop()
        plain, report = dynamics.perform({"keys": keys}, frames, FPS)
        self.assertIsNone(report)
        for a, b in zip(plain, controls(keys, frames)):
            self.assertEqual(list(a), list(b))
            for name in a:
                np.testing.assert_array_equal(a[name], b[name])
        one, two = (self.play(frames, keys)[0] for _ in range(2))
        for a, b, before in zip(one, two, plain):
            for name in a:
                np.testing.assert_array_equal(a[name], b[name])
            for name in ("lean", "twist", "nod", "arm_l", "arm_r", "yaw", "roll", "wind", "blade"):
                np.testing.assert_array_equal(a[name], before[name])
        self.assertEqual(len(list(bake(one[:20], FPS, [{"type": "scarf"}]))), 20)

    def test_clips_cut_in_the_air_and_bad_input(self):
        for frames, keys in [
            (39, hop()[1][:4]),
            (30, [{"f": 0, "root": [0, 2, 0]}, {"f": 29, "root": [1, 2.2, 0]}]),
            (4, [{"f": 0}]),
        ]:
            _, report, joints = self.play(frames, keys)
            self.assertLess(report["after"]["flight_error_m_s2"], 0.01)
        frames, keys = hop()
        step = {"foot": "l", "from": 0, "to": 20}
        for spec, words in [
            ([], "takes contacts"), ({"jump": 1}, "takes contacts"), ({"gravity": 0}, "gravity must be positive"),
            ({"max_force": 0.5}, "max_force"), ({"spin": 1}, "spin"), ({"contacts": 3}, "list"),
            ({"contacts": [{"foot": "l", "from": 0}]}, "contact takes"), ({"contacts": [{**step, "foot": "x"}]}, "l or r"),
            ({"contacts": [{**step, "to": 500}]}, "outside"), ({"contacts": [step, {**step, "from": 21, "to": 30}]}, "between"),
            ({"flights": [{"at": 3, "gravity": 0.5}]}, "no flight contains frame 3"), ({"flights": [3]}, "list of at"),
        ]:
            with self.assertRaisesRegex(ValueError, words):
                dynamics.perform({"keys": keys, "dynamics": spec}, frames, FPS)
        with self.assertRaisesRegex(ValueError, "four frames"):
            dynamics.correct(controls([{"f": 0}], 3), FPS, {})

    def test_a_raised_floor_is_not_a_leap(self):
        for lift in (0.2, 0.3, 1.0):
            still = [{"f": 0, "root": [0, 0.85 + lift, 0], "ankle_l": [0.2, 0.075 + lift, 0.1], "ankle_r": [-0.2, 0.075 + lift, -0.1]}]
            for frames in (200, 300, 600):
                actor = {"keys": still, "dynamics": {}}
                with self.assertRaisesRegex(ValueError, "no foot on the ground.*contacts.*ground"):
                    dynamics.perform(actor, frames, FPS)
                samples, report = dynamics.perform({**actor, "allow_miss": True}, frames, FPS)
                self.assertTrue(report["conflicts"])
                self.assertLess(max(abs(s["root"][1] - 0.85 - lift) for s in samples), 0.01)  # Stays as drawn.
            for fix in ({"physics": {"ground": lift}}, {"dynamics": {"contacts": [{"foot": s, "from": 0, "to": 299} for s in "lr"]}}):
                samples, report = dynamics.perform({**actor, **fix}, 300, FPS)
                self.assertEqual((report["conflicts"], report["flights"]), ([], []))
                self.assertLess(report["pelvis_moved"]["max_m"], 0.02)
            for frames in (300, 1200):  # The advice for somebody who hovers has to work when it is followed.
                try:
                    dynamics.perform(actor, frames, FPS)
                except ValueError as err:
                    gravity = float(str(err).rsplit(" ", 1)[1].rstrip("."))
                hover = {**actor, "dynamics": {"flights": [{"at": 100, "gravity": gravity}]}}
                _, report = dynamics.perform(hover, frames, FPS)
                self.assertEqual(report["conflicts"], [])
                self.assertLess(report["pelvis_moved"]["max_m"], 0.15)
        # A platform that is climbed at the end, with nobody told about it.
        climb = [{"f": 0, "root": [0, 0.85, 0], **feet(0)}, {"f": 40, "root": [0, 0.85, 0], **feet(0)},
                 {"f": 60, "root": [0.4, 1.15, 0], **feet(0.4, 0.375)}]
        with self.assertRaisesRegex(ValueError, "contacts"):
            dynamics.perform({"keys": climb, "dynamics": {}}, 110, FPS)
        # In the air from the first frame to the last, on purpose.
        fall = [{"f": 0, "root": [0, 9, 0]}, {"f": 15, "root": [0, 9 - 0.5 * G / 16, 0]}, {"f": 30, "root": [0, 9 - 0.5 * G / 4, 0]},
                {"f": 60, "root": [0, 9 - 0.5 * G, 0]}]
        for keys, frames in ((fall, 61), ([{"f": 0, "root": [0, 2, 0]}, {"f": 29, "root": [1, 2.2, 0]}], 30)):
            self.assertEqual(dynamics.perform({"keys": keys, "dynamics": {}}, frames, FPS)[1]["conflicts"], [])

    def test_turns_settle_or_say_that_they_did_not(self):
        import nb3_flight

        def turning(channel, degrees, fps, up, air):
            """A standing jump with a tuck and a full or half turn."""
            down, size = up + air, {"l": 0.1, "r": -0.1}
            stand = {"root": [0, 0.85, 0], **{f"ankle_{s}": [2 * z, 0.075, z] for s, z in size.items()}}
            top = {"root": [0, 0.85 + G * (air / fps) ** 2 / 8, 0], "lean": 50}
            top.update({f"ankle_{s}": [z, top["root"][1] - 0.4, z] for s, z in size.items()})
            keys = [{"f": 0, **stand, channel: 0}, {"f": up, **stand, channel: 0}, {"f": up + air // 2, **top}, {"f": down, **stand, channel: degrees}]
            contacts = [{"foot": s, "from": a, "to": b} for s in "lr" for a, b in ((0, up), (down, down + up))]
            return {"keys": keys, "dynamics": {"contacts": contacts}, "allow_miss": True}, down + up + 1, fps

        for args in (("roll", -360, 60, 40, 36), ("roll", 360, 60, 45, 34), ("yaw", 180, 12, 10, 6), ("yaw", -180, 25, 20, 13)):
            _, report = dynamics.perform(*turning(*args))
            spread = max(f["spin"]["momentum_spread"] for f in report["flights"])
            if spread > 0.1 or report["rounds"] >= nb3_flight.ROUNDS:
                self.assertTrue([n for n in report["notes"] if "momentum" in n or "settle" in n], (args, spread))
            else:
                self.assertLess(spread, 0.1)
        limit = nb3_flight.ROUNDS
        nb3_flight.ROUNDS = 2
        try:
            _, report = dynamics.perform(*turning("roll", -360, 60, 40, 36))
        finally:
            nb3_flight.ROUNDS = limit
        self.assertRegex(" ".join(report["notes"]), "did not settle")

    def test_command_writes_a_plan_the_body_command_renders(self):
        frames, keys = hop()
        plan = {"width": 96, "height": 64, "frames": frames, "actors": [
            {"id": "jumper", "keys": keys, "dynamics": {}},
            {"id": "other", "keys": [{"f": 0, "root": [1, 0.9, 0]}]},
        ]}
        parser = argparse.ArgumentParser()
        dynamics.add_parser(parser.add_subparsers())

        def run(*args):
            args = parser.parse_args(["dynamics", *map(str, args)])
            with redirect_stdout(io.StringIO()) as out:
                args.func(args)
            return json.loads(out.getvalue())

        with tempfile.TemporaryDirectory() as folder:
            source, fixed, notes = (Path(folder) / n for n in ("plan.json", "out/fixed.json", "out/report.json"))
            source.write_text(json.dumps(plan))
            shown = run(source, "-o", fixed, "--report", notes)
            self.assertEqual(shown, json.loads(notes.read_text()))
            self.assertEqual(list(shown), ["jumper"])
            result = json.loads(fixed.read_text())
            self.assertEqual(result["actors"][1], plan["actors"][1])
            self.assertNotIn("dynamics", result["actors"][0])
            # The keys on every frame reproduce the corrected samples to rounding.
            samples = dynamics.perform(plan["actors"][0], frames, FPS)[0]
            for a, b in zip(samples, controls(result["actors"][0]["keys"], frames)):
                for name in a:
                    np.testing.assert_allclose(a[name], b[name], atol=1e-9)
            movie = Path(folder) / "movie.mp4"
            subprocess.run([sys.executable, str(ROOT / "scripts/nb3_video.py"), "body", str(fixed), "-o", str(movie)],
                           check=True, capture_output=True)
            self.assertGreater(movie.stat().st_size, 0)
            for bad in ([source, "-o", source], [source, "-o", fixed, "--report", fixed]):
                with self.assertRaisesRegex(SystemExit, "distinct"):
                    run(*bad)
            self.assertEqual(json.loads(source.read_text()), plan)
            del plan["actors"][0]["dynamics"]
            source.write_text(json.dumps(plan))
            with self.assertRaisesRegex(SystemExit, "dynamics"):
                run(source)

    def test_assets_stay_reachable_from_another_folder(self):
        frames, keys = hop()
        art = {"head": "art/face.png", "drawings": "art/poses.json"}
        plan = {"width": 96, "height": 64, "frames": frames, "plate": "art/plate.png",
                "actors": [{"id": "a", "keys": keys, "dynamics": {}, **art}]}
        parser = argparse.ArgumentParser()
        dynamics.add_parser(parser.add_subparsers())
        with tempfile.TemporaryDirectory() as folder:
            source, fixed = Path(folder) / "plan.json", Path(folder) / "deep/er/fixed.json"
            source.write_text(json.dumps(plan))
            args = parser.parse_args(["dynamics", str(source), "-o", str(fixed)])
            with redirect_stdout(io.StringIO()):
                args.func(args)
            result = json.loads(fixed.read_text())
            for owner, name in ((result, "plate"), (result["actors"][0], "head"), (result["actors"][0], "drawings")):
                there = (fixed.parent / owner[name]).resolve()
                self.assertEqual(there.parent, (Path(folder) / "art").resolve(), name)


if __name__ == "__main__":
    unittest.main()
