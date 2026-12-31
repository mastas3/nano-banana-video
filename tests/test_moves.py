"""Checks on sequences of moves, measured with nb3_body.pose rather than with the planner's own numbers."""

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
import nb3_moves as moves
from nb3_body import controls, pose
from nb3_clip import CHANNELS, Move, body_keys, figure
from nb3_duel import between
from nb3_joins import CLEAN, Library

LIBRARY = moves.load_library()
TINY = {"frames": 40, "keys": [{"f": 0, "root": [0, 0.8, 0], "ankle_l": [0.3, 0.075, 0.1], "ankle_r": [-0.3, 0.075, -0.1]}],
        "contacts": [{"foot": s, "from": 0, "to": 39} for s in "lr"]}


def solo(entries, **more):
    return {"actors": [{"id": "a", "sword": True, "moves": entries, **more.pop("actor", {})}], **more}


def expand(doc, library=LIBRARY):
    return moves.expand(doc, library=library)


def rig(actor, frames):
    """Joints of every frame from the strict solver, which raises when a limb cannot reach."""
    rigs = [pose(s, actor.get("scale", 1), True)[0] for s in controls(actor["keys"], frames)]
    return {name: np.array([r[name] for r in rigs]) for name in rigs[0]}


def row(report, name, actor="a"):
    return next(m for m in report["actors"][actor]["moves"] if m["name"] == name)


class MovesTest(unittest.TestCase):
    def feet(self, report, joints, actor="a", limit=1e-3):
        """Every footprint is one point, and the body is never left without a reason to stand."""
        rows = report["actors"][actor]["dynamics"]["contacts"]
        for c in rows:
            planted = joints["ankle_" + c["foot"]][c["from"] : c["to"] + 1]
            self.assertLess(np.ptp(planted, axis=0).max(), limit)
        return rows

    def test_every_shipped_move_is_physical_both_ways_round(self):
        self.assertGreaterEqual(len(LIBRARY.moves), 14)
        for move in LIBRARY.moves.values():
            for one in (move, move.flip()):
                n = one.last + 1
                q = one.motion(np.arange(n))
                contacts = [{"foot": f, "from": max(0, a), "to": min(n - 1, b), "at": list(at)} for f, a, b, at in one.steps(0, n - 1)]
                actor = {"id": "a", "keys": body_keys(q), "dynamics": {"contacts": contacts}}
                samples, report = dynamics.perform(actor, n, move.fps)
                self.assertEqual(report["conflicts"], [], one.label)
                self.assertLess(report["pelvis_moved"]["max_m"], 0.15, one.label)
                self.assertLess(report["after"]["off_balance_m"], 0.1, one.label)
                self.assertLess(report["after"]["planted_slip_m"], 1e-6, one.label)
                for s in samples:
                    pose(s, 1.0, True)

    def test_mirror_swaps_sides_and_keeps_the_sword_hand(self):
        flip = np.array([1, 1, -1])
        for name in ("run", "slash", "turn"):
            move = LIBRARY.moves[name]
            t = np.linspace(0, move.last, 23)
            here, there = figure(move.motion(t)), figure(move.flip().motion(t))
            for joint in ("pelvis", "chest", "head", "hip_l", "knee_l", "ankle_r", "toe_l", "shoulder_r"):
                other = joint[:-1] + {"l": "r", "r": "l"}[joint[-1]] if joint[-2:] in ("_l", "_r") else joint
                np.testing.assert_allclose(there[other], here[joint] * flip, atol=1e-9)
            for side in "lr":  # A swapped arm copies its partner, a sword arm copies itself about its shoulder.
                source = {"l": "r", "r": "l"}[side] if move.swap else side
                arm = here["wrist_" + source] - here["shoulder_" + source]
                np.testing.assert_allclose(there["wrist_" + side] - there["shoulder_" + side], arm * flip, atol=1e-9)
            if not move.swap:
                np.testing.assert_allclose(there["sword"] - there["wrist_l"], (here["sword"] - here["wrist_l"]) * flip, atol=1e-9)
            twice = move.flip().flip().motion(t)
            for channel in CHANNELS:
                np.testing.assert_array_equal(twice[channel], move.motion(t)[channel])
        self.assertEqual((LIBRARY.moves["pass"].flip().entry, LIBRARY.moves["pass"].flip().exit), ("guard-r", "guard-l"))

    def test_clips_follow_the_same_curves_as_body_keys(self):
        for name in ("slash", "knee"):
            data = json.loads((moves.SHIPPED / f"{name}.json").read_text())
            samples, q = controls(data["keys"], data["frames"]), LIBRARY.moves[name].motion(np.arange(data["frames"]))
            for channel in CHANNELS:
                np.testing.assert_allclose(q[channel], [s[channel] for s in samples], atol=1e-12)

    def test_cycles_have_no_seam(self):
        for name in ("guard", "walk", "run"):
            move = LIBRARY.moves[name]
            q = move.motion(np.arange(-3, 2 * move.last + 3))
            joints = figure(q)
            for joint in ("pelvis", "wrist_l", "ankle_l", "head"):
                path = joints[joint]
                np.testing.assert_allclose(path[move.last :] - path[: -move.last], np.tile(move.travel, (len(path) - move.last, 1)), atol=1e-9)
                jump = np.linalg.norm(np.diff(path, 2, axis=0), axis=1)
                self.assertLessEqual(jump[: 6].max(), jump.max() + 1e-12)
                self.assertLess(jump[:6].max(), 0.06)

    def test_a_minute_from_a_short_list(self):
        doc = json.loads((ROOT / "examples/solo.json").read_text())
        plan, report = expand(doc)
        self.assertEqual(plan["frames"], 3600)
        self.assertLess(len(json.dumps(doc)), 2000)
        joints = rig(plan["actors"][0], plan["frames"])
        self.feet(report, joints, "fencer")
        after = report["actors"]["fencer"]["dynamics"]["after"]
        self.assertEqual(report["actors"]["fencer"]["dynamics"]["conflicts"], [])
        self.assertLess(after["flight_error_m_s2"], 0.01)
        self.assertEqual(row(report, "slash#5", "fencer")["marks"]["hit"], 2100)
        self.assertAlmostEqual(joints["sword"][2100, 1], joints["sword"][row(report, "slash", "fencer")["marks"]["hit"], 1], delta=0.1)
        for name, spot in (("walk#2", (1, 1.2)), ("run", (-3, 0))):  # Including the steps that end the gait.
            rows = report["actors"]["fencer"]["moves"]
            k = next(i for i, m in enumerate(rows) if m["name"] == name) + 2
            self.assertLess(np.linalg.norm(joints["pelvis"][rows[k]["from"]][[0, 2]] - spot), 0.06)
        smooth = report["actors"]["fencer"]["smoothness"]["body"]
        self.assertLess(smooth["joins"]["m_s"], 1.1 * smooth["inside"]["m_s"])
        for m in report["actors"]["fencer"]["moves"][1:]:
            self.assertLessEqual(m["join"]["cost"], CLEAN)

    def test_inserted_moves_and_impossible_joins(self):
        plan, report = expand(solo(["knee", "slash", {"move": "slash", "mirror": True}, {"move": "walk", "travel": 2}, "leap", "land"]))
        played = [(m["move"], m["name"]) for m in report["actors"]["a"]["moves"]]
        self.assertIn(("rise", None), played)
        self.assertIn(("pass", None), played)
        self.assertEqual(played[-1], ("land", "land"))
        few = Library([LIBRARY.moves[n] for n in ("guard", "knee", "slash", "walk")])
        with self.assertRaisesRegex(ValueError, "knee cannot run into slash.*Add a move that starts there"):
            expand(solo(["knee", "slash"]), few)
        with self.assertRaisesRegex(ValueError, "slash cannot run into walk.*only guard can be reached.*Add a move between"):
            expand(solo(["slash", "walk"]), few)
        with self.assertRaisesRegex(ValueError, 'turn -?180 degrees.*no turning move with "link"'):
            expand(solo(["slash", {"move": "slash", "heading": 180}]), few)
        with self.assertRaisesRegex(ValueError, "run would end .* beyond its target.*use a walk"):
            expand(solo(["guard", {"move": "run", "travel": 2}, "guard"]))
        _, report = expand(solo([{"move": "leap-back", "mirror": True}, "land"]))  # The landing that fits the jump.
        self.assertEqual(report["actors"]["a"]["moves"][1]["move"], "land-back (mirrored)")
        _, report = expand(solo(["guard", {"move": "run", "speed": 0.7, "travel": 8}, "guard"]))
        self.assertAlmostEqual(report["actors"]["a"]["moves"][1]["speed"], 0.7, delta=0.03)  # Its start is as slow.

    def test_marks_on_exact_frames(self):
        entries = ["guard", {"move": "slash", "at": {"hit": 100}}, "thrust", {"move": "slash", "id": "cut", "at": {"hit": 400}}]
        _, report = expand(solo(entries))
        self.assertEqual([row(report, n)["marks"]["hit"] for n in ("slash", "cut")], [100, 400])
        self.assertEqual(row(report, "rest")["move"], "guard")  # Somewhere to wait.
        with self.assertRaisesRegex(ValueError, "slash.hit cannot land on frame 10: .* until frame 2"):
            expand(solo([{"move": "slash", "at": {"hit": 10}}]))
        _, report = expand(solo([{"move": "thrust", "speed": 1.7}, {"move": "thrust", "speed": 0.6}, "parry"], fps=48))
        fast, slow = row(report, "thrust"), row(report, "thrust#2")
        self.assertAlmostEqual((slow["to"] - slow["from"]) / (fast["to"] - fast["from"]), 1.7 / 0.6, delta=0.25)

    def test_the_film_rate_does_not_change_the_choices(self):
        entries = ["guard", {"move": "run", "travel": 6}, "slash", {"move": "walk", "travel": 2}, "guard"]
        plans = [expand(solo(entries, fps=fps))[1]["actors"]["a"] for fps in (24, 60)]
        for slow, fast in zip(*(p["moves"] for p in plans)):
            self.assertEqual((slow["move"], slow.get("join")), (fast["move"], fast.get("join")))
        self.assertAlmostEqual(plans[0]["frames"] / 24, plans[1]["frames"] / 60, delta=0.1)

    def test_heading_place_and_size_do_not_change_the_performance(self):
        entries = ["slash", "step-back", {"move": "walk", "travel": 2.5}, "thrust"]
        plain = expand(solo(entries))[0]
        turned = expand(solo(entries, actor={"start": {"at": [3, -2], "heading": 90}}))[0]
        a, b = (rig(p["actors"][0], plain["frames"]) for p in (plain, turned))
        self.assertEqual(plain["frames"], turned["frames"])
        for joint in ("head", "sword", "ankle_l", "toe_r"):  # Local X becomes +Z, local Z becomes -X.
            moved = np.stack([3 - a[joint][:, 2], a[joint][:, 1], a[joint][:, 0] - 2], axis=1)
            np.testing.assert_allclose(b[joint], moved, atol=2e-4)
        big, report = expand(solo(["slash", "guard"], actor={"scale": 1.3}))
        self.feet(report, rig(big["actors"][0], big["frames"]))

    def test_a_foot_that_does_not_fit_steps_instead_of_sliding(self):
        wide = copy.deepcopy(TINY)
        wide["keys"][0]["ankle_l"][0], wide["name"] = 0.52, "wide"
        wide["keys"][0]["root"] = [0.0, 0.74, 0]
        one = Library([Move({**TINY, "name": "narrow"}), Move(wide)])
        plan, report = expand(solo(["narrow", "wide"]), one)
        joints = rig(plan["actors"][0], plan["frames"])
        rows = self.feet(report, joints)
        foot = max("lr", key=lambda s: sum(c["foot"] == s for c in rows))  # The other one is the anchor.
        self.assertEqual(sorted(c["foot"] for c in rows), sorted("lr" + foot))
        rows = [c for c in rows if c["foot"] == foot]
        swing = joints["ankle_" + foot][rows[0]["to"] : rows[1]["from"] + 1]
        self.assertGreater(swing[:, 1].max(), 0.075 + 0.04)
        self.assertAlmostEqual(np.linalg.norm((swing[-1] - swing[0])[[0, 2]]), 0.22, places=3)

    def test_two_blades_meet_after_physics(self):
        doc = {"actors": [
            {"id": "red", "moves": ["guard", "slash", "thrust", "parry", "guard"]},
            {"id": "blue", "moves": ["guard", "parry", "step-back", "parry-low", "advance", "slash", "guard"]},
        ], "meet": [
            {"a": "red.slash.hit", "b": "blue.parry.hit"},
            {"a": "red.thrust.hit", "b": "blue.parry-low.hit", "tolerance": 0.015},
            {"a": "blue.slash.hit", "b": "red.parry.hit"},
        ]}
        plan, report = expand(doc)
        joints = {a["id"]: rig(a, plan["frames"]) for a in plan["actors"]}
        self.assertEqual(len(report["meetings"]["contacts"]), 3)
        for meeting, spec in zip(report["meetings"]["contacts"], doc["meet"]):
            f, ends = meeting["frame"], []
            for side in ("a", "b"):
                actor, name, mark = spec[side].split(".")
                self.assertEqual(row(report, name, actor)["marks"][mark], f)
                ends += [joints[actor][j][f][None] for j in ("wrist_l", "sword")]
            miss = float(np.linalg.norm(between(*ends)[0]))
            self.assertLess(miss, 0.012)
            self.assertAlmostEqual(miss, meeting["miss_m"], places=4)
            self.assertGreaterEqual(meeting["miss_before_physics_m"], 0)
        for actor in ("red", "blue"):
            self.feet(report, joints[actor], actor)
            self.assertEqual(report["actors"][actor]["dynamics"]["conflicts"], [])
        between_them = report["meetings"]["between"]["blue and red"]
        self.assertEqual(between_them["blades_pass_through_on_frames"], [])
        self.assertEqual(report["meetings"]["notes"], [])
        side = joints["blue"]["pelvis"][0] - joints["red"]["pelvis"][0]
        self.assertGreater(side[0], 1.5)  # Placed opposite, facing the first actor.

    def test_the_second_actor_may_strike_first_at_any_film_rate(self):
        for fps, scale in ((24, 1), (30, 1.08), (60, 1)):
            doc = {"fps": fps, "actors": [
                {"id": "red", "moves": ["guard", "parry-low", "parry", "guard"], "start": {"at": [1, 2], "heading": 40}},
                {"id": "blue", "scale": scale, "moves": ["guard", "thrust", "advance", "slash", "step-back", "guard"]},
            ], "meet": [{"a": "blue.thrust.hit", "b": "red.parry-low.hit"}, {"a": "blue.slash.hit", "b": "red.parry.hit"}]}
            plan, report = expand(doc)
            joints = {a["id"]: rig(a, plan["frames"]) for a in plan["actors"]}
            np.testing.assert_allclose(joints["red"]["pelvis"][0][[0, 2]], [1, 2], atol=0.05)  # Stays where the file puts it.
            for meeting in report["meetings"]["contacts"]:
                ends = [joints[a][j][meeting["frame"]][None] for a in ("blue", "red") for j in ("wrist_l", "sword")]
                self.assertLess(float(np.linalg.norm(between(*ends)[0])), 0.012)
            between_them = report["meetings"]["between"]["blue and red"]  # Guards that touch before the first cut count too.
            self.assertEqual(between_them["blades_pass_through_on_frames"], [])

    def test_feet_leave_the_ground_only_in_leaps_and_runs(self):
        """A guard that is left between two film frames of its seam once gave both feet a hop."""
        entries = [
            "guard", "slash", {"move": "guard", "seconds": 0.73}, "step-back", "guard", {"move": "walk", "travel": 2.5}, "guard",
            "leap-back", "land", "guard", "knee", {"move": "run", "travel": 6}, "guard", "thrust",
        ]
        for fps in (24, 25, 30, 60):
            for seed in ({}, {"seed": 1}):
                a = expand(solo(entries, fps=fps, **seed))[1]["actors"]["a"]
                self.assertGreater(len(a["dynamics"]["flights"]), 3)
                for flight in a["dynamics"]["flights"]:
                    middle = (flight["from"] + flight["to"]) / 2
                    owners = {m["move"].split()[0].split("-")[0] for m in a["moves"] if m["from"] <= middle <= m["to"]}
                    self.assertTrue(owners & {"leap", "run", "land"}, (fps, seed, flight["from"], owners))

    def test_toes_stay_above_the_floor(self):
        for name in ("leap-back", "leap", "knee", "slash", "step-back"):
            for scale in (1, 1.4):
                after = ["land"] if name.startswith("leap") else []
                plan, _ = expand(solo(["guard", name, *after, "guard"], actor={"scale": scale}))
                joints = rig(plan["actors"][0], plan["frames"])
                self.assertGreater(min(joints["toe_l"][:, 1].min(), joints["toe_r"][:, 1].min()), -0.01 * scale, name)

    def test_blades_are_checked_against_arms_and_legs(self):
        from nb3_blades import clearance

        class Still:
            def __init__(self, name, blade, frames=5):
                q = controls([{"f": 0}], frames)
                self.joints = {k: np.repeat(v[None], frames, axis=0) for k, v in pose(q[0])[0].items()}
                self.joints.update({k: np.repeat(np.array(v, float)[None], frames, axis=0) for k, v in blade.items()})
                self.actor = {"id": name}

        far = {"wrist_l": [5, 1, 5], "sword": [6, 1, 5]}
        victim = Still("b", far)
        for part, bones in (("left thigh", ("hip_l", "knee_l")), ("right shin", ("knee_r", "ankle_r")),
                            ("right upper arm", ("shoulder_r", "elbow_r")), ("right forearm", ("elbow_r", "wrist_r"))):
            middle = sum(victim.joints[b][0] for b in bones) / 2
            reach = np.array([0, 0, 0.6 if "left" in part else -0.6])  # A stab from the outside.
            row = clearance(Still("a", {"wrist_l": middle + 1.5 * reach, "sword": middle}), victim)["a_blade_to_b_m"]
            self.assertLess(row["least"], 0)
            self.assertEqual(row["part"], part)
        # Every stay inside the body is listed, not only the worst one.
        victim, stabber = Still("b", far, 12), Still("a", {"wrist_l": [-5, 1, 5], "sword": [-6, 1, 5]}, 12)
        for frames, one, two in ((slice(2, 4), "hip_l", "knee_l"), (slice(8, 9), "shoulder_r", "elbow_r")):
            middle = (victim.joints[one][0] + victim.joints[two][0]) / 2
            stabber.joints["sword"][frames] = middle
            stabber.joints["wrist_l"][frames] = middle + [0, 0, 0.9 if two == "knee_l" else -0.9]
        row = clearance(stabber, victim)["a_blade_to_b_m"]
        self.assertEqual([(i["from"], i["to"], i["part"]) for i in row["inside"]], [(2, 3, "left thigh"), (8, 8, "right upper arm")])
        self.assertEqual(row["least"], min(-i["deepest"] for i in row["inside"]))

    def test_meetings_may_be_listed_in_any_order(self):
        actors = [{"id": "red", "moves": ["slash", "thrust"]}, {"id": "blue", "moves": ["parry", "step-back", "step-back", "parry-low"]}]
        rows = [{"a": "red.slash.hit", "b": "blue.parry.hit"}, {"a": "red.thrust.hit", "b": "blue.parry-low.hit"}]
        one, other = (expand({"fps": 30, "actors": actors, "meet": meet}) for meet in (rows, rows[::-1]))
        self.assertEqual(json.dumps(one[0]), json.dumps(other[0]))
        crossed = [{"a": "red.slash.hit", "b": "blue.parry-low.hit"}, {"a": "red.thrust.hit", "b": "blue.parry.hit"}]
        with self.assertRaisesRegex(ValueError, "red plays slash before thrust.*blue plays parry before parry-low"):
            expand({"actors": actors, "meet": crossed})

    def test_a_duel_of_giants(self):
        doc = {"fps": 30, "actors": [
            {"id": "red", "scale": 2, "moves": ["guard", "thrust", "parry", "guard"]},
            {"id": "blue", "scale": 2, "moves": ["parry-low", "advance", "slash", "guard"]},
        ], "meet": [{"a": "red.thrust.hit", "b": "blue.parry-low.hit"}, {"a": "blue.slash.hit", "b": "red.parry.hit"}]}
        _, report = expand(doc)
        contacts = report["meetings"]["contacts"]
        self.assertLess(max(c["miss_m"] for c in contacts), 0.012)
        self.assertGreater(contacts[1]["steps_changed_m"], 0.75)  # More than three steps of a small actor.

    def test_short_lists_name_the_field(self):
        meet = {"a": "red.slash.hit", "b": "blue.parry.hit"}
        pair = {"actors": [{"id": "red", "moves": ["slash"]}, {"id": "blue", "moves": ["parry"]}]}
        for doc, words in [
            (solo(["guard"], actor={"start": {"at": [1]}}), r"start\.at .* got \[1\]"),
            (solo(["guard"], actor={"start": {"at": 3}}), r"start\.at .* got 3"),
            (solo(["guard"], actor={"start": [1, 2]}), "start takes"),
            (solo([{"move": "walk", "to": [1]}]), "to is a world position"),
            ({**pair, "meet": [{**meet, "along": [0.7]}]}, r"along .* got \[0\.7\]"),
            ({**pair, "meet": [{**meet, "along": 0.7}]}, r"along .* got 0\.7"),
        ]:
            with self.assertRaisesRegex(ValueError, words):
                expand(doc)
        for change, words in [
            ({"core": [3]}, r"core .* got \[3\]"), ({"cycle": True, "travel": [1]}, r"travel .* got \[1\]"),
            ({"contacts": [{"foot": "l", "from": 0, "to": 9, "at": [1, 2]}]}, r"contact at .* got \[1, 2\]"),
        ]:
            with self.assertRaisesRegex(ValueError, "move bad: .*" + words):
                Move({**TINY, **change, "name": "bad"})

    def test_meetings_that_cannot_happen(self):
        def pair(red, blue, *meet, **more):
            return {"actors": [{"id": "red", "moves": red, **more}, {"id": "blue", "moves": blue}], "meet": list(meet)}

        first = {"a": "red.slash.hit", "b": "blue.parry.hit"}
        second = {"a": "red.slash#2.hit", "b": "blue.parry#2.hit"}
        far = pair(["slash", "leap-back", "land", "slash"], ["parry", "parry"], first, second)
        turned = pair(["parry-low", "parry"], ["thrust", "slash"], {"a": "blue.thrust.hit", "b": "red.parry-low.hit"},
                      {"a": "blue.slash.hit", "b": "red.parry.hit"}, start={"at": [1, 2], "heading": 40})
        near = pair(["slash", "advance", "advance", "advance", "thrust"], ["parry", "parry-low"], first,
                    {"a": "red.thrust.hit", "b": "blue.parry-low.hit"})
        for doc, words in [
            (turned, "0.4. m closer together.*an advance"),
            (near, r"red.thrust.hit = .* m further apart.*a step-back"),
            (far, r"red.slash#2.hit = blue.parry#2.hit on frame \d+: the actors have to be .* m closer together.*an advance"),
            (pair(["slash"], ["parry"], {"a": "red.slash.hit", "b": "red.slash.hit"}), "same actor"),
            (pair(["slash"], ["parry"], {"a": "red.slash.hit", "b": "green.parry.hit"}), "no actor called 'green'"),
            (pair(["slash"], ["parry"], {"a": "red.slash.end", "b": "blue.parry.hit"}), "slash has no mark 'end'"),
            (pair(["slash"], ["parry"], {"a": "red.cut.hit", "b": "blue.parry.hit"}), "no entry called 'cut'"),
            (pair(["slash"], ["parry"], {"a": "red.slash.hit"}), "a meeting takes"),
            (pair(["leap", "land", "slash"], ["parry"], first, dynamics={"max_force": 1.2}, allow_miss=True), "red cannot take part.*physics"),
        ]:
            with self.assertRaisesRegex(ValueError, words):
                expand(doc)

    def test_a_move_that_breaks_physics_switches_it_off(self):
        hover = {"name": "hover", "frames": 90, "dynamics": False, "contacts": [], "keys": [
            {"f": 0, "root": [0, 1.4, 0], "ankle_l": [0.1, 0.7, 0.1], "ankle_r": [-0.1, 0.6, -0.1]}, {"f": 45, "root": [0, 1.7, 0]}, {"f": 89, "root": [0, 1.4, 0]}]}
        plan, report = expand(solo(["hover"]), Library([Move(hover)]))
        self.assertEqual(report["actors"]["a"]["dynamics"], {"off": "hover has dynamics false"})
        self.assertAlmostEqual(rig(plan["actors"][0], 90)["pelvis"][45, 1], 1.7)
        plan, report = expand(solo(["slash", "walk", "guard"], actor={"dynamics": False}))
        self.assertEqual(report["actors"]["a"]["dynamics"], {"off": "the actor has dynamics false"})
        joints = rig(plan["actors"][0], plan["frames"])  # Strict: every ankle within reach without the solver.
        self.assertLess(np.ptp(joints["ankle_r"][:32], axis=0).max(), 1e-9)

    def test_extract_saves_a_solved_passage(self):
        plan = json.loads((ROOT / "examples/body.json").read_text())
        plan["actors"][0]["dynamics"] = {}
        clip = moves.extract(plan, "fencer", 0, 100, "leap-cut", {"hit": 65}, core=[4, 96])
        self.assertLess(len(json.dumps(clip)), 14000)
        move = Move(json.loads(json.dumps(clip)))
        self.assertEqual((move.frames, move.marks), (101, {"hit": 65}))
        samples = dynamics.perform(plan["actors"][0], plan["frames"], 60)[0]
        truth = [pose(s)[0] for s in samples[:101]]
        found, origin = figure(move.motion(np.arange(101))), samples[0]["root"] * [1, 0, 1]
        for joint in ("head", "wrist_l", "ankle_r", "sword"):
            np.testing.assert_allclose(found[joint], np.array([t[joint] for t in truth]) - origin, atol=0.012)
        self.assertGreaterEqual(len(move.rows), 4)
        library = Library([*LIBRARY.moves.values(), move])
        plan, report = expand(solo(["guard", "leap-cut"]), library)
        self.feet(report, rig(plan["actors"][0], plan["frames"]))
        self.assertEqual(row(report, "leap-cut")["marks"]["hit"] - row(report, "leap-cut")["from"], 65 - round(row(report, "leap-cut")["join"]["enter"]))
        # A plan written with wrist targets and leg angles becomes ankles and arm angles.
        odd = {"frames": 30, "actors": [{"id": "x", "keys": [
            {"f": 0, "root": [2, 0.85, 1], "yaw": 60, "wrist_r": [2.2, 1.1, 1.3]}, {"f": 29, "wrist_r": [2.25, 1.3, 1.35]}]}]}
        move = Move(moves.extract(odd, "x", 0, 29, "odd", tolerance=1e-5))
        want = [pose(s)[0] for s in controls(odd["actors"][0]["keys"], 30)]
        have = figure(move.motion(np.arange(30)))
        for joint in ("wrist_r", "ankle_l", "elbow_r"):
            gap = np.linalg.norm(have[joint] - have["pelvis"], axis=1) - [np.linalg.norm(w[joint] - w["pelvis"]) for w in want]
            self.assertLess(abs(gap).max(), 1e-3)

    def test_same_input_same_output_and_variation_by_seed_only(self):
        entries = ["guard", {"move": "slash", "at": {"hit": 170}}, "parry"]
        one, two = (json.dumps(expand(solo(entries), moves.load_library())[0]) for _ in range(2))
        self.assertEqual(one, two)
        a, b, c = (expand(solo(entries, seed=s)) for s in (7, 7, 8))
        self.assertEqual(json.dumps(a[0]), json.dumps(b[0]))
        self.assertNotEqual(json.dumps(a[0]), json.dumps(c[0]))
        self.assertNotEqual(json.dumps(a[0]["actors"]), json.dumps(json.loads(one)["actors"]))
        self.assertEqual(row(a[1], "slash")["marks"]["hit"], 170)

    def test_bad_input_is_named(self):
        for change, words in [
            ({"foo": 1}, "unknown fields"), ({"cycle": True}, "needs travel"), ({"core": [30, 10]}, "core"),
            ({"marks": {"hit": 60}}, "mark hit on frame 60"), ({"contacts": [{"foot": "x", "from": 0, "to": 3}]}, "contact takes"),
            ({"contacts": [{"foot": "l", "from": 0, "to": 40}]}, "does not fit"), ({"mirror": "no"}, "mirror must be"),
            ({"keys": [{"f": 0, "root": [1, 0.8, 0]}]}, "starts at root x = z = 0"),
        ]:
            with self.assertRaisesRegex(ValueError, "move bad: .*" + words):
                Move({**TINY, **change, "name": "bad"})
        for entry, words in [
            ({"move": "dance"}, "no move called 'dance'"), ({"move": "slash", "pace": 2}, "entry takes move"),
            ({"move": "slash", "speed": 0}, "speed must be positive"), ({"move": "slash", "mirror": 1.5}, "mirror must be"),
            ({"move": "walk", "to": [1, 2], "travel": 2}, "one of to and travel"), ({"move": "slash", "seconds": 2}, "only a cycle"),
            ({"move": "slash", "at": {"end": 90}}, "no mark 'end'"), ({"move": "slash", "to": [4, 0]}, "slash would end 3.56 m away from its target"),
        ]:
            with self.assertRaisesRegex(ValueError, "a: .*" + words):
                expand(solo([entry, "guard"]))

    def test_command(self):
        parser = argparse.ArgumentParser()
        moves.add_parser(parser.add_subparsers())

        def run(*args):
            args = parser.parse_args(["moves", *map(str, args)])
            with redirect_stdout(io.StringIO()) as out:
                args.func(args)
            return out.getvalue()

        self.assertIn("slash", run("list"))
        with tempfile.TemporaryDirectory() as folder:
            source, plan, notes, clip = (Path(folder) / n for n in ("seq.json", "out/plan.json", "out/notes.json", "mine/cut.json"))
            source.write_text(json.dumps(solo(["slash", "parry"], width=96, height=64, pixels_per_metre=20)))
            self.assertIn("slash", run("expand", source, "-o", plan, "--report", notes))
            self.assertEqual(json.loads(notes.read_text())["frames"], json.loads(plan.read_text())["frames"])
            run("extract", plan, "-o", clip, "--actor", "a", "--range", 5, 60, "--name", "cut", "--mark", "hit=31")
            self.assertEqual(json.loads(clip.read_text())["marks"], {"hit": 26})
            source.write_text(json.dumps(solo(["cut", "guard"], library=["mine", str(moves.SHIPPED)], width=96, height=64)))
            run("expand", source, "-o", plan)
            movie = Path(folder) / "movie.mp4"
            subprocess.run([sys.executable, str(ROOT / "scripts/nb3_video.py"), "body", str(plan), "-o", str(movie)], check=True, capture_output=True)
            self.assertGreater(movie.stat().st_size, 0)
            for bad, words in ((["expand", source, "-o", source], "choose another name"), (["expand"], "source"), (["extract", plan, "-o", clip], "--actor")):
                with self.assertRaisesRegex(SystemExit, words):
                    run(*bad)


if __name__ == "__main__":
    unittest.main()
