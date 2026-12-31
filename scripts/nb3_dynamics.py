"""Give a body performance weight: correct jumps, pushes and footing in a body plan.

    samples, report = perform(actor, frames, fps)      # Ready for nb3_body.bake.
    plan, reports = correct_plan(plan)                 # Same scene, physically plausible keys.

See references/dynamics.md. `nb3_flight` holds the solver, `nb3_footing` the contact schedule,
`nb3_mass` the segment masses, `nb3_spin` flips and turns, `nb3_chain` the convex optimiser.
"""

from __future__ import annotations

import copy
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
from nb3_body import controls
from nb3_flight import STRAIGHT, Problem
from nb3_footing import G, LEG, REST, runs
from nb3_mass import ARM, centre
from nb3_motion import integer, number
from nb3_spin import drift

CHANNELS = ("root", "yaw", "roll", "ankle_l", "ankle_r", "leg_l", "leg_r", "foot_l", "foot_r")
PUSH = 0.5  # Share of leg length over which a leg can push off or absorb a landing.
ASTRAY = 0.5  # Metres at unit scale above its drawn path at which a flight without footing is a mistake.
UNEVEN = 0.1  # Spread of angular momentum in a turn that is worth a note.
LOOSE = {"force": 0.05, "pull": 0.05, "grip": 0.05, "reach": 0.002}  # Excess worth reporting.


def correct(samples, fps, spec, scale=1.0, *, ground=0.0, keys=(), strict=True):
    """Return (samples, report) for per-frame `samples` and an actor's `dynamics` block.

    `keys` are the authored key frames; those on the ground are held closest. With strict=True a
    move that legs could not make raises ValueError, otherwise it is listed under "conflicts".
    """
    integer(fps, 1)
    if number(scale) <= 0:
        raise ValueError("positive scale required")
    if len(samples) < 4:
        raise ValueError("dynamics needs at least four frames")
    problem = Problem(samples, fps, spec, float(scale), float(ground), list(keys))
    conflicts, drawn = _floating(problem)
    conflicts += _impossible(problem, drawn)
    if conflicts and strict:
        raise ValueError(conflicts[0])
    problem.gravity = [drawn.get(k, factor) for k, factor in enumerate(problem.gravity)]
    problem.solve()
    conflicts += _strained(problem)
    if conflicts and strict:
        raise ValueError(conflicts[0])
    report = _report(problem)
    report["conflicts"] = conflicts
    return _samples(samples, problem), report


def perform(actor, frames, fps):
    """`nb3_body.controls` for an actor, corrected if it has a `dynamics` block.

    Without the block the samples are exactly those of `controls` and the report is None.
    """
    samples = controls(actor["keys"], frames)
    if actor.get("dynamics") is None:
        return samples, None
    return correct(
        samples,
        fps,
        actor["dynamics"],
        actor.get("scale", 1),
        ground=(actor.get("physics") or {}).get("ground", 0.0),
        keys=[k["f"] for k in actor["keys"]],
        strict=not actor.get("allow_miss", False),
    )


def correct_plan(plan):
    """Return (plan, {actor: report}). Corrected channels get a key on every frame."""
    plan, reports = copy.deepcopy(plan), {}
    frames, fps = integer(plan["frames"], 1), integer(plan.get("fps", 60), 1)
    for actor in plan["actors"]:
        try:
            samples, report = perform(actor, frames, fps)
        except ValueError as err:
            raise ValueError(f"{actor.get('id', 'actor')}: {err}") from err
        if report is None:
            continue
        reports[actor["id"]] = report
        before = controls(actor["keys"], frames)
        names = [
            name for name in CHANNELS
            if name in samples[0]
            and any(not np.array_equal(a[name], b[name]) for a, b in zip(before, samples))
        ]
        rows = {t: {"f": t} for t in range(frames)} if names else {}
        for key in actor["keys"]:
            rows.setdefault(key["f"], {}).update(key)
        for t, sample in enumerate(samples if names else []):
            rows[t].update({name: _plain(sample[name]) for name in names})
        actor["keys"] = [rows[t] for t in sorted(rows)]
        del actor["dynamics"]
    return plan, reports


def _plain(value):
    # Ten decimals keep second differences at 60 fps below 1e-6 m/s2.
    return [round(float(v), 10) for v in value] if np.ndim(value) else round(float(value), 10)


def _samples(samples, problem):
    """Copy of the authored samples with only the channels the solver owns replaced."""
    now, joints = dict(problem.now), problem.joints()
    now["root"] = problem.root
    for side in "lr":
        if "ankle_" + side in now:
            now["ankle_" + side] = problem.ankles[side]
        else:
            problem.rig.write(now, side, problem.frames[0], joints)
    out = []
    for t, row in enumerate(samples):
        row = dict(row)
        for name in CHANNELS:
            if name in now and now[name] is not problem.q[name]:
                value = now[name][t]
                row[name] = value.copy() if np.ndim(value) else float(value)
        out.append(row)
    return out


def _floating(p):
    """Flights that touch the ground on one side at most and would leave the drawn path far behind.

    That is somebody on a floor that the schedule does not know, not a jump. Returns sentences, and
    for each such flight the gravity that keeps the drawn height, for a caller who wants to go on.
    """
    out, drawn = [], {}
    for i, ((a, b), factor) in enumerate(zip(p.footing.flights, p.gravity)):
        if p.footing.stance[a] and p.footing.stance[b]:
            continue
        time, path = (b - a) / p.fps, p.want_mass[a : b + 1, 1]
        # Heights over the straight line between the ends: what is drawn, and what gravity asks for.
        arch = max(0.0, float((path - np.linspace(path[0], path[-1], len(path))).max()))
        above = factor * G * time * time / 8 - arch
        if above <= ASTRAY * p.scale:
            continue
        drawn[i], hang = 8 * arch / (G * time * time), 0.8 * p.scale / (G * time * time)  # 10 cm of arch.
        sole = min(float(p.want_ankles[s][a : b + 1, 1].min()) for s in "lr") - REST * p.scale
        out.append(
            f"frames {a}-{b} have no foot on the ground at {'one end' if p.footing.stance[a] or p.footing.stance[b] else 'either end'}"
            f", so gravity would carry the body {above:.1f} m above its drawn path. If somebody stands there, "
            f"list the contacts, or set physics.ground to the height of the floor (the soles are lowest at {sole:.2f} m). "
            f"If the body is meant to hang in the air, set the gravity of that flight to {max(drawn[i], hang):.2g}."
        )
    return out, drawn


def _impossible(p, skip=()):
    """Flights that no pair of legs could start or land, before anything is solved."""
    out, o = [], p.o
    push = PUSH * LEG * p.scale
    for i, ((a, b), factor) in enumerate(zip(p.footing.flights, p.gravity)):
        if i in skip:
            continue
        time, g = (b - a) / p.fps, factor * G
        rise = p.want_mass[b, 1] - p.want_mass[a, 1]
        best = math.sqrt(2 * push * (o["max_force"] - o["gravity"]) * G)
        up, down = rise / time + 0.5 * g * time, 0.5 * g * time - rise / time
        speed = max(up if p.footing.stance[a] else 0.0, down if p.footing.stance[b] else 0.0)
        if speed <= best:
            continue
        sign = 1 if up >= down else -1
        longest = (best + math.sqrt(max(0.0, best * best - 2 * g * sign * rise))) / g
        lighter = max(0.01, (best - sign * rise / time) * 2 / (G * time))
        out.append(
            f"the flight on frames {a}-{b} lasts {time:.2f} s, so the body must rise {max(up, 0) ** 2 / (2 * g):.2f} m "
            f"and {'leave' if sign > 0 else 'meet'} the ground at {speed:.1f} m/s. Legs that push with "
            f"{o['max_force']:g} body weights reach {best:.1f} m/s. Shorten it to {math.floor(longest * p.fps)} "
            f"frames, set its gravity to {math.floor(lighter * 100) / 100:.2f}, or raise max_force."
        )
    return out


def _strained(p):
    """Sentences for limits the closest solution still breaks, worst frame of each stretch."""
    out, e, o = [], p.excess, p.o
    beyond = e[:, 22:24].max(1) - (1 - STRAIGHT) * LEG * p.scale
    kinds = {
        "force": (e[:, 1], lambda v: f"the ground would have to push with {o['max_force'] + v:.1f} body weights, "
                  f"the limit is {o['max_force']:g}. Give the contact more frames or raise max_force"),
        "pull": (e[:, 0], lambda v: f"the ground would have to pull the body down with {v:.1f} body weights. "
                 "Lower the root more slowly, or let the feet leave the ground there"),
        "grip": (e[:, 2:10].max(1), lambda v: f"the feet need {v:.1f} body weights more sideways grip than "
                 f"friction {o['friction']:g} gives. Give the contact more frames or bring the next one closer"),
        "reach": (beyond, lambda v: f"a foot is {100 * v:.0f} cm out of reach. Move that contact "
                  "closer to the root, or end it earlier"),
    }
    for kind, (amount, text) in kinds.items():
        bad = amount > LOOSE[kind]
        for a, b in runs(bad):
            worst = a + int(np.argmax(amount[a : b + 1]))
            out.append(f"on frames {a}-{b}, worst at {worst}, {text(amount[worst])}.")
    if not out and _measure(p, p.mass, p.ankles)["flight_error_m_s2"] > 0.1:
        out.append("a contact at the edge of a flight is out of reach, which bends the flight. "
                   "Move that contact closer to the root, or give the flight more frames.")
    joints = p.joints()
    for side in "lr":
        if "wrist_" + side not in p.q:
            continue
        far = np.linalg.norm(joints["shoulder_" + side] - p.q["wrist_" + side], axis=1)
        far -= ARM * p.scale
        for a, b in runs(far > 1e-8 * p.scale):
            worst = a + int(np.argmax(far[a : b + 1]))
            out.append(f"on frames {a}-{b} the moved body leaves wrist_{side} {100 * far[worst]:.1f} cm out of "
                       f"reach at {worst}. Move that target closer, or use arm_{side} angles instead.")
    return out


def _off_balance(p, mass):
    """Metres by which the centre of pressure would have to leave the feet, per frame."""
    acc = np.zeros_like(mass)
    acc[1:-1] = np.diff(mass, 2, axis=0) * p.fps**2 / G
    force = acc[:, 1] + p.o["gravity"]
    normals, reach, floor = p.support()
    judged = p.footing.stance & (force > 0.2)
    judged[[0, -1]] = False
    height = np.where(judged, mass[:, 1] - np.where(judged, floor, 0.0), 0.0)
    spot = mass[:, [0, 2]] - (height / np.where(judged, force, 1.0))[:, None] * acc[:, [0, 2]]
    out = (np.einsum("tkd,td->tk", normals, spot) - reach).max(axis=1)
    return np.where(judged, np.maximum(out, 0.0), 0.0)


def _measure(p, mass, ankles):
    """Physical plausibility of one version of the motion under the solved schedule."""
    acc = np.zeros_like(mass)
    acc[1:-1] = np.diff(mass, 2, axis=0) * p.fps**2
    error, vertical = [0.0], []
    for (a, b), factor in zip(p.footing.flights, p.gravity):
        inner = acc[a + 1 : b]
        error.append(float(np.linalg.norm(inner + [0, factor * G, 0], axis=1).max()))
        vertical += [float(inner[:, 1].min()), float(inner[:, 1].max())]
    stand = p.footing.stance.copy()
    stand[[0, -1]] = False
    force = acc[stand, 1] / G + p.o["gravity"]
    side = np.linalg.norm(acc[stand][:, [0, 2]], axis=1) / G
    firm = force > 0.1
    slip = [
        float(np.linalg.norm(ankles[c.foot][c.first : c.last + 1] - c.at, axis=1).max())
        for c in p.footing.contacts
    ]
    return {
        "flight_error_m_s2": round(max(error), 6),
        "flight_vertical_m_s2": [round(min(vertical), 4), round(max(vertical), 4)] if vertical else None,
        "ground_force_body_weights": [round(float(force.min()), 3), round(float(force.max()), 3)] if stand.any() else None,
        "friction_used": round(float((side[firm] / force[firm]).max()), 3) if firm.any() else None,
        "off_balance_m": round(float(_off_balance(p, mass).max()), 4),
        "planted_slip_m": round(max(slip, default=0.0), 6),
    }


def _report(p):
    f = p.footing
    joints = p.rig.joints(p.q, p.want, p.want_ankles, p.rig.frames(p.q))
    move = np.linalg.norm(p.root - p.want, axis=1)
    flights = []
    for (a, b), factor in zip(f.flights, p.gravity):
        time = (b - a) / p.fps
        top = p.mass[a : b + 1, 1].max() - max(p.mass[a, 1], p.mass[b, 1])
        asked = p.want_mass[a : b + 1, 1].max() - max(p.want_mass[a, 1], p.want_mass[b, 1])
        worst = a + int(np.argmax(move[a : b + 1]))
        # A parabola stands gravity * time^2 / 8 above the line between its ends.
        line = np.linspace(p.want_mass[a, 1], p.want_mass[b, 1], b - a + 1)
        arch = float((p.want_mass[a : b + 1, 1] - line).max())
        row = {
            "from": a, "to": b, "seconds": round(time, 3), "gravity": factor,
            "rise_m": round(float(top), 3), "authored_rise_m": round(float(asked), 3),
            "gravity_for_authored_rise": round(8 * arch / (G * time * time), 2),
            "pelvis_moved_m": round(float(move[worst]), 3), "at": worst,
        }
        for spin in p.spins:
            if spin[:2] == (a, b):
                q, turned = p.now[spin[2]][a : b + 1], np.diff(p.now[spin[2]][a : b + 1]) * p.fps
                row["spin"] = {
                    "channel": spin[2], "degrees": round(float(q[-1] - q[0]), 1),
                    "slowest_deg_s": round(float(abs(turned).min()), 1),
                    "fastest_deg_s": round(float(abs(turned).max()), 1),
                    "momentum_spread": round(drift(p.now, p.joints(), spin), 4),
                    "authored_momentum_spread": round(drift(p.q, joints, spin), 4),
                }
        flights.append(row)
    notes = list(p.notes)
    for row in flights:
        if row.get("spin", {}).get("momentum_spread", 0) > UNEVEN:
            notes.append(f"the turn on frames {row['from']}-{row['to']} keeps its angular momentum only to within "
                         f"{100 * row['spin']['momentum_spread']:.0f}%, so it may look pushed in the air. Give it more "
                         "frames, or move the arms and legs less while it turns.")
    astray = f.stance & (move > 0.25 * p.scale)
    for a, b in runs(astray):
        worst = a + int(np.argmax(move[a : b + 1]))
        notes.append(f"on frames {a}-{b} the contacts hold the pelvis up to {move[worst]:.2f} m away from "
                     f"its authored path, worst at {worst}. Move the contacts or the root.")
    tip = _off_balance(p, p.mass)
    if tip.max() > 0.03 * p.scale:
        notes.append(f"the body is off balance on {int((tip > 0.03 * p.scale).sum())} frames, worst at "
                     f"{int(np.argmax(tip))} by {100 * tip.max():.0f} cm. Put a foot under it, or accept the lean.")
    for c in f.contacts:
        swing = float(np.ptp(p.now["yaw"][c.first : c.last + 1]))
        if swing > 5:
            notes.append(f"foot {c.foot} pivots {swing:.0f} degrees on frames {c.first}-{c.last}, "
                         "because the rig turns its feet with yaw.")
    stand = f.stance
    return {
        "contacts": f.rows(), "contacts_inferred": f.inferred, "flights": flights,
        "before": _measure(p, centre(joints), p.want_ankles),
        "after": _measure(p, p.mass, p.ankles),
        "pelvis_moved": {
            "mean_m": round(float(move.mean()), 4), "max_m": round(float(move.max()), 4),
            "max_frame": int(np.argmax(move)),
            "standing_mean_m": round(float(move[stand].mean()), 4) if stand.any() else None,
        },
        "rounds": p.rounds, "notes": notes,
    }


def add_parser(subparsers):
    parser = subparsers.add_parser(
        "dynamics", help="Correct jumps and footing in a body plan, or report on them"
    )
    parser.add_argument("plan", type=Path, help="Body scene JSON with a dynamics block per actor")
    parser.add_argument("-o", "--output", type=Path, help="Corrected body scene JSON")
    parser.add_argument("--report", type=Path, help="Write contacts, flights and before/after checks")
    parser.set_defaults(func=command)
    return parser


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        draft = Path(folder) / path.name
        draft.write_text(text, encoding="utf8")
        os.replace(draft, path)


def command(args):
    try:
        targets = [p.resolve() for p in (args.output, args.report) if p]
        if len({args.plan.resolve(), *targets}) != 1 + len(targets):
            raise ValueError("use distinct input and output paths")
        plan = json.loads(args.plan.read_text(encoding="utf8"))
        if not any(actor.get("dynamics") is not None for actor in plan["actors"]):
            raise ValueError('add "dynamics": {} to an actor to correct it')
        fixed, reports = correct_plan(plan)
        if args.output:
            # Assets are relative to the plan, so keep them valid from the new folder.
            _relink(fixed, args.plan.resolve().parent, args.output.resolve().parent)
            _write(args.output, json.dumps(fixed) + "\n")
        text = json.dumps(reports, indent=2)
        if args.report:
            _write(args.report, text + "\n")
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as err:
        raise SystemExit(f"Dynamics input error: {err}") from err
    print(text)


def _relink(plan, old, new):
    files = [(actor, name) for actor in plan["actors"] for name in ("head", "drawings")]
    for owner, name in [(plan, "plate"), *files]:
        if owner.get(name):
            owner[name] = os.path.relpath((old / owner[name]).resolve(), new)
