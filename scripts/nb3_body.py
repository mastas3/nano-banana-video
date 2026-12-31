"""Articulated anime rig. Metres, +Y up, +Z toward camera, local +X forward."""

from __future__ import annotations

import math

import numpy as np
from nb3_contact import solve, vec
from nb3_fabric import Fabric
from nb3_motion import curve, integer, number

DEFAULT = {
    "root": [0, 0.90, 0],
    "yaw": 0,
    "roll": 0,
    "lean": 4,
    "twist": 0,
    "nod": 0,
    "arm_l": [-92, -61, 0, 0],
    "arm_r": [-101, -83, 0, 0],
    "leg_l": [-69, -104, 0, 0],
    "leg_r": [-80, -111, 0, 0],
    "foot_l": 0,
    "foot_r": 0,
    "blade": 43,
    "blade_depth": 0,
    "wind": [-4, 0, 0],
}
OPTIONAL = {"ankle_l": 3, "ankle_r": 3, "wrist_l": 3, "wrist_r": 3}


def controls(keys, frames):
    """Monotone cubic Hermite interpolation of sparse scene keys."""
    integer(frames, 1)
    if not keys:
        raise ValueError("provide at least one pose")
    prev = -1
    for key in keys:
        if not prev < integer(key["f"]) < frames:
            raise ValueError("key frames must be strictly increasing and in range")
        prev = key["f"]
        unknown = set(key) - set(DEFAULT) - set(OPTIONAL) - {"f"}
        if unknown:
            raise ValueError(f"unknown channels {sorted(unknown)}")
    samples = [{} for _ in range(frames)]
    for name in list(DEFAULT) + list(OPTIONAL):
        rows = [k for k in keys if name in k]
        if not rows and name in OPTIONAL:
            continue
        default = DEFAULT.get(name)
        size = OPTIONAL.get(name, len(default) if isinstance(default, list) else 0)
        if size:
            if any(not isinstance(k[name], list) or len(k[name]) != size for k in rows):
                raise ValueError(f"{name} needs {size} coordinates")
            fns = [
                curve(
                    [{"f": k["f"], "v": k[name][j]} for k in rows],
                    "v",
                    default[j] if default else 0,
                    "smooth",
                )
                for j in range(size)
            ]
            for t, out in enumerate(samples):
                out[name] = np.array([fn(t) for fn in fns])
        else:
            fn = curve(rows, name, default, "smooth")
            for t, out in enumerate(samples):
                out[name] = fn(t)
    return samples


def rot(a, y=False):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array(
        [[c, 0, -s], [0, 1, 0], [s, 0, c]] if y else [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    )


def ray(elevation, lateral=0):
    return rot(elevation) @ rot(lateral, True)[:, 0]


def clear_floor(origin, direction, lateral, length, depth, floor):
    """Rotate a unit direction out of plane just enough to clear a horizontal plane."""
    angle = math.radians(depth)
    result = math.cos(angle) * direction + math.sin(angle) * lateral
    if floor is not None and origin[1] + length * result[1] < floor:
        if origin[1] < floor:
            raise ValueError("move the driving joint above the floor")
        c = min(1.0, (origin[1] - floor) / max(1.0e-12, -length * direction[1]))
        result = c * direction + math.copysign(math.sqrt(1.0 - c * c), depth) * lateral
    return origin + length * result


def raised_knee(hip, ankle, knee, side, floor):
    """Rotate the knee around the hip-ankle axis, preserving both segment lengths."""
    if floor is None or knee[1] >= floor:
        return knee
    axis = ankle - hip
    axis /= max(1.0e-12, np.linalg.norm(axis))
    center = hip + axis * ((knee - hip) @ axis)
    radial = knee - center
    up = np.array([0.0, 1.0, 0.0]) - axis * axis[1]
    normal = np.linalg.norm(up)
    if normal < 1.0e-10:
        raise ValueError("no knee clearance, adjust hip or ankle height")
    up /= normal
    height = (floor - center[1]) / normal
    square = radial @ radial - height * height
    if square < -1.0e-10:
        raise ValueError("infeasible knee clearance")
    across = np.cross(axis, up)
    sign = radial @ across
    if abs(sign) < 1.0e-8:
        sign = across @ side
    return (
        center + height * up + math.copysign(math.sqrt(max(0.0, square)), sign) * across
    )


def pose(data, scale=1.0, strict=True, floor=None):
    """Solve a frame. Angles are unwrapped degrees. IK targets are world xyz."""
    if number(scale) <= 0:
        raise ValueError("positive scale required")
    if floor is not None:
        number(floor)
    q = {**DEFAULT, **data}
    base = rot(q["yaw"], True) @ rot(q["roll"])
    trunk = base @ rot(-q["lean"]) @ rot(q["twist"], True)
    face = base @ rot(q["nod"] - 0.32 * q["lean"])
    pelvis = vec(q["root"])
    chest = pelvis + 0.49 * scale * trunk[:, 1]
    neck = chest + 0.095 * scale * trunk[:, 1]
    head = neck + 0.133 * scale * face[:, 1]
    joints = {
        "pelvis": pelvis,
        "spine": pelvis + 0.23 * scale * trunk[:, 1],
        "chest": chest,
        "neck": neck,
        "head": head,
        "gaze": head + 0.128 * scale * face[:, 0],
    }
    misses = {}
    for side, sign in [("l", 1), ("r", -1)]:
        s = "_" + side
        shoulder = chest + sign * 0.186 * scale * trunk[:, 2]
        hip = pelvis + sign * 0.098 * scale * base[:, 2]
        joints["shoulder" + s] = shoulder
        joints["hip" + s] = hip
        for root, control, mid, tip, sizes, pole in [
            (
                shoulder,
                "arm",
                "elbow",
                "wrist",
                (0.316, 0.281),
                [-0.6, -1, sign * 0.55],
            ),
            (hip, "leg", "knee", "ankle", (0.451, 0.441), [1, 0, sign * 0.23]),
        ]:
            a, b = (value * scale for value in sizes)
            if tip + s in q:
                result = solve(
                    root, q[tip + s], [0, 0, 0], (a, b), base @ pole, strict=strict
                )
                m, end = result.elbow, result.tip
                misses[tip + s] = result.miss
            else:
                u, v, w, z = q[control + s]
                m = root + a * (base @ ray(u, w))
                end = m + b * (base @ ray(v, z))
            if mid == "knee":
                m = raised_knee(root, end, m, sign * base[:, 2], floor)
            joints[mid + s], joints[tip + s] = m, end
        foot = base @ rot(q["foot" + s]) @ [0.168, -0.066, 0]
        length = np.linalg.norm(foot)
        joints["toe" + s] = clear_floor(
            joints["ankle" + s],
            foot / length,
            sign * base[:, 2],
            length * scale,
            0.0,
            floor,
        )
        forearm = joints["wrist" + s] - joints["elbow" + s]
        joints["fist" + s] = joints["wrist" + s] + (0.055 / 0.281) * forearm
    joints["sword"] = clear_floor(
        joints["wrist_l"],
        base @ ray(q["blade"]),
        base[:, 2],
        1.055 * scale,
        q["blade_depth"],
        floor,
    )
    return joints, (base, trunk, face), misses


def attachments(joints, axes, scale, specs):
    """Root attachments and initial rest meshes in the moving body basis."""
    pieces = []
    for spec in specs:
        kind = spec.get("type")
        if kind not in ("cape", "scarf", "skirt", "hair"):
            raise ValueError("piece type must be hair, cape, scarf or skirt")
        origin, basis = {
            "hair": ("head", 2),
            "cape": ("chest", 1),
            "scarf": ("neck", 1),
            "skirt": ("pelvis", 0),
        }[kind]
        rows = integer(spec.get("rows", 7), 2)
        cols = 1 if kind == "hair" else integer(spec.get("cols", 4), 2)
        width = number(spec.get("width", 0.38 if kind != "scarf" else 0.12))
        length = number(spec.get("length", 0.52 if kind == "hair" else 1.0))
        if min(length, width) <= 0:
            raise ValueError("positive panel size required")
        u = np.linspace(0, length, rows)[:, None, None]
        v = (
            np.linspace(-0.5, 0.5, cols)[None, :, None]
            if cols > 1
            else np.zeros((1, 1, 1))
        )
        offset = vec(spec.get("offset", [-0.10, 0.06 if kind == "hair" else 0, 0]))
        width_axis = ray(90) if kind == "scarf" else np.array([0.0, 0.0, 1.0])
        grid = offset + u * ray(
            spec.get("angle", -153 if kind in ("hair", "scarf") else -116)
        )
        grid = grid + v * width * width_axis
        pieces.append(joints[origin] + scale * grid @ axes[basis].T)
    return pieces


def bake(
    samples,
    fps,
    specs,
    scale=1.0,
    *,
    strict=True,
    substeps=4,
    iterations=10,
    ground=0.0,
    material=None,
    preroll=0,
    clearance=None,
):
    """Yield solved frames in order. Save these before rendering out of order."""
    integer(fps, 1)
    integer(substeps, 1)
    integer(iterations, 1)
    integer(preroll)
    if not samples:
        raise ValueError("empty timeline")
    h = 1.0 / (fps * substeps)
    last = None
    cloth = None
    for frame in range(-preroll, len(samples)):
        data = samples[max(0, frame)]
        rig, basis, misses = pose(data, scale, strict, clearance)
        pieces = attachments(rig, basis, scale, specs)
        peak = pin_error = 0.0
        if pieces:
            roots = np.vstack([p[0] for p in pieces])
            body = np.array([rig["pelvis"], rig["chest"], rig["head"]])
            if cloth is None:
                cloth = Fabric(pieces, **(material or {}))
                last = roots, body
            old_roots, old_body = last
            wind = vec(data.get("wind", DEFAULT["wind"]))
            accel = np.broadcast_to(wind + [0, -9.81, 0], cloth.x.shape).copy()
            for spec, ids in zip(specs, cloth.slots):
                accel[ids] += (number(spec.get("drag", 1.0)) - 1) * wind
            for step in range(substeps):
                u = (step + 1) / substeps
                pins = old_roots + u * (roots - old_roots)
                centers = old_body + u * (body - old_body)
                cloth.advance(
                    pins,
                    h,
                    iterations=iterations,
                    ground=ground,
                    acceleration=accel,
                    capsules=[
                        (centers[0], centers[1], 0.109 * scale),
                        (centers[2], centers[2], 0.104 * scale),
                    ],
                )
            last = roots, body
            pieces = cloth.panels()
            pin_error = float(np.linalg.norm(cloth.x[cloth.pins] - roots, axis=1).max())
            peak = float(cloth.strain().max())
        if frame >= 0:
            yield (
                rig,
                pieces,
                {"misses": misses, "peak_strain": peak, "pin_error": pin_error},
            )
