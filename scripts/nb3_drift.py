"""Rank the frames of a long animation most worth a human look for character drift.

Each shot (or cel) is compared with the approved drawings only, never with the
previous frame, so small errors cannot compound unnoticed. A CUSUM over shots adds
slow drift that no single frame shows. Read references/drift.md for the limits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import nb3_drift_features as features
from nb3_drift_sheet import contact_sheet, publish
import nb3_drift_video as video
from nb3_drift_review import Review, load_figure
from nb3_outputs import same, separate

# CUSUM in units of each series' noise scale: slack, alarm level, per-shot cap.
SLACK, LIMIT, CAP = 1.0, 5.0, 3.0


def measure(review, name, figure, keys, graded):
    result = review.profiles[name].measure(figure[0], figure[1], graded)
    if result is None:
        return None
    embed = review.embedding_score(name, keys)
    if embed is not None and embed > 1:
        result["reasons"].insert(0, (embed, "embedding", "supplied embedding is far from the "
                                     "approved drawings (%.1f times the usual spread)" % embed))
        result["score"] = max(result["score"], embed)
    return result


def scan_film(review, every):
    """One decoding pass. Keeps one small record per shot and character."""
    cuts = {s["start"] for s in review.shots} | {s["end"] for s in review.shots}
    fps = review.doc.get("fps", 24)
    freeze = int(round(review.doc.get("freeze_seconds", 0.5) * fps))
    tech = video.Technical(cuts if review.shots else None, freeze)
    records, unchecked, pending, at = [], [], {}, 0

    def close(shot):
        for name in shot["characters"]:
            seen = pending.pop(name, [])
            if not seen:
                unchecked.append({"shot": shot["id"], "character": name,
                                  "reason": "no readable figure (needs a mask or plate; a box alone only "
                                  "works on a plain background)"})
                continue
            worst = max(seen, key=lambda s: s[1]["score"])
            # A shot's score is the second worst sample, so one odd pose cannot flag it.
            scores = sorted((s[1]["score"] for s in seen), reverse=True)
            score = float(np.median(scores)) if len(scores) > 2 else scores[-1]
            common = {r[1] for r in worst[1]["reasons"]}
            records.append({
                "shot": shot["id"], "character": name, "frame": worst[0], "score": score,
                "reasons": [r[2] for r in worst[1]["reasons"]], "features": sorted(common),
                "track": np.ma.median(np.ma.masked_invalid(
                    np.array([s[1]["track"] for s in seen])), axis=0).filled(np.nan),
                "nearest": worst[1]["nearest"], "gain": worst[1]["gain"],
                "where": shot["characters"][name], "samples": len(seen),
            })

    for number, frame in enumerate(video.frames(review.film)):
        tech.push(frame)
        while at < len(review.shots) and number >= review.shots[at]["end"]:
            close(review.shots[at])
            at += 1
        if at >= len(review.shots) or number < review.shots[at]["start"]:
            continue
        shot = review.shots[at]
        offset, length = number - shot["start"], shot["end"] - shot["start"]
        step = min(every, max(1, length // 3))
        if offset % step != step // 2 or frame.mean() < 8:
            continue
        for name, where in shot["characters"].items():
            figure = review.cut_figure(frame, where, number, shot["id"])
            result = figure and measure(review, name, figure, [number, shot["id"]], True)
            if result:
                pending.setdefault(name, []).append((number, result))
    for shot in review.shots[at:]:
        if shot["end"] > tech.count:
            unchecked.append({"shot": shot["id"], "character": None,
                              "reason": "film ends at frame %d, before the shot does" % tech.count})
        close(shot)
    return records, unchecked, tech.finish(), tech.count


def scan_cels(review):
    records, unchecked = [], []
    graded = bool(review.doc.get("cels_have_lighting", False))
    for name, files in review.cels.items():
        for index, path in enumerate(files):
            figure = load_figure(path)
            result = figure and measure(review, name, figure, [path.stem, path.name], graded)
            if not result:
                unchecked.append({"shot": path.name, "character": name, "reason": "no readable figure"})
                continue
            records.append({
                "shot": path.name, "character": name, "frame": index, "score": result["score"],
                "reasons": [r[2] for r in result["reasons"]],
                "features": sorted({r[1] for r in result["reasons"]}),
                "track": result["track"], "nearest": result["nearest"], "gain": result["gain"],
                "cel": str(path), "samples": 1,
            })
    return records, unchecked


def cusum(profile, records):
    """Two-sided CUSUM per feature over the shots of one character, in film order."""
    centre, scale, labels, usable = profile.track_model()
    if len(records) < 4:
        return []
    values = (np.array([r["track"] for r in records]) - centre) / scale
    values = np.clip(np.nan_to_num(values), -CAP, CAP)
    found = []
    for column in np.where(usable)[0]:
        for sign in (1, -1):
            total, onset, peak = 0.0, 0, None
            for i, x in enumerate(values[:, column] * sign):
                if total == 0:
                    onset = i
                total = max(0.0, total + x - SLACK)
                if total > LIMIT and (peak is None or total > peak[0]):
                    peak = (total, onset, i)
                if peak and total == 0:
                    break
            if peak:
                found.append((peak[0] / LIMIT, peak[1], peak[2], labels[column], sign))
    merged = []
    for strength, start, stop, label, sign in sorted(found, key=lambda f: -f[0]):
        text = "%s %s" % (label, "rising" if sign > 0 else "falling")
        same = next((m for m in merged if start <= m["to"] and stop >= m["from"]), None)
        if same:
            same["features"].append(text)
        else:
            merged.append({"from": start, "to": stop, "strength": strength, "features": [text]})
    return merged


def rank(review, records, events, top):
    ranked, drift = [], []
    for record in records:
        if record["score"] > 1:
            ranked.append(dict(record, kind="character"))
    for name, profile in review.profiles.items():
        mine = [r for r in records if r["character"] == name]
        for alarm in cusum(profile, mine):
            span = mine[alarm["from"] : alarm["to"] + 1]
            end = span[-1]
            text = ("slow drift from %s to %s: %s" % (span[0]["shot"], end["shot"],
                                                      ", ".join(alarm["features"][:3])))
            drift.append({"character": name, "from": span[0]["shot"], "to": end["shot"],
                          "shots": [r["shot"] for r in span], "features": alarm["features"],
                          "strength": round(alarm["strength"], 2)})
            # A run of shots already flagged one by one needs no extra ranked entry.
            if sum(r["score"] > 1 for r in span) > 0.6 * len(span):
                continue
            ranked.append(dict(end, kind="drift", score=1.0 + min(alarm["strength"], 3.0),
                               reasons=[text] + end["reasons"]))
    for event in events:
        ranked.append(dict(event, kind=event["kind"], shot=None, character=None,
                           reasons=[event["reason"]], features=["technical"]))
    for item in ranked:
        if item["shot"] is None:
            item["shot"] = next((s["id"] for s in review.shots
                                 if s["start"] <= item["frame"] < s["end"]), None)
    ranked.sort(key=lambda r: (-r["score"], r["frame"], str(r["character"])))
    return (ranked[:top] if top else ranked), drift, len(ranked)


def run(review_path, output=None, sheet=None, every=8, top=0, sheet_limit=24):
    """Check a review file. Returns the report and writes it (and a sheet) if asked."""
    if every < 1:
        raise ValueError("--sample-every must be at least 1 frame")
    review = Review(review_path)
    outputs = {"--output": output, "--sheet": sheet}
    cels = [p for files in review.cels.values() for p in files]
    separate(outputs, {"an input": [*review.inputs, *cels]})
    folder = review.film if review.film and review.film.is_dir() else None
    for option, path in outputs.items():
        # A picture saved beside the frames or cels would be read as one of them next time.
        beside = [folder] + [p.parent for p in cels] * (option == "--sheet")
        if path and any(f and same(Path(path).resolve().parent, f) for f in beside):
            raise ValueError("%s %s is in a folder of frames or cels, choose another" % (option, path))
    records, unchecked, events, total = [], [], [], 0
    if review.film:
        records, unchecked, events, total = scan_film(review, every)
        if not total:
            raise ValueError("No frames decoded from %s" % review.film)
    groups = [records]
    if review.cels:
        more, missing = scan_cels(review)
        groups.append(more)
        unchecked += missing
    ranked, drift, flagged = [], [], 0
    for index, group in enumerate(groups):
        if index == 0 and not review.film:
            continue
        part, moved, count = rank(review, group, events if index == 0 else [], 0)
        ranked += part
        drift += moved
        flagged += count
    ranked.sort(key=lambda r: (-r["score"], r["frame"], str(r["character"])))
    ranked = ranked[:top] if top else ranked
    if review.film and not review.shots:
        unchecked.append({"shot": None, "character": None, "reason":
                          "no shots listed: only technical checks ran on the film"})
    warnings = list(review.warnings)
    guessed = sum(1 for s in review.shots for w in s["characters"].values()
                  if w.get("box") and not (w.get("mask") or w.get("plate")))
    if review.film and guessed:
        warnings.append("%d box(es) without mask or plate: the background was guessed, which "
                        "is only reliable when it is plain. Expect false alarms." % guessed)
    keys = ("kind", "frame", "shot", "character", "score", "reasons", "features", "cel", "frames")
    report = {
        "frames": total,
        "cels": sum(len(f) for f in review.cels.values()),
        "shots_checked": len({r["shot"] for g in groups for r in g}),
        "frames_to_review": len({(r["frame"], r.get("cel")) for r in ranked}),
        "flagged": flagged,
        "ranked": [dict({k: item[k] for k in keys if k in item}, rank=i + 1,
                        score=round(float(item["score"]), 2)) for i, item in enumerate(ranked)],
        "drift": drift,
        "unchecked": unchecked,
        "warnings": warnings,
        "palettes": {n: p.names for n, p in review.profiles.items()},
        "note": "Colour and coarse shape only; faces and fine detail are not checked.",
    }
    if output:
        text = json.dumps(report, indent=2) + "\n"
        publish(Path(output).resolve(), lambda tmp: Path(tmp).write_text(text, encoding="utf8"))
    if sheet:
        contact_sheet(review, ranked, Path(sheet).resolve(), load_figure, sheet_limit)
    return report


def add_parser(subparsers):
    parser = subparsers.add_parser(
        "drift", help="rank frames worth a human look (character drift, black/frozen frames)")
    parser.add_argument("review", help="review JSON: characters, references, film and shots")
    parser.add_argument("-o", "--output", default="drift.json", help="report JSON")
    parser.add_argument("--sheet", help="contact sheet PNG")
    parser.add_argument("--sample-every", type=int, default=8, help="frames between samples")
    parser.add_argument("--top", type=int, default=0, help="keep only the N worst (0: all)")
    parser.add_argument("--sheet-limit", type=int, default=24)
    parser.set_defaults(func=command)
    return parser


def command(args):
    try:
        report = run(args.review, args.output, args.sheet, args.sample_every, args.top,
                     args.sheet_limit)
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as err:
        raise SystemExit("Drift check error: %s" % err) from err
    print("%d frames, %d cels: %d to review -> %s"
          % (report["frames"], report["cels"], report["frames_to_review"], args.output))
    for warning in report["warnings"]:
        print("Warning: " + warning)
    if report["unchecked"]:
        print("%d item(s) could not be checked; see 'unchecked'." % len(report["unchecked"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_parser(parser.add_subparsers(dest="cmd", required=True))
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
