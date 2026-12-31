"""Cue timing: exact rounding, earliest schedule, slack and readable conflicts."""

import json
import random
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import nb3_timeline as timeline


def cues(*names, seconds=0):
    return [{"id": n, "seconds": seconds} for n in names]


class TimelineTest(unittest.TestCase):
    def test_design_example_with_measured_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            with wave.open(str(Path(tmp) / "line.wav"), "wb") as stream:
                stream.setparams((1, 2, 48000, 0, "NONE", ""))
                stream.writeframes(bytes(2 * 154081))  # One sample over 3.21 s.
            doc = {
                "fps": 60,
                "cues": [
                    {"id": "now", "seconds": 1.07},
                    {"id": "line", "audio": "line.wav"},
                    {"id": "strike", "seconds": 0.4},
                ],
                "rules": [{"from": "now.end", "to": "strike.start", "min": 0.2, "max": 0.2}],
                "length": {"min": 0, "max": 40},
            }
            got = timeline.resolve(doc, tmp)
        events, slack = got["events"], got["slack"]
        self.assertEqual(events["now.end"], 64)
        self.assertEqual(events["strike.start"], 64 + 12)
        self.assertEqual(events["strike.end"], 100)
        self.assertEqual(events["line.end"], 193)  # A cue outlasts its sound.
        self.assertEqual(events["film.end"], 193)
        self.assertEqual((slack["line.start"], slack["strike.start"]), (0, 93))
        self.assertTrue(all(type(v) is int for v in [*events.values(), *slack.values()]))

    def test_exact_rules_survive_every_common_rate(self):
        # In floating point 0.07 * 100, 0.29 * 100 and 1.1 * 30 all miss the whole number.
        for fps in (10, 12, 24, 25, 30, 50, 60, 100, 120):
            for frames in range(1, 400, 7):
                seconds = frames / fps
                doc = {"fps": fps, "cues": cues("a", "b"), "rules": [
                    {"from": "a.start", "to": "b.start", "min": seconds, "max": seconds}]}
                got = timeline.resolve(doc)
                self.assertEqual(got["events"]["b.start"], frames, (fps, frames))
        doc = {"fps": 100, "cues": cues("a", "b"), "rules": [
            {"from": "a.start", "to": "b.start", "min": 0.07, "max": 0.29},
            {"from": "a.start", "to": "b.start", "min": 0.29}]}
        self.assertEqual(timeline.resolve(doc)["events"]["b.start"], 29)

    def test_bounds_never_round_past_what_was_asked(self):
        doc = {"fps": 24, "cues": cues("a", "b"), "rules": [
            {"from": "a.start", "to": "b.start", "min": 0.11}], "length": 1}
        got = timeline.resolve(doc)
        self.assertEqual(got["events"]["b.start"], 3)  # 2.64 frames.
        doc["rules"][0] = {"from": "b.start", "to": "film.end", "max": 0.11}
        self.assertEqual(timeline.resolve(doc)["events"]["b.start"], 22)

    def test_window_between_two_frames_uses_the_nearest_and_says_so(self):
        rule = {"name": "beat", "from": "a.start", "to": "b.start", "min": 0.205, "max": 0.207}
        got = timeline.resolve({"fps": 24, "cues": cues("a", "b"), "rules": [rule]})
        self.assertEqual(got["events"]["b.start"], 5)
        self.assertIn('rule 1 "beat"', got["notes"][0])
        self.assertEqual(timeline.resolve({"fps": 24, "cues": cues("a", seconds=0.5)})["notes"], [])
        flash = timeline.resolve({"fps": 24, "cues": cues("flash", seconds=0.001)})
        self.assertEqual(flash["events"]["flash.end"], 1)

    def test_conflict_names_only_the_rules_on_the_loop(self):
        doc = {"fps": 60, "cues": cues("now", "strike", "other", seconds=0.5), "rules": [
            {"name": "breath", "from": "now.end", "to": "strike.start", "min": 0.5},
            {"name": "calm", "from": "other.end", "to": "strike.start", "min": 0.1},
            {"name": "hurry", "from": "now.start", "to": "strike.start", "max": 0.8}]}
        with self.assertRaises(ValueError) as caught:
            timeline.resolve(doc)
        text = str(caught.exception)
        self.assertIn("no solution", text)
        self.assertIn("by 12 frames (0.2 s)", text)
        for part in ('rule 1 "breath"', 'rule 3 "hurry"', 'cue "now" lasts 30 frames (0.5 s)',
                     "at least 30 frames (0.5 s) after now.end",
                     "at most 48 frames (0.8 s) after now.start"):
            self.assertIn(part, text)
        self.assertNotIn("calm", text)
        self.assertNotIn("other.", text)

    def test_rounding_conflict_is_not_blamed_on_the_author(self):
        def rule(a, b, s):
            return {"from": a + ".start", "to": b + ".start", "min": s, "max": s}
        doc = {"fps": 24, "cues": cues("a", "b", "c"),
               "rules": [rule("a", "b", 0.1), rule("b", "c", 0.1), rule("a", "c", 0.2)]}
        with self.assertRaisesRegex(ValueError, "agree in seconds but not on whole frames at 24 fps"):
            timeline.resolve(doc)
        self.assertEqual(timeline.resolve({**doc, "fps": 60})["events"]["c.start"], 12)

    def test_film_too_short(self):
        with self.assertRaisesRegex(ValueError, "the film lasts at most 60 frames"):
            timeline.resolve({"fps": 60, "cues": cues("a", seconds=2), "length": {"max": 1}})

    def test_random_networks_are_earliest_feasible_and_slack_is_tight(self):
        rng = random.Random(4)
        solved = failed = 0
        for _ in range(150):
            names = "abcde"[: rng.randint(2, 5)]
            doc = {"fps": 10, "cues": [{"id": n, "seconds": rng.randint(0, 9) / 10} for n in names],
                   "rules": [], "length": {"min": rng.randint(0, 20) / 10}}
            events = [f"{n}.{side}" for n in names for side in ("start", "end")]
            for _ in range(rng.randint(1, 7)):
                a, b = rng.sample([*events, "film.end"], 2)
                low = rng.randint(-15, 15)
                rule = {"from": a, "to": b, "min": low / 10, "max": (low + rng.randint(0, 9)) / 10}
                rule.pop(rng.choice(["min", "max", "none"]), None)
                doc["rules"].append(rule)
            try:
                got = timeline.resolve(doc)
            except ValueError as err:
                self.assertIn("no solution", str(err))
                failed += 1
                continue
            solved += 1
            t = got["events"]
            for r in doc["rules"]:
                gap = t[r["to"]] - t[r["from"]]
                self.assertLessEqual(round(r.get("min", -99) * 10), gap)
                self.assertGreaterEqual(round(r.get("max", 99) * 10), gap)
            fixed = {**doc, "length": t["film.end"] / 10}
            for name in events:
                def pin(frame, side):
                    return {**fixed, "rules": doc["rules"] + [
                        {"from": "film.start", "to": name, side: frame / 10}]}
                last = t[name] + got["slack"][name]
                self.assertEqual(timeline.resolve(pin(last, "min"))["events"][name], last)
                with self.assertRaises(ValueError):
                    timeline.resolve(pin(last + 1, "min"))
                with self.assertRaises(ValueError):
                    timeline.resolve({**pin(t[name] - 1, "max"), "length": doc["length"]})
        self.assertGreater(min(solved, failed), 20)

    def test_expressions(self):
        events = {"a-2.start": 40, "film.end": 90}
        for text, frame in (("a-2.start", 40), ("a-2.start-20", 20), ("@film.end + 4", 94), (7, 7)):
            self.assertEqual(timeline.frame_at(text, events), frame)
        for bad in ("a.start", "a-2.start+x", "a-2", "", 1.5, True, None):
            with self.assertRaises(ValueError):
                timeline.frame_at(bad, events)

    def test_bad_documents_name_the_culprit(self):
        base = {"fps": 24, "cues": cues("a", "b")}
        rule = {"from": "a.end", "to": "b.start", "min": 1}
        for change, words in [
            ({"fps": 23.976}, "fps"),
            ({"cues": cues("a", "a")}, 'cue "a".*twice'),
            ({"cues": cues("film")}, 'cue "film"'),
            ({"cues": [{"id": "a"}]}, 'cue "a".*either'),
            ({"cues": [{"id": "a", "seconds": -1}]}, 'cue "a"'),
            ({"cues": [{"id": "a", "seconds": float("nan")}]}, 'cue "a"'),
            ({"cues": [{"id": "a", "audio": "gone.wav"}]}, 'cue "a".*gone.wav'),
            ({"rules": [{**rule, "to": "c.start"}]}, "rule 1.*c.start"),
            ({"rules": [{**rule, "max": 0.5}]}, "rule 1.*min is larger"),
            ({"rules": [{"from": "a.end", "to": "b.end"}]}, "rule 1.*min"),
            ({"rules": [{**rule, "gap": 2}]}, "rule 1.*gap"),
        ]:
            with self.assertRaisesRegex(ValueError, words):
                timeline.resolve({**base, **change})

    def test_command_writes_the_solution(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, out = Path(tmp) / "t.json", Path(tmp) / "frames.json"
            plan.write_text(json.dumps({"fps": 24, "cues": cues("a", seconds=0.31), "length": 2}))
            call = [sys.executable, str(SCRIPTS / "nb3_timeline.py"), str(plan), "-o"]
            done = subprocess.run([*call, str(out)], check=False, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("a.end", done.stdout)
            self.assertEqual(json.loads(out.read_text())["events"]["film.end"], 48)
            before = plan.read_bytes()
            done = subprocess.run([*call, str(plan)], check=False, capture_output=True, text=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertEqual(plan.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
