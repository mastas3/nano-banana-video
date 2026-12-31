"""Film graph: ranges, cache keys, resuming, joining and sound. Everything is generated here."""

import copy
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import nb3_film as film
import nb3_motion as motion
import nb3_reel as reel
import nb3_shots as shots
import nb3_stage as stage
from nb3_cache import Cache, Hashes, engine
from nb3_shotlist import read_film

W, H, FPS = 96, 54, 24


def art(folder):
    for i, color in enumerate(("red", "gold", "teal", "white")):
        cel = Image.new("RGBA", (20, 26))
        ImageDraw.Draw(cel).ellipse([2 + i, 2, 18, 24 - 2 * i], fill=color)
        cel.save(folder / f"cel{i}.png")
    Image.linear_gradient("L").resize((W, H)).convert("RGB").save(folder / "sky.png")


def movie(file, *options):
    """Six seconds at 30 fps. The brightness of every frame differs from its neighbours."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "color=size=48x32:rate=30:duration=6,geq=lum='16+mod(N*53+X,220)':cb=128:cr=128",
                    *options, "-g", "300", "-crf", "4", str(file)], check=True)


def scene(frames=80):
    """A walk cycle, a registered actor, a parent chain and a two-link arm."""
    return {
        "width": W, "height": H, "fps": FPS, "frames": frames,
        "layers": [
            {"id": "sky", "image": "sky.png"},
            {"id": "hero", "poses": ["cel0.png", "cel1.png", "cel2.png"],
             "keys": [{"f": 0, "x": 10, "y": 30, "pose": 0}, {"f": 30, "x": 50, "pose": 1},
                      {"f": 55, "x": 60, "pose": 2, "angle": 15}, {"f": 75, "x": 85}],
             "register": {"marks": [[10, 20], [12, 20], [11, 18]]}},
            {"id": "crowd", "poses": ["cel1.png", "cel3.png"], "cycle": 3, "in": 5, "parent": "hero",
             "keys": [{"f": 5, "x": -20, "scale": 0.5}]},
            {"id": "goal", "keys": [{"f": 0, "x": 80, "y": 10}, {"f": 79, "x": 50, "y": 40}]},
            {"id": "arm", "image": "cel3.png", "keys": [{"f": 0, "x": 70, "y": 30}],
             "ik": {"target": "goal", "lengths": [12, 12]}},
            {"id": "hand", "parent": "arm.tip", "image": "cel0.png", "keys": [{"f": 0, "scale": 0.3}]},
        ],
    }


def fight(frames=80):
    return {
        "width": W, "height": H, "fps": FPS, "frames": frames, "plate": "sky.png", "pixels_per_metre": 20,
        "actors": [{"id": "fencer", "sword": True, "pieces": [{"type": "scarf"}, {"type": "hair"}],
                    "keys": [{"f": 0, "root": [-1, 0.9, 0]}, {"f": 20, "root": [0, 0.8, 0], "lean": 30},
                             {"f": 45, "root": [1, 0.9, 0], "lean": 0}, {"f": 60, "yaw": 90},
                             {"f": 75, "yaw": 40, "root": [1.2, 0.9, 0]}]}],
    }


def decoded(file, *options, shape=(H, W, 3)):
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(file), "-map", "0:v", *options,
                                   "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, *shape)


def sound(file):
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(file), "-map", "0:a", "-ac", "1",
                                   "-f", "f32le", "-"])
    return np.frombuffer(raw, np.float32)


def put(file, value):
    file.write_text(json.dumps(value))
    return file


def project(base):
    """Four shots: a walk, one performance from two angles, and a card timed by a cue."""
    art(base)
    shutil.copy(base / "cel3.png", base / "card.png")
    put(base / "walk.json", scene())
    put(base / "fight.json", fight())
    put(base / "card.json", {"frames": 60, "layers": [
        {"id": "card", "image": "card.png",
         "keys": [{"f": 0, "x": 20, "y": 20}, {"f": "@tail.start+4", "x": 70}]}]})
    put(base / "cues.json", {
        "cues": [{"id": "strike", "seconds": 0.5}, {"id": "tail", "seconds": 0.75}],
        "rules": [{"from": "film.start", "to": "strike.start", "min": 2, "max": 2},
                  {"from": "strike.end", "to": "tail.start", "min": 1, "max": 1}]})
    put(base / "film.json", {"width": W, "height": H, "fps": FPS, "timeline": "cues.json", "shots": [
        {"id": "walk", "kind": "motion", "plan": "walk.json", "start": 0},
        {"id": "wide", "kind": "body", "plan": "fight.json", "start": "strike.start-20"},
        {"id": "low", "take": "wide", "start": "strike.end", "set": {"camera_yaw": 40}},
        {"id": "card", "kind": "motion", "plan": "card.json", "start": "tail.start", "offset": 30}]})


class Folder(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        art(self.base)

    def put(self, name, value):
        return put(self.base / name, value)


class RangeTest(Folder):
    def test_any_motion_range_matches_the_whole(self):
        movie(self.base / "tv.mp4")
        plan = scene()
        plan["layers"].insert(1, {"id": "tv", "video": "tv.mp4", "trim": 9, "in": 6, "out": 70,
                                  "keys": [{"f": 6, "x": 60, "y": 20}, {"f": 60, "angle": 30}]})
        _, _, count, bg, layers, _ = motion.parse_plan(plan, self.base, "hybrid")
        whole = [im.tobytes() for im in motion.play(layers, (W, H), FPS, bg, 0, count)]
        self.assertGreater(len(set(whole)), 70)
        for a, b in ((0, 1), (3, 9), (6, 7), (40, 71), (69, 80)):
            part = [im.tobytes() for im in motion.play(layers, (W, H), FPS, bg, a, b)]
            self.assertEqual(part, whole[a:b], (a, b))

    def test_movie_ranges_are_exact_for_awkward_sources(self):
        # Rate conversion, a late first frame and long groups of pictures.
        for name, options in (("ntsc", ["-r", "24000/1001"]), ("late", ["-output_ts_offset", "0.7"]),
                              ("sparse", ["-vf", "select=not(eq(mod(n\\,7)\\,3))", "-fps_mode", "vfr"])):
            file = self.base / f"{name}.mp4"
            movie(file, *options)
            whole = [im.tobytes() for im in motion.clip(file, FPS, 0, 80)]
            self.assertGreater(len(set(whole)), 60)
            for a, b in ((1, 5), (37, 60)):
                part = [im.tobytes() for im in motion.clip(file, FPS, a, b - a)]
                self.assertEqual(part, whole[a:b], (name, a))

    def test_baked_tracks_draw_the_same_as_the_running_simulation(self):
        plan, out = fight(), self.base / "tracks.npy"
        note = shots.bake({"plan": plan, "out": str(out)})
        view = stage.scene(plan, self.base)
        whole = [stage.picture(view, cast).tobytes() for cast in stage.perform(plan)]
        job = {"kind": "body", "plan": plan, "base": str(self.base), "size": [W, H], "fps": FPS,
               "tracks": str(out), "layout": note["layout"], "start": 33, "stop": 61}
        self.assertEqual([im.tobytes() for im in shots.pictures(job, {})], whole[33:61])
        self.assertLess(note["checks"]["fencer"]["max_pin_error_m"], 1e-9)

    def test_parts_do_not_depend_on_where_a_cut_falls(self):
        self.assertEqual(shots.split(0, 60, 60), [(0, 60)])
        self.assertEqual(shots.split(50, 130, 60), [(50, 60), (60, 120), (120, 130)])
        self.assertEqual(shots.split(61, 62, 60), [(61, 62)])


class KeyTest(Folder):
    """A key must change whenever a picture changes. Where it is safe, only then."""

    def look(self, plan, a, b):
        """The key material of a range, and exactly what the engine would paste on each frame."""
        *_, tracks, _ = motion.parse_plan(plan, self.base, "motion")
        view = shots.view("motion", plan, self.base, a, b, self.hashes, tracks)
        shown = []
        for t in range(a, b):
            parents = {}
            for layer in tracks:
                pos, rot, alpha, pose = motion.world(layer, t, parents)
                if alpha and layer["files"]:
                    shown.append((pos, rot, alpha, self.hashes(layer["files"][pose]), layer["anchor"]))
        return json.dumps(view, sort_keys=True), shown

    def test_random_edits_never_leave_a_stale_part(self):
        self.hashes = Hashes()
        rng, seen = random.Random(11), {"same": 0, "drawn again": 0, "for nothing": 0}
        for _ in range(1500):
            plan = scene()
            plan["layers"].append({"id": "flag", "parent": "goal", "image": "cel1.png", "keys": [{"f": 0, "x": 4}]})
            if rng.random() < 0.7:
                del plan["layers"][1]["register"]
            for row in plan["layers"]:  # Enough keys that some lie far from the range.
                names = ["x", "y", "scale"] if "ik" in row else ["x", "y", "scale", "angle"]
                have = {k["f"]: k for k in row.get("keys", [])}
                for f in rng.sample(range(79), rng.randint(0, 7)):
                    have.setdefault(f, {"f": f})[rng.choice(names)] = rng.uniform(1, 9)
                row["keys"] = [have[f] for f in sorted(have)]
            a = rng.randrange(0, 70)
            b = a + rng.choice([1, 4, 10])
            other = copy.deepcopy(plan)
            row = rng.choice(other["layers"])
            what = rng.choice(["key", "key", "drop", "in", "out", "cycle", "ease", "poses", "frames", "parent"])
            if what == "key" and row["keys"]:
                key = rng.choice(row["keys"])
                name = rng.choice(sorted(set(key) - {"f"}) or ["x"])
                key[name] = 1 if name == "pose" else rng.uniform(1, 9)
            elif what == "drop" and row["keys"]:
                row["keys"].pop(rng.randrange(len(row["keys"])))
            elif what == "in":
                row["in"] = rng.randrange(1, 40)
            elif what == "out":
                row["out"] = rng.randrange(41, 80)
            elif what == "cycle":
                other["layers"][2]["cycle"] = rng.randint(1, 5)
            elif what == "ease":
                row["ease"] = rng.choice(["linear", "hold"])
            elif what == "poses" and "poses" in row:
                row["poses"][rng.randrange(len(row["poses"]))] = "cel3.png"
            elif what == "frames":
                other["frames"] = 90
            elif what == "parent":
                del other["layers"][2]["parent"]
            (key, shown), (other_key, other_shown) = self.look(plan, a, b), self.look(other, a, b)
            self.assertFalse(key == other_key and shown != other_shown, (what, row, a, b))
            seen["same" if key == other_key else "for nothing" if shown == other_shown else "drawn again"] += 1
        self.assertGreater(seen["same"], 300)
        self.assertGreater(seen["drawn again"], 300)

    def test_later_body_keys_keep_earlier_parts(self):
        plan, late, near = fight(), fight(), fight()
        late["actors"][0]["keys"][-1]["root"] = [1.4, 0.8, 0]
        near["actors"][0]["keys"][2]["lean"] = 10
        def key(p, stop):
            return json.dumps(shots.view("body", p, self.base, 0, stop, Hashes()), sort_keys=True)
        def rows(p):
            shots.bake({"plan": p, "out": str(self.base / "t.npy")})
            return np.load(self.base / "t.npy")
        self.assertEqual(key(plan, 20), key(late, 20))
        np.testing.assert_array_equal(rows(plan)[:20], rows(late)[:20])
        self.assertNotEqual(key(plan, 60), key(near, 60))
        self.assertFalse(np.array_equal(rows(plan)[:60], rows(near)[:60]))
        # Cloth in a late part still depends on how the performance began.
        early = fight()
        early["actors"][0]["keys"][0]["root"] = [-1, 0.9, 0.4]
        self.assertNotEqual(key(plan, 60), key(early, 60))
        self.assertFalse(np.array_equal(rows(plan)[59], rows(early)[59]))
        # A field that this module does not know could reach any frame.
        plan["dynamics"], late["dynamics"] = {}, {}
        self.assertNotEqual(key(plan, 20), key(late, 20))

    def test_the_span_of_a_layer_without_a_picture_counts(self):
        # A parent outside its span hides its children, although it draws nothing itself.
        plan = {"width": W, "height": H, "fps": FPS, "frames": 48, "layers": [
            {"id": "group", "in": 0, "out": 48, "keys": [{"f": 0, "x": 40, "y": 20}]},
            {"id": "kid", "parent": "group", "image": "cel0.png", "keys": [{"f": 0}]}]}
        edited = copy.deepcopy(plan)
        edited["layers"][0]["out"] = 10
        self.hashes = Hashes()
        (key, shown), (other, other_shown) = self.look(plan, 0, 48), self.look(edited, 0, 48)
        self.assertNotEqual(shown, other_shown)
        self.assertNotEqual(key, other)
        # An edit outside the part still leaves the part alone.
        edited["layers"][0]["out"] = 40
        self.assertEqual(self.look(plan, 0, 30), self.look(edited, 0, 30))

    def test_unknown_fields_hash_the_files_they_name(self):
        plan = fight()
        plan["matte"] = {"near": "cel1.png"}
        before = shots.view("body", plan, self.base, 0, 10, Hashes())
        shutil.copy(self.base / "cel2.png", self.base / "cel1.png")
        self.assertNotEqual(before, shots.view("body", plan, self.base, 0, 10, Hashes()))
        self.assertNotIn("cel1.png", json.dumps(before))

    def test_engine_follows_imports(self):
        self.assertEqual(set(engine("nb3_motion")), {"nb3_motion.py", "nb3_anchors.py"})
        self.assertLessEqual({"nb3_stage.py", "nb3_body.py", "nb3_fabric.py", "nb3_contact.py", "nb3_motion.py"},
                             set(engine("nb3_stage")))


class FilmTest(Folder):
    """Every test starts from its own copy of one finished film."""

    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.master = Path(temp.name) / "master"
        cls.master.mkdir()
        project(cls.master)
        cls.first = film.render(cls.master / "film.json", cls.master / "film.mp4", workers=1)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name) / "film"
        shutil.copytree(self.master, self.base)
        self.film, self.out = self.base / "film.json", self.base / "film.mp4"
        self.doc = json.loads(self.film.read_text())
        self.cues = json.loads((self.base / "cues.json").read_text())

    def save(self):
        self.put("cues.json", self.cues)
        self.put("film.json", self.doc)

    def render(self, **options):
        return film.render(self.film, self.out, workers=options.pop("workers", 1), **options)

    def stale(self):
        done = read_film(self.film)
        rows = film.status(done, Cache(self.base / ".film-cache"))
        return {r["id"]: "; ".join(r["why"]) for r in rows if r["why"]}

    def test_film_is_complete_and_the_same_for_any_number_of_workers(self):
        done = self.first
        self.assertEqual((done["frames"], done["shots"], done["simulated"]), (102, 4, 1))
        self.assertEqual(done["drawn"], done["parts"])
        one = decoded(self.out)
        self.assertEqual(len(one), 102)
        self.assertTrue((self.base / ".film-cache" / ".gitignore").is_file())
        other = self.base / "other.mp4"
        film.render(self.film, other, workers=4, cache=self.base / "second")
        np.testing.assert_array_equal(one, decoded(other))
        self.assertEqual(self.out.read_bytes(), other.read_bytes())
        # Every picture sits on its own frame period, through all the joins.
        def probe(entries):
            return subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                            entries, "-of", "csv=p=0", str(self.out)], text=True).split()
        times = [float(t.strip(",")) for t in probe("frame=best_effort_timestamp_time")]
        np.testing.assert_allclose(times, np.arange(102) / FPS, atol=1e-5)
        self.assertEqual(probe("stream=r_frame_rate,avg_frame_rate"), ["24/1,24/1"])

    def test_pictures_match_the_single_shot_commands(self):
        frames = decoded(self.out).astype(int)
        plan = fight()
        plan["camera_yaw"] = 40
        stage.render(self.put("alone.json", plan), self.base / "alone.mp4")
        alone = decoded(self.base / "alone.mp4").astype(int)
        # Shot "low" starts at film frame 60, which is frame 32 of the performance.
        self.assertEqual(read_film(self.film).shots[2].offset, 32)
        self.assertLess(np.abs(frames[60:84] - alone[32:56]).mean(), 1.5)
        self.assertGreater(np.abs(frames[60:84] - alone[20:44]).mean(), 3)
        motion.render(self.base / "walk.json", "motion", self.base / "alone.mp4")
        alone = decoded(self.base / "alone.mp4").astype(int)
        self.assertLess(np.abs(frames[:28] - alone[:28]).mean(), 1.5)

    def test_only_the_affected_shots_become_stale(self):
        self.assertEqual(self.stale(), {})
        self.assertEqual(self.render()["drawn"], 0)
        # A drawing.
        shutil.copy(self.base / "cel0.png", self.base / "card.png")
        self.assertEqual(self.stale(), {"card": "file card.png changed"})
        self.assertEqual(self.render()["drawn"], 1)
        # A drawing in the plan that the visible range never shows.
        shutil.copy(self.base / "cel1.png", self.base / "cel2.png")
        self.assertEqual(self.stale(), {})
        # A camera needs no new simulation.
        self.doc["shots"][2]["set"]["camera_yaw"] = 50
        self.save()
        self.assertEqual(self.stale(), {"low": "plan.camera_yaw was 40, now 50"})
        self.assertEqual(self.render()["simulated"], 0)
        # A cue inside one plan. The film gets longer and the shots before it stay.
        self.cues["cues"][1]["seconds"] = 1
        self.save()
        self.assertEqual(self.stale(), {"card": "length was 18, now 24"})
        self.render()
        # A cue at the start of the performance moves cuts, not pictures of the walk so far.
        self.cues["rules"][0].update(min=2.5, max=2.5)
        self.save()
        self.assertEqual(self.stale(), {"walk": "length was 28, now 40"})
        done = self.render()
        self.assertEqual((done["simulated"], done["frames"]), (0, 120))
        self.assertEqual(len(decoded(self.out)), 120)

    def test_angles_share_a_performance_with_or_without_take(self):
        self.doc["shots"][2] = {"id": "low", "kind": "body", "plan": "fight.json", "start": "strike.end",
                                "offset": 32, "set": {"camera_yaw": 40}}
        self.save()
        self.assertEqual(self.stale(), {})
        # A replay goes back to frame 0 of the take, and its cues keep their first meaning.
        self.doc["shots"][3] = {"id": "card", "take": "wide", "start": "tail.start", "offset": 0}
        self.save()
        shot = read_film(self.film).shots[3]
        self.assertEqual((shot.offset, shot.zero), (0, 28))
        self.assertEqual(self.render()["simulated"], 0)
        frames = decoded(self.out).astype(int)
        self.assertLess(np.abs(frames[84:102] - frames[28:46]).mean(), 1)

    def test_a_cue_used_inside_a_plan_is_named(self):
        plan = json.loads((self.base / "card.json").read_text())
        plan["layers"][0]["keys"][1]["f"] = "@tail.end-8"
        self.put("card.json", plan)
        self.assertEqual(self.stale(), {"card": "plan.layers[0].keys[1].f was 34, now 40 (@tail.end-8)"})

    def test_an_engine_change_reaches_only_its_kinds(self):
        copied = self.base / "scripts"
        shutil.copytree(SCRIPTS, copied, ignore=shutil.ignore_patterns("__pycache__", "nb3_video.py"))
        def lines():
            text = subprocess.check_output([sys.executable, str(copied / "nb3_film.py"), str(self.film), "--status"],
                                           text=True)
            return [line for line in text.splitlines() if "stale" in line]
        self.assertEqual(lines(), [])
        with (copied / "nb3_fabric.py").open("a") as stream:
            stream.write("# edited\n")
        got = lines()
        self.assertEqual([line.split()[0] for line in got], ["wide", "low"])
        self.assertIn("engine nb3_fabric.py changed", got[0])

    def test_a_copied_project_reuses_the_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            place = Path(tmp) / "elsewhere"
            shutil.copytree(self.base, place, ignore=shutil.ignore_patterns(".film-cache"))
            done = film.render(place / "film.json", place / "film.mp4", cache=self.base / ".film-cache", workers=1)
            self.assertEqual((done["drawn"], done["simulated"]), (0, 0))

    def test_damaged_parts_are_noticed_and_rebuilt(self):
        want = self.out.read_bytes()
        store = Cache(self.base / ".film-cache")
        walk, wide, low, card = (store.look(s.parts[0][2])[1] for s in read_film(self.film).shots)
        walk.write_bytes(walk.read_bytes()[:-100])
        data = bytearray(wide.read_bytes())
        data[len(data) // 2] ^= 1
        wide.write_bytes(data)
        low.unlink()
        card.with_suffix(".json").write_text('{"suffix": ".mp4", "si')
        self.assertEqual(set(self.stale()), {"walk", "wide", "low", "card"})
        self.assertIn("damaged", self.stale()["wide"])
        self.assertEqual(self.render()["drawn"], 4)
        self.assertEqual(self.out.read_bytes(), want)

    def test_killed_run_keeps_whole_parts_and_resumes(self):
        plan = {"width": 640, "height": 360, "fps": FPS, "frames": 600, "layers": [
            {"id": f"n{i}", "image": "sky.png",
             "keys": [{"f": 0, "x": 0, "scale": 3, "angle": i}, {"f": 599, "x": 640}]}
            for i in range(6)]}
        self.put("long.json", plan)
        doc = {"width": 640, "height": 360, "fps": FPS, "frames": 600,
               "shots": [{"id": "long", "kind": "motion", "plan": "long.json", "start": 0}]}
        self.put("film.json", doc)
        self.out.unlink()
        shutil.rmtree(self.base / ".film-cache")
        self.assertEqual(self.stale(), {"long": "not drawn before"})
        receipts = self.base / ".film-cache" / "parts"
        run = subprocess.Popen([sys.executable, str(SCRIPTS / "nb3_film.py"), str(self.film), "-o", str(self.out),
                                "--workers", "2"], stderr=subprocess.DEVNULL)
        until = time.time() + 30
        while len(list(receipts.glob("*/*.json"))) < 2 and time.time() < until:
            time.sleep(0.01)
        run.send_signal(signal.SIGKILL)
        run.wait()
        self.assertFalse(self.out.exists())
        store = Cache(self.base / ".film-cache")
        ready = [k for *_, k in read_film(self.film).shots[0].parts if store.look(k)[0] == "ready"]
        self.assertGreaterEqual(len(ready), 2)
        self.assertLess(len(ready), 10)
        self.assertEqual(len(list(receipts.glob("*/*.json"))), len(ready))
        done = self.render(workers=4)
        self.assertEqual((done["parts"], done["reused"]), (10, len(ready)))
        self.assertEqual(shots.measure(self.out)[0], 600)

    def test_an_input_saved_during_the_run_is_not_cached(self):
        hashes = Hashes()
        hashes(self.base / "card.png")
        hashes.recheck([self.base / "card.png"])
        shutil.copy(self.base / "sky.png", self.base / "card.png")
        with self.assertRaisesRegex(ValueError, "card.png changed"):
            hashes.recheck([self.base / "card.png"])

    def test_sound_stays_on_its_frame_and_fits_the_film(self):
        click, rate = 2.5, 44100
        tone = np.zeros(int(rate * 3))
        tone[int(rate * click):][:300] = 0.8 * np.sin(np.arange(300) * 0.3)
        with wave.open(str(self.base / "mix.wav"), "wb") as stream:
            stream.setparams((1, 2, rate, 0, "NONE", ""))
            stream.writeframes((tone * 32767).astype("<i2").tobytes())
        self.doc["audio"] = "mix.wav"
        self.save()
        self.render()
        def first(samples):
            return int(np.argmax(np.abs(samples) > 0.2)) / 48000
        heard = sound(self.out)
        self.assertAlmostEqual(first(heard), click, delta=0.002)
        self.assertLess(abs(len(heard) - 102 * 2000), 1024)  # 3 s of sound, 4.25 s of film, one AAC block.
        self.assertEqual(np.abs(heard[int(48000 * 3.1):]).max(), 0)
        # One shot keeps its own stretch: "low" starts at frame 60, exactly on the click.
        self.assertEqual(self.render(only="low")["frames"], 24)
        self.assertEqual(len(decoded(self.out)), 24)
        self.assertLess(first(sound(self.out)), 0.002)
        self.assertLess(abs(len(sound(self.out)) - 24 * 2000), 1024)

    def test_clips_and_sizes(self):
        movie(self.base / "tv.mp4")
        self.doc["shots"][3] = {"id": "tv", "kind": "clip", "file": "tv.mp4", "start": "tail.start", "offset": 7}
        self.save()
        self.render(only="tv")
        got = decoded(self.out).astype(int)
        source = decoded(self.base / "tv.mp4", "-vf", f"fps={FPS},scale={W}:64,crop={W}:{H}").astype(int)
        errors = [np.abs(got[0] - source[i]).mean() for i in range(20)]
        self.assertEqual(int(np.argmin(errors)), 7)
        self.doc["shots"][3]["offset"] = 140
        self.save()
        with self.assertRaisesRegex(ValueError, 'shot "tv".*ended'):
            self.render()

    def test_clean_keeps_what_films_use(self):
        self.doc["shots"][2]["set"]["camera_yaw"] = 50
        self.save()
        self.render()
        store = Cache(self.base / ".film-cache")
        before = len(list(store.root.glob("parts/*/*.mp4")))
        self.assertGreater(store.clean(), 0)
        self.assertEqual(len(list(store.root.glob("parts/*/*.mp4"))), before - 1)
        self.assertEqual(self.render()["drawn"], 0)

    def test_a_folder_that_is_not_a_cache_is_left_alone(self):
        mine = [self.base / "work" / n for n in ("parts/hero/arm.png", "tmp/sketches/old.png", "films/film.json")]
        for file in mine:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text("mine")
            os.utime(file.parent, (1, 1))
        plan = self.film
        for run in (lambda: film.render(plan, self.base / "a.mp4", workers=1, cache=self.base / "work"),
                    lambda: Cache(self.base / "work").clean()):
            with self.assertRaisesRegex(ValueError, "not a film cache"):
                run()
        self.assertEqual([f.read_text() for f in mine], ["mine"] * 3)
        self.assertFalse((self.base / "work" / ".gitignore").exists())
        # Files that somebody puts into a real cache survive as well.
        store = Cache(self.base / "cache")
        store.workspace().cleanup()
        for name in ("parts/hero/arm.png", "tmp/notes/a.txt"):
            file = store.root / name
            file.parent.mkdir(parents=True)
            file.write_text("mine")
            os.utime(file.parent, (1, 1))
        store.workspace().cleanup()
        self.assertEqual(store.clean(), 0)
        self.assertTrue((store.root / "parts/hero/arm.png").exists() and (store.root / "tmp/notes/a.txt").exists())

    def test_films_of_the_same_name_share_a_cache_safely(self):
        plans = []
        for name, color in (("a", "#102030"), ("b", "#302010")):
            folder = self.base / name
            folder.mkdir()
            shot = {"id": "one", "kind": "motion", "plan": "shot.json", "start": 0}
            (folder / "shot.json").write_text(json.dumps({
                "width": W, "height": H, "fps": FPS, "frames": 12, "background": color,
                "layers": [{"id": "x", "image": str(self.base / "cel0.png"), "keys": [{"f": 0}]}]}))
            plans.append(folder / "film.json")
            plans[-1].write_text(json.dumps({"width": W, "height": H, "fps": FPS, "frames": 12, "shots": [shot]}))
        for plan in plans:
            film.render(plan, workers=1, cache=self.base / "shared")
        Cache(self.base / "shared").clean()
        for plan in plans:
            self.assertEqual(film.render(plan, workers=1, cache=self.base / "shared")["drawn"], 0)

    def test_clean_keeps_the_parts_of_an_unfinished_render(self):
        plan, cache = self.film, self.base / "new"
        real, done = film.run, []

        def stops(jobs, count):
            for row in real(jobs, 1):
                yield row
                done.append(row)
                if len(done) == 2:
                    raise KeyboardInterrupt

        with mock.patch.object(film, "run", stops), self.assertRaises(KeyboardInterrupt):
            film.render(plan, workers=1, cache=cache)
        self.assertEqual(Cache(cache).clean(), 0)

    def test_mistakes_name_the_shot(self):
        def shot(i, **change):
            def edit(doc):
                doc["shots"][i].update(change)
            return edit
        for edit, words in [
            (shot(0, start=5), 'shot "walk" is the first and must start at frame 0'),
            (shot(1, start=70), 'shot "low" starts at frame 60.*"wide".*overlap'),
            (shot(0, end=20), 'shot "walk" ends at frame 20.*a gap of 8 frames'),
            (shot(0, end=30), 'shot "walk" ends at frame 30.*an overlap of 2 frames'),
            (shot(3, start="film.end"), 'shot "card" starts at frame 102, but the film ends at 102'),
            (shot(3, offset=50), 'shot "card": needs plan frames 50 to 67, but card.json has only 60'),
            (shot(2, start="hit.end"), 'shot "low": unknown event .hit.end'),
            (shot(2, take="nobody"), 'shot "low": take: there is no earlier shot "nobody"'),
            (shot(2, offset=-1), 'shot "low": offset'),
            (shot(2, id="wide"), "'wide': every shot needs its own id"),
            (shot(1, kind="dance"), 'shot "wide": kind must be one of'),
            (shot(1, plan="gone.json"), 'shot "wide": plan: missing file gone.json'),
            (shot(1, spin=2), 'shot "wide": unknown fields .*spin'),
            (shot(1, set={"plate": "gone.png"}), 'shot "wide": .*gone.png'),
            (shot(1, set={"fps": 30}), 'shot "wide": fight.json has fps 30, but the film has 24'),
            (shot(1, set={"frames": "@strike.nil"}), 'shot "wide": frames: '),
            (shot(0, set={"layers": [{"id": "a", "image": "sky.png", "keys": [{"f": "@tail.end-200"}]}]}),
             r'shot "walk": layers\[0\].keys\[0\].f: @tail.end-200 falls 98 frames before'),
            (lambda doc: doc.update(frames=9), "frames is 9, but the timeline ends at 102"),
            (lambda doc: doc.update(width=95), "even width"),
            (lambda doc: doc.pop("height"), "height"),
            (lambda doc: doc.update(audio="gone.wav"), "gone.wav"),
        ]:
            doc = copy.deepcopy(self.doc)
            edit(doc)
            self.put("film.json", doc)
            with self.assertRaisesRegex((ValueError, OSError), words):
                self.render()
        self.assertEqual(self.out.read_bytes(), (self.master / "film.mp4").read_bytes())

    def test_an_unreachable_target_names_the_plan_frame(self):
        plan = fight()
        plan["actors"][0]["keys"][0]["wrist_l"] = [-0.8, 1.2, 0.2]
        plan["actors"][0]["keys"][3]["wrist_l"] = [40, 1.2, 0.2]
        self.put("fight.json", plan)
        for workers in (1, 2):
            with self.assertRaisesRegex(ValueError, 'shot "wide": plan frame [1-9][0-9]*: unreachable'):
                self.render(workers=workers)

    def test_parts_from_another_encoder_are_not_mixed(self):
        store = Cache(self.base / ".film-cache")
        key = read_film(self.film).shots[0].parts[0][2]
        receipt = store.look(key)[1].with_suffix(".json")
        note = json.loads(receipt.read_text())
        note["meta"]["decoder"] = "SHA256:other"
        put(receipt, note)
        with self.assertRaisesRegex(ValueError, "different ffmpeg"):
            self.render()

    def test_inputs_are_never_overwritten(self):
        for name in ("film.json", "cues.json", "fight.json", "card.png", ".film-cache/x.mp4"):
            with self.assertRaisesRegex(ValueError, "choose another output"):
                film.render(self.film, self.base / name)
        # The same file under another name, as on a disk that ignores case.
        os.link(self.base / "card.png", self.base / "other.mp4")
        with self.assertRaisesRegex(ValueError, "choose another output"):
            film.render(self.film, self.base / "other.mp4")
        with self.assertRaisesRegex(ValueError, "is a folder"):
            film.render(self.film, self.base)

    def test_command(self):
        call = [sys.executable, str(SCRIPTS / "nb3_film.py"), str(self.film)]
        fresh = ["-o", str(self.out), "--cache", str(self.base / "fresh")]
        done = subprocess.run([*call, *fresh], check=False, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("102 frames in 4 shots", done.stdout)
        done = subprocess.run([*call, "--status"], check=False, capture_output=True, text=True)
        self.assertEqual(done.stdout.count("ready"), 4)
        self.doc["shots"][1]["start"] = 500
        self.save()
        done = subprocess.run([*call, "--status"], check=False, capture_output=True, text=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn('shot "low"', done.stderr)
        self.assertNotIn("Traceback", done.stderr)


class JoinTest(Folder):
    def test_hundreds_of_uneven_parts_keep_exact_time(self):
        # At 60 fps these lengths are not whole milliseconds, the unit an MP4 stores for a part.
        rng, parts, sources, total = random.Random(3), [], {}, 0
        for n in (1, 2, 3, 5, 11):
            file = self.base / f"it's {n}.mp4"
            raw = np.random.default_rng(n).integers(0, 255, (n, 16, 16, 3), np.uint8).tobytes()
            subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "16x16", "-r", "60",
                            "-i", "-", *shots.ENCODER, "-video_track_timescale", "15360", str(file)],
                           input=raw, check=True)
            sources[n] = file, decoded(file, shape=(16, 16, 3))
        for _ in range(300):
            n = rng.choice([1, 1, 1, 1, *sources])
            parts.append((sources[n][0], n))
            total += n
        out = self.base / "joined.mp4"
        reel.join(parts, out, 60, self.base)
        want = np.concatenate([sources[n][1] for _, n in parts])
        self.assertEqual(len(want), total)
        np.testing.assert_array_equal(decoded(out, shape=(16, 16, 3)), want)
        with self.assertRaisesRegex(ValueError, "of 4 frames"):
            reel.check(sources[5][0], 4, 60)


if __name__ == "__main__":
    unittest.main()
