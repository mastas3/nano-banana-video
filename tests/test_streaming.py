"""Streaming encode: same frames as the in-memory assembly, complete files only."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nb3_video
from nb3_encode import FrameWriter, crossfade_frames, crossfade_timing, decode_frames

FFMPEG = shutil.which("ffmpeg") and shutil.which("ffprobe")


def art(i, size=(64, 96)):
    im = Image.new("RGB", size, (40 * i % 256, 255 - 35 * i % 256, 90))
    ImageDraw.Draw(im).ellipse([4 + 5 * i, 8, 40 + 5 * i, 60], fill=(250, 30 * i % 256, 20))
    return im


def run(*args):
    args = nb3_video.build_parser().parse_args([str(a) for a in args])
    with mock.patch("builtins.print"):
        args.func(args)


def assemble(shots, size, fps):
    """The transition rules, written over whole lists of frames."""
    final, previous, global_fi = [], "cut", 0
    white = Image.new("RGB", size, (255, 255, 255))
    for s_idx, shot in enumerate(shots):
        im = Image.open(shot["image"]).convert("RGB")
        n = max(2, int(round(shot["duration"] * fps)))
        frames = []
        for fi in range(n):
            t = fi / max(1, n - 1)
            cam = nb3_video._render_camera_frame(
                im, *size, t, "dolly-in", 1.06, 1.22, 0.0, 0.0, 0.0, global_fi
            )
            frames.append(nb3_video._apply_cinema_fx(cam, [], t, global_fi, s_idx))
            global_fi += 1
        overlap = {"crossfade": 6, "flash": 0, "cut": 0}.get(previous, 4)
        if overlap and len(final) >= overlap and n >= overlap:
            for k in range(overlap):
                u = (k + 1) / (overlap + 1)
                a, b = final[k - overlap], frames[k]
                final[k - overlap] = (
                    Image.blend(a, b, u)
                    if previous == "crossfade"
                    else nb3_video._blend_whip_transition(a, b, previous, u)
                )
            frames = frames[overlap:]
        elif previous == "flash" and len(final) >= 2:
            final[-1] = Image.blend(final[-1], white, 0.72)
            frames[0] = Image.blend(frames[0], white, 0.78)
            frames[1] = Image.blend(frames[1], white, 0.35)
        final += frames
        previous = shot["transition"]
    return final


class Capture:
    """Stand-in for FrameWriter that keeps what the command hands to the encoder."""

    frames = []

    def __init__(self, *args, **kwargs):
        self.count = 0
        type(self).frames = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def write(self, frame):
        self.frames.append(frame.tobytes())
        self.count += 1


class Scratch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.images = []
        for i in range(5):
            self.images.append(self.dir / f"a{i}.png")
            art(i).save(self.images[-1])


class CinemaTest(Scratch):
    def test_transitions_match_whole_list_assembly(self):
        # Frames per shot at 24 fps: long, shorter than an overlap, and runs of
        # short shots whose overlaps reach into already blended frames.
        lengths = [12, 2, 12, 4, 6, 6, 6, 2, 2, 7]
        plans = [[name] * len(lengths) for name in
                 ("cut", "crossfade", "whip-left", "whip-right", "whip-up", "flash")]
        plans.append(["crossfade", "whip-up", "flash", "flash", "crossfade",
                      "crossfade", "whip-left", "crossfade", "flash", "cut"])
        for plan in plans:
            with self.subTest(plan=plan[:3]):
                shots = [
                    {"image": str(self.images[i % 5]), "duration": n / 24, "transition": name}
                    for i, (n, name) in enumerate(zip(lengths, plan))
                ]
                board = self.dir / "board.json"
                board.write_text(json.dumps({"width": 64, "height": 96, "shots": shots}))
                with mock.patch.object(nb3_video, "FrameWriter", Capture):
                    run("cinema", board, "-o", self.dir / "x.mp4")
                expected = [f.tobytes() for f in assemble(shots, (64, 96), 24)]
                self.assertEqual(Capture.frames, expected)


@unittest.skipUnless(FFMPEG, "ffmpeg is required")
class CrossfadeTest(Scratch):
    def test_matches_the_xfade_filter_chain(self):
        for fps, hold, fade in [(2, 1, 0.2), (4, 1, 0.1), (8, 1, 0.25), (1, 2, 0.7), (3, 1, 0.15)]:
            with self.subTest(fps=fps, hold=hold, fade=fade):
                frame = hold / fps
                xf = min(fade, frame * 0.45)
                cmd = ["ffmpeg", "-v", "error"]
                for path in self.images:
                    cmd += ["-loop", "1", "-t", f"{frame:.4f}", "-i", str(path)]
                chain, previous, offset = [], "[0:v]", frame - xf
                for i in range(1, len(self.images)):
                    chain.append(f"{previous}[{i}:v]xfade=duration={xf:.4f}:offset={offset:.4f}[v{i}]")
                    previous, offset = f"[v{i}]", offset + frame - xf
                cmd += ["-filter_complex", ";".join(chain), "-map", previous,
                        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
                raw = subprocess.run(cmd, capture_output=True, check=True).stdout
                old = np.frombuffer(raw, np.uint8).reshape(-1, 96, 64, 3)
                ticks, steps, offsets = crossfade_timing(len(self.images), frame, xf)
                stills = (Image.open(p).convert("RGB") for p in self.images)
                new = np.stack([np.asarray(f) for f in crossfade_frames(stills, ticks, steps, offsets)])
                self.assertEqual(new.shape, old.shape)
                self.assertLessEqual(np.abs(new.astype(int) - old).max(), 1)

    def test_fade_too_short_to_show_keeps_every_image(self):
        out = self.dir / "fast.mp4"
        run("stitch", *self.images, "-o", out, "--fps", "60", "--crossfade", "0.2")
        self.assertEqual(sum(1 for _ in decode_frames(out)), len(self.images))


@unittest.skipUnless(FFMPEG, "ffmpeg is required")
class EncodeTest(Scratch):
    args = ["-c:v", "libx264", "-pix_fmt", "yuv420p"]

    def assert_untouched(self, out):
        self.assertEqual(out.read_bytes(), b"earlier render")
        self.assertEqual(list(self.dir.glob(".nb3_*")), [])

    def test_failed_render_keeps_the_previous_output(self):
        out = self.dir / "out.mp4"
        out.write_bytes(b"earlier render")
        with self.assertRaises(RuntimeError), FrameWriter(out, 24, self.args) as writer:
            writer.write(art(0))
            raise RuntimeError("drawing failed")
        self.assert_untouched(out)

    def test_failed_encoder_reports_and_keeps_the_previous_output(self):
        out = self.dir / "out.mp4"
        out.write_bytes(b"earlier render")
        with mock.patch("builtins.print") as said, self.assertRaises(SystemExit) as stop:
            with FrameWriter(out, 24, ["-c:v", "no_such_codec"]) as writer:
                for _ in range(200):
                    writer.write(art(0))
        self.assertNotEqual(stop.exception.code, 0)
        self.assertTrue(said.call_args[0][0].startswith("FFmpeg error:\n"))
        self.assert_untouched(out)

    def test_caption_keeps_the_whole_picture_when_the_sound_is_short_or_long(self):
        captions = self.dir / "c.json"
        captions.write_text(json.dumps([{"start": 0, "end": 1, "text": "one two"}]))
        for seconds, longest in ((1, 6.0), (5.8, 6.0), (9, 6.2)):
            movie, out = self.dir / "in.mp4", self.dir / "out.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=640x360:r=24:d=6",
                            "-f", "lavfi", "-i", f"sine=d={seconds}", "-pix_fmt", "yuv420p", str(movie)], check=True)
            run("caption", movie, captions, "-o", out)
            self.assertEqual(len(list(decode_frames(out))), 144, seconds)
            length = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                     str(out)], capture_output=True, text=True, check=True).stdout
            self.assertAlmostEqual(float(length), longest, delta=0.25)

    def test_caption_keeps_audio_and_refuses_to_overwrite_its_input(self):
        movie, captions, out = self.dir / "in.mp4", self.dir / "c.json", self.dir / "out.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x96:r=24:d=1",
             "-f", "lavfi", "-i", "sine=d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-c:a", "aac", str(movie)],
            check=True,
        )
        captions.write_text(json.dumps([{"start": 0, "end": 1, "text": "one two"}]))
        run("caption", movie, captions, "-o", out)

        def audio(path):
            cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a", "-c", "copy",
                   "-f", "md5", "-"]
            return subprocess.run(cmd, capture_output=True, check=True).stdout

        self.assertEqual(audio(out), audio(movie))
        self.assertEqual(sum(1 for _ in decode_frames(out)), 24)
        before = movie.read_bytes()
        with self.assertRaises(SystemExit):
            run("caption", movie, captions, "-o", movie)
        self.assertEqual(movie.read_bytes(), before)

    def test_parallax_frame_count(self):
        out = self.dir / "p.mp4"
        run("parallax", *self.images[:2], "-o", out, "--frames", "7")
        self.assertEqual(sum(1 for _ in decode_frames(out)), 7)


if __name__ == "__main__":
    unittest.main()
