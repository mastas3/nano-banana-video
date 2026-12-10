"""Deterministic unit & integration tests for scripts/nb3_video.py (no API calls)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "scripts" / "nb3_video.py"


def run_cli(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        capture_output=True,
        text=True,
        check=check,
    )


def make_synthetic_sprite_sheet(path: Path) -> None:
    """Create a 2x2 sprite sheet on #00FF00 with an enclosed green doughnut hole."""
    im = Image.new("RGB", (400, 400), (0, 255, 0))
    draw = ImageDraw.Draw(im)
    offsets = [(0, 0, 0), (200, 0, -14), (0, 200, -6), (200, 200, 6)]
    for ox, oy, dy in offsets:
        # Outer orange-gold ring with an enclosed green hole in the middle
        draw.ellipse([ox + 45, oy + 50 + dy, ox + 155, oy + 160 + dy], fill=(220, 150, 40))
        draw.ellipse([ox + 82, oy + 87 + dy, ox + 118, oy + 123 + dy], fill=(0, 255, 0))
    im.save(path, "JPEG", quality=92)


class TestNB3VideoCLI(unittest.TestCase):
    def test_doctor_succeeds(self) -> None:
        res = run_cli("doctor")
        self.assertIn("nano-banana-video doctor:", res.stdout)
        self.assertIn("[OK  ] ffmpeg", res.stdout)

    def test_cost_gate_blocks_without_yes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.png"
            res = run_cli("generate", "--prompt", "test", "-o", str(out), check=False)
            self.assertEqual(res.returncode, 2)
            self.assertIn("[COST GATE]", res.stderr)
            self.assertFalse(out.exists())

    def test_full_spritesheet_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "demo"
            sheet = Path(tmp) / "sheet.jpg"
            make_synthetic_sprite_sheet(sheet)

            # 1. Init, register, status
            run_cli("init", str(proj), "--mode", "spritesheet", "--fps", "8", "--title", "Synthetic Ring")
            run_cli("register", str(proj), "--kind", "spritesheet", "--id", "ring_2x2", "--src", str(sheet))
            stat = run_cli("status", str(proj))
            self.assertIn("ring_2x2", stat.stdout)
            manifest = json.loads((proj / "manifest.json").read_text())
            self.assertEqual(len(manifest["spritesheets"]), 1)

            # 2. Slice + chroma-key + interior hole check
            run_cli(
                "slice-sheet",
                str(proj / "raw" / "spritesheet_ring_2x2.jpg"),
                str(proj / "frames"),
                "--cols", "2",
                "--rows", "2",
                "--chroma-key", "auto",
                "--align", "bottom-center",
                "--pad", "16",
            )
            frames = sorted((proj / "frames").glob("frame_*.png"))
            self.assertEqual(len(frames), 4)

            first = Image.open(frames[0]).convert("RGBA")
            w, h = first.size
            # Corner is transparent
            self.assertEqual(first.getpixel((0, 0))[3], 0)
            # Center doughnut hole is also transparent (interior pure-key hole cleared!)
            self.assertLess(first.getpixel((w // 2, h // 2))[3], 20)
            # Ring body is opaque
            self.assertGreater(first.getpixel((w // 2 - 36, h // 2))[3], 220)

            # 3. Contact sheet QA
            qa = proj / "qa" / "contact.png"
            run_cli("contact-sheet", str(proj / "frames"), "-o", str(qa), "--cols", "4", "--label")
            self.assertTrue(qa.exists())
            self.assertGreater(qa.stat().st_size, 1000)

            # 4. Stitch MP4 + GIF
            mp4 = proj / "out" / "ring.mp4"
            gif = proj / "out" / "ring.gif"
            run_cli(
                "stitch",
                str(proj / "frames"),
                "-o", str(mp4),
                "--fps", "8",
                "--out-fps", "24",
                "--loops", "2",
                "--width", "320",
                "--height", "320",
                "--gif", str(gif),
            )
            self.assertTrue(mp4.exists() and mp4.stat().st_size > 1000)
            self.assertTrue(gif.exists() and gif.stat().st_size > 500)

            # 5. Scaffold HyperFrames project
            hf = proj / "hf"
            run_cli("scaffold-hyperframes", str(proj), str(hf), "--mode", "spritesheet", "--duration", "2")
            index_html = (hf / "index.html").read_text()
            scene_html = (hf / "compositions" / "scene.html").read_text()
            self.assertIn('data-composition-src="compositions/scene.html"', index_html)
            self.assertIn("<template>", scene_html)
            self.assertIn('window.__timelines["main-scene"]', scene_html)

    def test_parallax_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            layers = Path(tmp) / "layers"
            layers.mkdir()
            Image.new("RGB", (320, 180), (15, 25, 60)).save(layers / "00_bg.png", "PNG")
            fg = Image.new("RGBA", (320, 180), (0, 0, 0, 0))
            ImageDraw.Draw(fg).polygon([(0, 180), (0, 90), (130, 130), (110, 180)], fill=(40, 30, 25, 255))
            fg.save(layers / "01_fg.png", "PNG")

            mp4 = Path(tmp) / "out.mp4"
            gif = Path(tmp) / "out.gif"
            run_cli(
                "parallax", str(layers),
                "-o", str(mp4),
                "--duration", "1",
                "--fps", "12",
                "--drift", "24",
                "--seamless-loop",
                "--gif", str(gif),
                "--gif-width", "240",
            )
            self.assertTrue(mp4.exists() and mp4.stat().st_size > 1000)
            self.assertTrue(gif.exists() and gif.stat().st_size > 500)

    def test_cinema_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            s1 = tmp_dir / "s1.jpg"
            s2 = tmp_dir / "s2.jpg"
            Image.new("RGB", (180, 320), (20, 30, 80)).save(s1, "JPEG")
            Image.new("RGB", (180, 320), (140, 40, 30)).save(s2, "JPEG")

            sb = tmp_dir / "storyboard.json"
            sb.write_text(
                json.dumps(
                    {
                        "title": "Test Short",
                        "width": 180,
                        "height": 320,
                        "fps": 12,
                        "shots": [
                            {
                                "image": "s1.jpg",
                                "duration": 0.6,
                                "camera": "crash-zoom",
                                "tilt_from": -2.0,
                                "tilt_to": 2.0,
                                "fx": ["rain", "speedlines", "shake"],
                                "transition": "whip-left",
                            },
                            {
                                "image": "s2.jpg",
                                "duration": 0.6,
                                "camera": "dolly-out",
                                "fx": ["flash", "embers", "grain90s", "stars", "chromatic", "vignette"],
                                "transition": "cut",
                            },
                        ],
                    }
                )
            )

            mp4 = tmp_dir / "short.mp4"
            gif = tmp_dir / "short.gif"
            run_cli(
                "cinema", str(sb),
                "-o", str(mp4),
                "--gif", str(gif),
                "--gif-width", "160",
                "--gif-fps", "10",
            )
            self.assertTrue(mp4.exists() and mp4.stat().st_size > 1000)
            self.assertTrue(gif.exists() and gif.stat().st_size > 500)


if __name__ == "__main__":
    unittest.main()
