"""starforge.edit.assemble tests (synthetic barcode fixtures, temp dirs only)."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import soundfile as sf


from starforge.edit.assemble import ValidationError, assemble, measure_loudness, validate_rundown  # noqa: E402
from starforge.replay.clip import Clip, load_audio  # noqa: E402
from starforge.replay.fixtures import draw_frame, make_clip, read_barcode  # noqa: E402

W, H, FPS = 320, 180, 30
BG = "#203040"
BG_RGB = (0x20, 0x30, 0x40)
STILL_CODE = 777


def out_frames(path: Path) -> list[np.ndarray]:
    with Clip(path) as c:
        return [c.frame(i).copy() for i in range(c.frame_count)]


def near(px: np.ndarray, rgb, tol: float = 10.0) -> bool:
    return float(np.abs(px.reshape(-1, 3).mean(axis=0) - np.array(rgb, float)).max()) <= tol


def probe_chapters(path: Path) -> list[dict]:
    """[{title, start, end}] via ffprobe -show_chapters when it is on PATH, else PyAV (same libavformat)."""
    if shutil.which("ffprobe"):
        r = subprocess.run(["ffprobe", "-v", "error", "-of", "json", "-show_chapters", str(path)],
                           capture_output=True, text=True, check=True)
        return [{"title": c["tags"]["title"], "start": float(c["start_time"]), "end": float(c["end_time"])}
                for c in json.loads(r.stdout)["chapters"]]
    with av.open(str(path)) as c:
        return [{"title": ch["metadata"]["title"], "start": float(ch["start"] * ch["time_base"]),
                 "end": float(ch["end"] * ch["time_base"])} for ch in c.chapters()]


def nearest_25_in_30(t_in: Fraction, k: int) -> int:
    x = (t_in + Fraction(k, 30)) * 25
    return math.ceil(x - Fraction(1, 2))  # nearest source frame, ties to the earlier one


def sting_value(frame: np.ndarray) -> int:
    """8-cell band at y=115 written by the sting fixture (value = sting frame + 1; 0 = no sting)."""
    v = 0
    for b in range(8):
        cx = 20 + 40 * b
        lum = frame[113:118, cx - 2:cx + 3].mean()
        v = (v << 1) | (1 if lum > 128 else 0)
    return v


def make_sting(folder: Path, n: int = 12) -> Path:
    folder.mkdir(parents=True)
    for k in range(n):
        img = np.zeros((H, W, 4), np.uint8)  # transparent everywhere ...
        val = k + 1
        for b in range(8):  # ... except an opaque black/white band carrying k + 1
            bit = (val >> (7 - b)) & 1
            img[100:130, 40 * b:40 * (b + 1)] = (255, 255, 255, 255) if bit else (0, 0, 0, 255)
        cv2.imwrite(str(folder / f"sting_{k:03d}.png"), cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA))
    return folder


class AssembleFixtures(unittest.TestCase):
    tmp: Path

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="sf_edit_"))
        cls.c30 = make_clip(cls.tmp / "c30.mp4", frames=60, fps=30, size=(640, 360))
        cls.c25 = make_clip(cls.tmp / "c25.mp4", frames=50, fps=25, size=(640, 360))
        cls.c43 = make_clip(cls.tmp / "c43.mp4", frames=30, fps=30, size=(320, 240))
        still = draw_frame(STILL_CODE, 1000, W, H)
        cv2.imwrite(str(cls.tmp / "card.png"), cv2.cvtColor(still, cv2.COLOR_RGB2BGR))
        cls.sting_dir = make_sting(cls.tmp / "sting")
        # the card's audio starts and ends on a waveform peak, so a missing fade would click
        tt = np.arange(int(0.5 * 48000)) / 48000.0
        tone = (0.25 * np.cos(2 * np.pi * 500 * tt)).astype(np.float32)
        sf.write(str(cls.tmp / "card_tone.wav"), np.stack([tone, tone], axis=1), 48000, subtype="FLOAT")
        rng = np.random.default_rng(3)
        sf.write(str(cls.tmp / "whoosh.wav"), (0.1 * rng.standard_normal((int(0.4 * 48000), 2))).astype(np.float32),
                 48000, subtype="FLOAT")
        # the main program: trims, a 25 fps source retimed to 30, a still, chapters, relative paths
        cls.main_rundown = {
            "schema_version": 1, "width": W, "height": H, "fps": FPS, "background": BG,
            "audio": {"rate": 48000, "target_lufs": -16.0, "true_peak_db": -1.0, "fade_ms": 6},
            "items": [
                {"id": "open", "type": "media", "path": "c30.mp4", "in": 0, "out": 1.0, "chapter": "Open"},
                {"id": "seg1", "type": "media", "path": "c30.mp4", "in": 0.5, "out": 1.2,
                 "chapter": "The Incident", "gain_db": -6},
                {"id": "seg2", "type": "media", "path": "c25.mp4", "in": 0.2, "out": 1.4, "chapter": "Retimed"},
                {"id": "card", "type": "still", "path": "card.png", "duration": 0.5, "chapter": None,
                 "audio": "card_tone.wav"},
            ],
            "transitions": [{"between": ["open", "seg1"], "type": "cut"}],
        }
        (cls.tmp / "main.json").write_text(json.dumps(cls.main_rundown), encoding="utf-8")
        cls.main_out = cls.tmp / "out" / "main.mp4"
        cls.main_report = assemble(cls.tmp / "main.json", cls.main_out)
        cls.main_frames = out_frames(cls.main_out)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def rundown(self, items, transitions=(), **kw):
        d = {"schema_version": 1, "width": W, "height": H, "fps": FPS, "background": BG,
             "items": items, "transitions": list(transitions)}
        d.update(kw)
        return d


class TestCuts(AssembleFixtures):
    def test_every_output_frame_is_the_expected_source_frame(self):
        expected = list(range(0, 30)) + list(range(15, 36))
        expected += [nearest_25_in_30(Fraction(1, 5), k) for k in range(36)]
        expected += [STILL_CODE] * 15
        got = [read_barcode(f) for f in self.main_frames]
        self.assertEqual(len(got), 102)
        self.assertEqual(got, expected)
        self.assertEqual(self.main_report["frames"], 102)

    def test_frame_map_in_report(self):
        fm = {m["id"]: m for m in self.main_report["items"]}
        self.assertEqual((fm["open"]["out_start_frame"], fm["open"]["out_end_frame"]), (0, 30))
        self.assertEqual((fm["seg1"]["out_start_frame"], fm["seg1"]["out_end_frame"]), (30, 51))
        self.assertEqual((fm["seg2"]["out_start_frame"], fm["seg2"]["out_end_frame"]), (51, 87))
        self.assertEqual((fm["card"]["out_start_frame"], fm["card"]["out_end_frame"]), (87, 102))
        self.assertEqual(fm["seg1"]["source_in"], 0.5)
        self.assertEqual(fm["seg1"]["source_out"], 1.2)
        self.assertEqual(fm["seg1"]["source_frames"], [15, 35])
        self.assertAlmostEqual(fm["seg2"]["source_fps"], 25.0)
        rep_path = self.main_out.with_suffix(".report.json")
        on_disk = json.loads(rep_path.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["frames"], 102)
        self.assertEqual(len(on_disk["inputs_sha256"]), 5)  # rundown + 2 clips + still + its audio
        self.assertIn("libx264", on_disk["ffmpeg_command"])

    def test_output_encoding_tags(self):
        with av.open(str(self.main_out)) as c:
            v, a = c.streams.video[0].codec_context, c.streams.audio[0].codec_context
            self.assertEqual(v.name, "h264")
            self.assertEqual(v.pix_fmt, "yuv420p")
            self.assertEqual((v.width, v.height), (W, H))
            # 1 == AVCOL_SPC/PRI/TRC_BT709
            self.assertEqual((v.colorspace, v.color_primaries, v.color_trc), (1, 1, 1))
            self.assertEqual(a.name, "aac")
            self.assertEqual(a.sample_rate, 48000)
        data = self.main_out.read_bytes()
        self.assertLess(data.find(b"moov"), data.find(b"mdat"))  # +faststart: index before media


class TestChapters(AssembleFixtures):
    def test_chapters_embedded_and_txt(self):
        chs = probe_chapters(self.main_out)
        self.assertEqual([c["title"] for c in chs], ["Open", "The Incident", "Retimed"])
        starts = [c["start"] for c in chs]
        for got, want in zip(starts, [0.0, 1.0, 51 / 30]):
            self.assertAlmostEqual(got, want, places=2)
        self.assertAlmostEqual(chs[-1]["end"], 102 / 30, places=2)
        txt = self.main_out.with_suffix(".chapters.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(txt, ["00:00 Open", "00:01 The Incident", "00:01 Retimed"])
        self.assertTrue(any("10 s" in w for w in self.main_report["chapter_warnings"]))


class TestAudio(AssembleFixtures):
    def test_no_clicks_at_boundaries(self):
        audio = load_audio(self.main_out)
        self.assertIsNotNone(audio)
        jumps = np.abs(np.diff(audio[:, 0]))
        steady = float(np.percentile(jumps[4800:40000], 99.9))  # inside the first item
        for frame in (30, 51, 87):
            s = frame * 1600
            local = float(jumps[s - 2400:s + 2400].max())
            self.assertLess(local, 0.03, f"click at frame {frame}: jump {local:.4f}")
            self.assertLess(local, steady * 2.5 + 1e-3)

    def test_loudness_hits_target_and_ceiling(self):
        m = measure_loudness(self.main_out)
        self.assertLessEqual(abs(m["integrated_lufs"] - (-16.0)), 1.0, m)
        self.assertLessEqual(m["true_peak_dbtp"], -1.0 + 0.3, m)
        lo = self.main_report["audio"]["loudness"]
        self.assertIsNotNone(lo["before"]["integrated_lufs"])
        self.assertIn("after_mix", lo)
        self.assertIn("after_output", lo)

    def test_limiter_enforces_ceiling_on_hot_material(self):
        rd = self.rundown([{"id": "a", "type": "media", "path": str(self.c30), "out": 1.0}],
                          audio={"target_lufs": -6.0, "true_peak_db": -1.0})
        rep = assemble(rd, self.tmp / "hot" / "hot.mp4")
        after = rep["audio"]["loudness"]["after_mix"]
        self.assertLessEqual(after["true_peak_dbtp"], -1.0)
        self.assertLessEqual(rep["audio"]["loudness"]["after_output"]["true_peak_dbtp"], -1.0 + 0.3)


class TestDip(AssembleFixtures):
    def test_dip_hits_colour_at_midpoint_and_keeps_length(self):
        rd = self.rundown(
            [{"id": "a", "type": "media", "path": str(self.c30), "in": 0, "out": 1.0},
             {"id": "b", "type": "media", "path": str(self.c30), "in": 1.0, "out": 2.0}],
            [{"between": ["a", "b"], "type": "dip", "frames": 8}])
        out = self.tmp / "dip" / "dip.mp4"
        rep = assemble(rd, out)
        frames = out_frames(out)
        self.assertEqual(len(frames), 60)
        self.assertEqual(rep["frames"], 60)
        self.assertTrue(near(frames[29], BG_RGB), frames[29].reshape(-1, 3).mean(axis=0))
        self.assertTrue(near(frames[30], BG_RGB), frames[30].reshape(-1, 3).mean(axis=0))
        for f in list(range(0, 26)) + list(range(34, 60)):
            self.assertEqual(read_barcode(frames[f]), f, f)
        # fade is monotonic towards the colour on both sides
        dist = [float(np.abs(frames[f].astype(float) - BG_RGB).mean()) for f in range(25, 35)]
        self.assertTrue(all(x >= y - 1 for x, y in zip(dist[:5], dist[1:5])), dist)
        self.assertTrue(all(x <= y + 1 for x, y in zip(dist[5:], dist[6:])), dist)
        self.assertEqual(rep["transitions"][0]["out_frames"], [26, 34])


class TestSting(AssembleFixtures):
    def test_cut_frame_lands_on_b_and_outside_frames_are_clipped(self):
        rd = self.rundown(
            [{"id": "a", "type": "media", "path": str(self.c30), "in": 0, "out": 0.1, "chapter": "Cold Open"},
             {"id": "b", "type": "media", "path": str(self.c30), "in": 1.0, "out": 1.2, "chapter": "Segment"}],
            [{"between": ["a", "b"], "type": "sting", "video": str(self.sting_dir),
              "audio": str(self.tmp / "whoosh.wav"), "cut_frame": 5, "gain_db": -3}])
        out = self.tmp / "sting" / "sting.mp4"
        rep = assemble(rd, out)
        frames = out_frames(out)
        self.assertEqual(len(frames), 9)
        # sting frame cut_frame (5 -> value 6) is on B's first output frame (3)
        self.assertEqual(sting_value(frames[3]), 6)
        self.assertEqual([sting_value(f) for f in frames], [j + 3 for j in range(9)])
        # the program underneath is untouched outside the overlay band
        self.assertEqual([read_barcode(f) for f in frames], [0, 1, 2, 30, 31, 32, 33, 34, 35])
        clipped = rep["clipped_sting_frames"]
        self.assertEqual(clipped, [{"between": ["a", "b"], "before_start": [0, 1], "after_end": [11]}])
        tr = rep["transitions"][0]
        self.assertEqual(tr["sting_first_out_frame"], -2)
        self.assertEqual(tr["clipped_before"], [0, 1])
        self.assertEqual(tr["clipped_after"], [11])
        self.assertEqual([c["start_frame"] for c in rep["chapters"]], [0, 3])

    def _ab(self):
        return [{"id": "a", "type": "media", "path": str(self.c30), "in": 0, "out": 0.5},
                {"id": "b", "type": "media", "path": str(self.c30), "in": 1.0, "out": 1.5}]

    def test_alpha_video_sting(self):
        mov = self.tmp / "sting_alpha.mov"
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-framerate", "30", "-i",
                        str(self.sting_dir / "sting_%03d.png"), "-c:v", "qtrle", "-pix_fmt", "argb", str(mov)],
                       check=True)
        rd = self.rundown(self._ab(), [{"between": ["a", "b"], "type": "sting", "video": str(mov), "cut_frame": 4}])
        out = self.tmp / "sting_mov" / "s.mp4"
        rep = assemble(rd, out)
        frames = out_frames(out)
        self.assertTrue(rep["transitions"][0]["alpha"])
        self.assertEqual([sting_value(frames[f]) for f in range(9, 25)], [0, 0] + list(range(1, 13)) + [0, 0])
        self.assertEqual(sting_value(frames[15]), 5)  # cut_frame 4 (value 5) on B's first frame
        self.assertEqual([read_barcode(frames[f]) for f in (11, 14, 15, 20)], [11, 14, 30, 35])
        self.assertEqual(rep["clipped_sting_frames"], [])

    def test_opaque_sting_replaces_frame(self):
        opaque = make_clip(self.tmp / "sting_opaque.mp4", frames=6, fps=30, size=(W, H), audio=False)
        rd = self.rundown(self._ab(), [{"between": ["a", "b"], "type": "sting", "video": str(opaque), "cut_frame": 3}])
        out = self.tmp / "sting_opaque" / "s.mp4"
        rep = assemble(rd, out)
        frames = out_frames(out)
        self.assertFalse(rep["transitions"][0]["alpha"])
        got = [read_barcode(frames[f]) for f in range(11, 20)]
        self.assertEqual(got, [11, 0, 1, 2, 3, 4, 5, 33, 34])


class TestLetterbox(AssembleFixtures):
    def test_4x3_source_is_pillarboxed_not_stretched(self):
        rd = self.rundown([{"id": "a", "type": "media", "path": str(self.c43)}])
        out = self.tmp / "lb" / "lb.mp4"
        rep = assemble(rd, out)
        frames = out_frames(out)
        self.assertEqual(len(frames), 30)
        self.assertTrue(rep["items"][0]["letterboxed"])
        for i, f in enumerate(frames):
            self.assertTrue(near(f[:, 2:36], BG_RGB), f"left bar frame {i}")
            self.assertTrue(near(f[:, 284:318], BG_RGB), f"right bar frame {i}")
            self.assertEqual(read_barcode(f, (40, 0, 240, 180)), i)


class TestSafety(AssembleFixtures):
    def test_refuses_overwrite(self):
        out = self.tmp / "exists.mp4"
        out.write_bytes(b"keep me")
        rd = self.rundown([{"id": "a", "type": "media", "path": str(self.c30), "out": 0.5}])
        with self.assertRaises(FileExistsError):
            assemble(rd, out)
        self.assertEqual(out.read_bytes(), b"keep me")
        with self.assertRaises(FileExistsError):
            assemble(self.tmp / "main.json", self.main_out)

    def test_validation_collects_every_problem(self):
        bad = {
            "schema_version": 2, "width": 321, "height": 180, "fps": 0, "background": "navy",
            "audio": {"target_lufs": 3, "fade_ms": -1},
            "items": [
                {"id": "a", "type": "media", "path": str(self.c30), "in": 2, "out": 1},
                {"id": "a", "type": "clip", "path": str(self.c30)},
                {"id": "c", "type": "still", "path": "nope.png"},
                {"id": "d", "type": "media", "path": str(self.c30), "chapter": ""},
            ],
            "transitions": [
                {"between": ["a", "d"], "type": "cut"},
                {"between": ["c", "zzz"], "type": "dip", "frames": 1},
                {"between": ["c", "d"], "type": "sting", "cut_frame": -1},
                {"between": ["c", "d"], "type": "wipe"},
            ],
        }
        with self.assertRaises(ValidationError) as cm:
            validate_rundown(bad, base_dir=self.tmp)
        text = "\n".join(cm.exception.problems)
        for needle in ("schema_version", "width", "fps", "background", "target_lufs", "fade_ms",
                       "out (1) must be after in", "duplicate id", "unknown type 'clip'", "file not found",
                       "still duration", "chapter must be", "adjacent", "unknown item id", "dip frames",
                       "sting needs a video", "cut_frame", "more than one transition", "unknown type 'wipe'"):
            self.assertIn(needle, text)
        self.assertGreaterEqual(len(cm.exception.problems), 19)

    def test_probe_errors_are_collected_too(self):
        rd = self.rundown(
            [{"id": "a", "type": "media", "path": str(self.c30), "in": 0, "out": 9.0},
             {"id": "b", "type": "media", "path": str(self.c30), "in": 0, "out": 0.1}],
            [{"between": ["a", "b"], "type": "dip", "frames": 12}])
        out = self.tmp / "never.mp4"
        with self.assertRaises(ValidationError) as cm:
            assemble(rd, out)
        self.assertEqual(len(cm.exception.problems), 2, cm.exception.problems)
        self.assertFalse(out.exists())


# ----------------------------------------------------------------------------------------------
# regressions from review
# ----------------------------------------------------------------------------------------------
def ffmpeg_rgb(path: Path, w: int, h: int) -> np.ndarray:
    """First frame decoded by the FFmpeg CLI (honours the file's colour tags)."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-frames:v", "1",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.uint8).reshape(h, w, 3)


def has_encoder(name: str) -> bool:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True)
    return f" {name} " in r.stdout


def onset(audio: np.ndarray, rate: int = 48000, after: float = 0.5) -> float:
    a = np.abs(audio[int(after * rate):, 0])
    return (int(np.argmax(a > 0.5 * a.max())) + int(after * rate)) / rate


class TestReviewVideo(AssembleFixtures):
    def test_bt709_colour_survives_two_generations(self):
        red = np.zeros((H, W, 3), np.uint8)
        red[:] = (200, 40, 40)
        cv2.imwrite(str(self.tmp / "red.png"), cv2.cvtColor(red, cv2.COLOR_RGB2BGR))
        gen1 = self.tmp / "col" / "gen1.mp4"
        assemble(self.rundown([{"id": "a", "type": "still", "path": str(self.tmp / "red.png"), "duration": 0.2}]), gen1)
        gen2 = self.tmp / "col" / "gen2.mp4"  # re-assembled: decoded with its BT.709 tags, not BT.601
        assemble(self.rundown([{"id": "a", "type": "media", "path": str(gen1)}]), gen2)
        for path in (gen1, gen2):
            px = ffmpeg_rgb(path, W, H)[60:120, 100:220].reshape(-1, 3).mean(axis=0)
            self.assertLessEqual(float(np.abs(px - (200, 40, 40)).max()), 3.0, (path.name, px))

    def test_low_fps_source_never_shows_the_frame_at_out(self):
        c10 = make_clip(self.tmp / "c10.mp4", frames=10, fps=10, size=(W, H), audio=False)
        out = self.tmp / "c10" / "o.mp4"
        rep = assemble(self.rundown([{"id": "a", "type": "media", "path": str(c10), "in": 0, "out": 0.5}]), out)
        got = [read_barcode(f) for f in out_frames(out)]
        want = [min(4, math.ceil(Fraction(k, 3) - Fraction(1, 2))) for k in range(15)]
        self.assertEqual(got, want)  # source frame 5 sits at t=0.5 == out: never shown
        self.assertEqual(rep["items"][0]["source_frames"], [0, 4])

    def test_rgba_sting_scaled_without_dark_halo(self):
        white = np.full((H, W, 3), 255, np.uint8)
        cv2.imwrite(str(self.tmp / "white.png"), white)
        d = self.tmp / "disc"
        d.mkdir()
        alpha = np.zeros((H // 2, W // 2), np.uint8)  # half size: scaled up 2x into the program
        cv2.circle(alpha, (W // 4, H // 4), 30, 255, -1, cv2.LINE_AA)
        disc = np.zeros((H // 2, W // 2, 4), np.uint8)  # straight alpha: white wherever alpha > 0
        disc[..., :3] = np.where(alpha[..., None] > 0, 255, 0)
        disc[..., 3] = alpha
        for k in range(3):
            cv2.imwrite(str(d / f"d_{k}.png"), disc)  # white disc on transparent *black*
        rd = self.rundown([{"id": "a", "type": "still", "path": str(self.tmp / "white.png"), "duration": 0.2},
                           {"id": "b", "type": "still", "path": str(self.tmp / "white.png"), "duration": 0.2}],
                          [{"between": ["a", "b"], "type": "sting", "video": str(d), "cut_frame": 1}])
        out = self.tmp / "halo" / "o.mp4"
        assemble(rd, out)
        for f in out_frames(out):
            self.assertGreaterEqual(int(f.min()), 240)

    def test_anamorphic_source_uses_display_aspect(self):
        src = make_clip(self.tmp / "sq.mp4", frames=8, fps=30, size=(W, H), audio=False)
        ana = self.tmp / "ana.mp4"  # 240x180 coded, SAR 4:3 -> displays 320x180 (16:9)
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vf",
                        "scale=240:180,setsar=4/3", "-c:v", "libx264", "-crf", "12", str(ana)], check=True)
        out = self.tmp / "ana" / "o.mp4"
        rep = assemble(self.rundown([{"id": "a", "type": "media", "path": str(ana)}]), out)
        m = rep["items"][0]
        self.assertEqual((m["source_size"], m["display_size"], m["letterboxed"]), ([240, 180], [320, 180], False))
        self.assertEqual([read_barcode(f) for f in out_frames(out)], list(range(8)))

    def test_display_matrix_rotation_is_applied(self):
        upright = make_clip(self.tmp / "portrait.mp4", frames=6, fps=30, size=(180, 320), audio=False)
        stored = self.tmp / "stored.mp4"  # phone-style: pixels stored sideways plus a rotation tag
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(upright), "-vf", "transpose=clock",
                        "-c:v", "libx264", "-crf", "12", str(stored)], check=True)
        rot = self.tmp / "rot.mp4"
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-display_rotation", "90", "-i", str(stored),
                        "-c", "copy", str(rot)], check=True)
        out = self.tmp / "rot" / "o.mp4"
        rep = assemble(self.rundown([{"id": "a", "type": "media", "path": str(rot)}], width=640, height=360), out)
        m = rep["items"][0]
        self.assertEqual((m["rotation"], m["display_size"], m["letterboxed"]), (90, [180, 320], True))
        x, w = (640 - 202) // 2, 202  # 180x320 fitted into 640x360
        for i, f in enumerate(out_frames(out)):
            self.assertTrue(near(f[:, 4:200], BG_RGB), f"left bar frame {i}")
            self.assertTrue(near(f[:, 440:636], BG_RGB), f"right bar frame {i}")
            self.assertEqual(read_barcode(f, (x, 0, w, 360)), i)

    def test_sting_at_other_fps_is_retimed(self):
        s60 = make_clip(self.tmp / "sting60.mp4", frames=30, fps=60, size=(W, H), audio=False)  # 0.5 s
        rd = self.rundown([{"id": "a", "type": "media", "path": str(self.c30), "in": 0, "out": 0.5},
                           {"id": "b", "type": "media", "path": str(self.c30), "in": 1.0, "out": 1.5}],
                          [{"between": ["a", "b"], "type": "sting", "video": str(s60), "cut_frame": 15}])
        out = self.tmp / "s60" / "o.mp4"
        rep = assemble(rd, out)
        got = [read_barcode(f) for f in out_frames(out)]
        # sting frame 15 (t=0.25 s) on B's first frame (15); two sting frames per program frame
        self.assertEqual(got[8:23], [15 + 2 * (f - 15) for f in range(8, 23)])
        self.assertEqual((got[7], got[23]), (7, 38))  # program before / after the 0.5 s sting
        tr = rep["transitions"][0]
        self.assertTrue(tr["retimed"])
        self.assertAlmostEqual(tr["sting_fps"], 60.0)
        self.assertEqual(tr["out_frames"], [8, 23])


class TestReviewPlan(AssembleFixtures):
    def test_transitions_overlapping_on_a_short_item_are_rejected(self):
        items = [{"id": "a", "type": "media", "path": str(self.c30), "in": 0, "out": 0.5},
                 {"id": "m", "type": "media", "path": str(self.c30), "in": 0, "out": 0.1},  # 3 frames
                 {"id": "b", "type": "media", "path": str(self.c30), "in": 1.0, "out": 1.5}]
        for trs in ([{"between": ["a", "m"], "type": "dip", "frames": 6},
                     {"between": ["m", "b"], "type": "dip", "frames": 6}],
                    [{"between": ["a", "m"], "type": "sting", "video": str(self.sting_dir), "cut_frame": 2},
                     {"between": ["m", "b"], "type": "dip", "frames": 4}]):
            out = self.tmp / "ovl.mp4"
            with self.assertRaises(ValidationError) as cm:
                assemble(self.rundown(items, trs), out)
            self.assertTrue(any("overlap" in p and "'m'" in p for p in cm.exception.problems), cm.exception.problems)
            self.assertFalse(out.exists())

    def test_validate_only_runs_the_media_checks(self):
        import contextlib
        import io
        from starforge.edit.assemble import main
        rd = self.rundown([{"id": "a", "type": "media", "path": "c30.mp4", "in": 0, "out": 5.0},
                           {"id": "b", "type": "media", "path": "c30.mp4", "in": 0, "out": 0.5}],
                          [{"between": ["a", "b"], "type": "dip", "frames": 20}])
        bad = self.tmp / "rd_bad.json"
        bad.write_text(json.dumps(rd), encoding="utf-8")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main([str(bad), "--validate-only"]), 2)
        self.assertIn("beyond the clip duration", err.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main([str(self.tmp / "main.json"), "--validate-only"]), 0)
        self.assertIn("102 frames", out.getvalue())

    def test_failure_mid_encode_keeps_the_real_error_and_cleans_up(self):
        class Boom(Exception):
            pass

        def progress(done, total):
            if done == 5:
                raise Boom("stop")

        before = {p.name for p in Path(tempfile.gettempdir()).glob("sf_assemble_*")}
        out = self.tmp / "boom" / "o.mp4"
        with self.assertRaises(Boom):
            assemble(self.rundown([{"id": "a", "type": "media", "path": str(self.c30), "out": 1.0}]), out,
                     progress=progress)
        after = {p.name for p in Path(tempfile.gettempdir()).glob("sf_assemble_*")}
        self.assertEqual(after - before, set())  # temp dir (mix WAVs, error log) removed
        self.assertEqual(list(out.parent.iterdir()), [])  # no output, no partial

    def test_corrupt_png_in_a_sting_fails_validation(self):
        d = self.tmp / "sting_bad"
        shutil.copytree(self.sting_dir, d)
        (d / "sting_006.png").write_bytes(b"not a png at all")
        rd = self.rundown([{"id": "a", "type": "media", "path": str(self.c30), "in": 0, "out": 0.5},
                           {"id": "b", "type": "media", "path": str(self.c30), "in": 1.0, "out": 1.5}],
                          [{"between": ["a", "b"], "type": "sting", "video": str(d), "cut_frame": 3}])
        with self.assertRaises(ValidationError) as cm:
            assemble(rd, self.tmp / "bad_sting.mp4")
        self.assertIn("sting_006.png", "\n".join(cm.exception.problems))


class TestReviewAudio(AssembleFixtures):
    def test_audio_shorter_than_still_fades_where_it_ends(self):
        rd = self.rundown([{"id": "c", "type": "still", "path": str(self.tmp / "card.png"), "duration": 1.0,
                            "audio": str(self.tmp / "card_tone.wav")}])  # 0.5 s tone ending on a peak
        out = self.tmp / "short_audio" / "o.mp4"
        assemble(rd, out)
        audio = load_audio(out)
        jumps = np.abs(np.diff(audio[:, 0]))
        steady = float(np.percentile(jumps[4800:19200], 99.9))
        local = float(jumps[24000 - 2400:24000 + 2400].max())
        self.assertLess(local, steady * 2.5 + 1e-3, (local, steady))

    @unittest.skipUnless(has_encoder("libmp3lame"), "needs FFmpeg's libmp3lame encoder")
    def test_mp3_encoder_delay_is_not_added_to_placement(self):
        sr = 48000
        x = np.zeros((2 * sr, 2), np.float32)
        x[sr:sr + 48] = 0.8  # click at exactly 1.000 s
        x += (0.05 * np.sin(2 * np.pi * 300 * np.arange(2 * sr) / sr)).astype(np.float32)[:, None]
        sf.write(str(self.tmp / "click.wav"), x, sr, subtype="FLOAT")
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(self.tmp / "click.wav"),
                        "-c:a", "libmp3lame", "-b:a", "192k", str(self.tmp / "click.mp3")], check=True)
        for ext in ("wav", "mp3"):
            out = self.tmp / "mp3" / f"o_{ext}.mp4"
            assemble(self.rundown([{"id": "a", "type": "still", "path": str(self.tmp / "card.png"), "duration": 2.0,
                                    "audio": str(self.tmp / f"click.{ext}")}]), out)
            self.assertAlmostEqual(onset(load_audio(out)), 1.0, delta=0.0006, msg=ext)

    def test_encoded_true_peak_is_enforced_and_misses_are_reported(self):
        t = np.arange(3 * 48000) / 48000
        sq = (0.5 * np.sign(np.sin(2 * np.pi * 1000 * t))).astype(np.float32)  # AAC rings on this (Gibbs)
        sf.write(str(self.tmp / "square.wav"), np.stack([sq, sq], 1), 48000, subtype="FLOAT")
        rd = self.rundown([{"id": "a", "type": "still", "path": str(self.tmp / "card.png"), "duration": 3.0,
                            "audio": str(self.tmp / "square.wav")}], audio={"target_lufs": -5.0, "true_peak_db": -6.0})
        rep = assemble(rd, self.tmp / "sq" / "o.mp4")
        lo = rep["audio"]["loudness"]
        self.assertGreater(len(lo["encode_passes"]), 1)  # the first encode overshot the ceiling
        self.assertGreater(lo["encode_passes"][0]["true_peak_dbtp"], -6.0)
        self.assertLessEqual(lo["after_output"]["true_peak_dbtp"], -6.0 + 0.05)
        # -5 LUFS under a -6 dBTP ceiling cannot be met: reported, not printed as a success
        self.assertTrue(any("target" in w for w in rep["loudness_warnings"]), rep["loudness_warnings"])
        on_disk = json.loads((self.tmp / "sq" / "o.report.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["loudness_warnings"], rep["loudness_warnings"])

    def test_no_warnings_when_targets_are_met(self):
        self.assertEqual(self.main_report["loudness_warnings"], [])
