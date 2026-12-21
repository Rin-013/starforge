"""Starforge replay / telestrator engine tests (synthetic numbered-frame fixtures)."""
from __future__ import annotations

import hashlib
import math
import shutil
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np


from starforge.replay.clip import Clip, ClipError  # noqa: E402
from starforge.replay.cues import CueError, resolve_cues  # noqa: E402
from starforge.replay.fixtures import make_clip, marker_pos, read_barcode  # noqa: E402
from starforge.replay.render import ProgramRenderer  # noqa: E402
from starforge.replay.timeline import Timeline, ValidationError, validate_events  # noqa: E402
from starforge.replay import audio as audio_mod  # noqa: E402
from starforge.telestrator.draw import Viewport, fit_rect, partial  # noqa: E402

THEME = {"navy": "#101B2C", "shield": "#17283E", "gold": "#C5A56A", "white": "#F4F4F4",
         "short_name": "TEST", "bug_label": "REPLAY"}
FPS = 30
N = 150  # 5 s fixture


def frame_times(n=N, fps=FPS):
    return [Fraction(i, fps) for i in range(n)]


def tl(events, n=N):
    ev = validate_events(events, clip_duration=n / FPS)
    return Timeline(ev, frame_times(n), Fraction(n, FPS))


class Fixtures(unittest.TestCase):
    tmp: Path

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="sf_replay_"))
        cls.cfr = make_clip(cls.tmp / "cfr.mp4", frames=N, fps=FPS)
        cls.vfr = make_clip(cls.tmp / "vfr.mp4", frames=90, fps=FPS, vfr=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)


class TestTimelineClock(unittest.TestCase):
    def test_autoplay_1x_maps_frames_one_to_one(self):
        t = tl([])
        for k in range(N):
            self.assertEqual(t.playback(Fraction(k, FPS)).frame_index, k)

    def test_pause_holds_frame(self):
        t = tl([{"id": "p", "at": 1.0, "type": "pause"}])
        held = {t.playback(Fraction(k, FPS)).frame_index for k in range(30, 120)}
        self.assertEqual(held, {30})
        self.assertEqual(t.playback(2.0).status, "paused")

    def test_seek_changes_source_not_output(self):
        t = tl([{"id": "s", "at": 1.0, "type": "seek", "source_time": 4.0},
                {"id": "p", "at": 1.0, "type": "pause"}])
        self.assertEqual(t.playback(1.0).frame_index, 120)
        self.assertEqual(t.playback(3.0).frame_index, 120)

    def test_quarter_speed_replay_repeats_each_frame_four_times(self):
        t = tl([{"id": "r", "at": 1.0, "type": "replay", "start": 2.0, "end": 3.0, "speed": 0.25}])
        idx = [t.playback(1 + Fraction(k, FPS)).frame_index for k in range(120)]
        self.assertEqual(idx, [60 + k // 4 for k in range(120)])
        self.assertTrue(all(t.playback(1 + Fraction(k, FPS)).status == "replay" for k in range(120)))

    def test_half_speed_replay(self):
        t = tl([{"id": "r", "at": 0.5, "type": "replay", "start": 1.0, "end": 2.0, "speed": 0.5}])
        idx = [t.playback(Fraction(1, 2) + Fraction(k, FPS)).frame_index for k in range(60)]
        self.assertEqual(idx, [30 + k // 2 for k in range(60)])

    def test_replay_end_state_paused_holds_last_frame_of_range(self):
        t = tl([{"id": "r", "at": 0, "type": "replay", "start": 1.0, "end": 1.5, "speed": 0.5, "end_state": "paused"}])
        # range is 15 frames (30..44) at 0.5x -> 1.0 s; afterwards hold frame 44
        self.assertEqual(t.playback(Fraction(29, FPS)).frame_index, 44)
        self.assertEqual(t.playback(1.0).frame_index, 44)
        self.assertEqual(t.playback(3.0).frame_index, 44)
        self.assertEqual(t.playback(3.0).status, "paused")

    def test_replay_end_state_loop_and_play(self):
        loop = tl([{"id": "r", "at": 0, "type": "replay", "start": 1.0, "end": 2.0, "speed": 1, "end_state": "loop"}])
        self.assertEqual(loop.playback(1.0).frame_index, 30)
        self.assertEqual(loop.playback(Fraction(35, FPS)).frame_index, 35)
        play = tl([{"id": "r", "at": 0, "type": "replay", "start": 1.0, "end": 2.0, "speed": 0.5, "end_state": "play"}])
        self.assertEqual(play.playback(2.0).frame_index, 60)
        self.assertEqual(play.playback(2.5).frame_index, 75)
        self.assertEqual(play.playback(2.5).status, "live")

    def test_frame_step(self):
        t = tl([{"id": "p", "at": 1.0, "type": "pause"}, {"id": "s", "at": 1.5, "type": "step", "frames": -3}])
        self.assertEqual(t.playback(1.4).frame_index, 30)
        self.assertEqual(t.playback(1.6).frame_index, 27)

    def test_end_of_clip_holds_last_frame(self):
        t = tl([])
        self.assertEqual(t.playback(9.0).frame_index, N - 1)
        self.assertEqual(t.playback(9.0).status, "ended")

    def test_equal_timestamps_use_list_order(self):
        a = tl([{"id": "s", "at": 1.0, "type": "seek", "source_time": 4.0}, {"id": "p", "at": 1.0, "type": "pause"}])
        b = tl([{"id": "p", "at": 1.0, "type": "pause"}, {"id": "s", "at": 1.0, "type": "seek", "source_time": 4.0}])
        self.assertEqual(a.playback(2.0).frame_index, 120)  # seek then pause: hold 4.0
        self.assertEqual(b.playback(2.0).frame_index, 120)  # pause then seek: paused clock moves to 4.0
        self.assertEqual(a.playback(2.0).status, "paused")

    def test_out_of_order_input_is_sorted_deterministically(self):
        ev = [{"id": "late", "at": 2.0, "type": "pause"}, {"id": "early", "at": 0.5, "type": "seek", "source_time": 3.0}]
        t = tl(ev)
        self.assertEqual(t.playback(1.0).frame_index, 105)   # 3.0 + 0.5 s of play
        self.assertEqual(t.playback(3.0).frame_index, 135)   # paused at 2.0 -> source 4.5


class TestValidation(unittest.TestCase):
    def bad(self, events, needle):
        with self.assertRaises(ValidationError) as cm:
            validate_events(events, clip_duration=5.0)
        self.assertIn(needle, str(cm.exception))

    def test_empty_is_valid(self):
        self.assertEqual(validate_events([], clip_duration=5.0), [])

    def test_rejections(self):
        self.bad([{"id": "x", "at": 0, "type": "explode"}], "unknown type")
        self.bad([{"id": "x", "at": float("nan"), "type": "pause"}], "finite")
        self.bad([{"id": "x", "at": 0, "type": "seek", "source_time": 9}], "beyond clip duration")
        self.bad([{"id": "x", "at": 0, "type": "replay", "start": 2, "end": 1}], "end must be after start")
        self.bad([{"id": "x", "at": 0, "type": "replay", "start": 0, "end": 1, "speed": 0.3}], "not in allowed")
        self.bad([{"id": "x", "at": 0, "type": "circle", "center": [1.4, 0.2], "radius": 0.1}], "center")
        self.bad([{"id": "x", "at": 0, "type": "arrow", "from": [0, 0], "to": [0.5, "a"]}], "to must be")
        self.bad([{"id": "x", "at": 0, "type": "circle", "center": [0.4, 0.4], "radius": 0.1, "color": "yellow"}], "color")
        self.bad([{"id": "x", "at": 0, "type": "freehand", "points": [[0.1, 0.1]] * 2001}], "exceeds")
        self.bad([{"id": "x", "at": 0, "type": "pause"}, {"id": "x", "at": 1, "type": "pause"}], "duplicate id")
        self.bad([{"id": "x", "at": 0, "type": "erase", "target": "nope"}], "does not exist")
        self.bad([{"id": "x", "at": {"cue": "c1"}, "type": "pause"}], "unresolved cue")
        self.bad([{"id": "x", "at": 0, "type": "label", "position": [0.5, 0.5], "text": ""}], "text")


class TestAnnotationState(unittest.TestCase):
    def test_reveal_progress_and_clear(self):
        t = tl([{"id": "c", "at": 1.0, "type": "circle", "center": [0.5, 0.5], "radius": 0.1, "draw_duration": 0.6},
                {"id": "k", "at": 3.0, "type": "clear", "layer": "analysis", "fade": 0}])
        self.assertEqual(t.drawings(0.99), [])
        self.assertAlmostEqual(t.drawings(1.3)[0][1], 0.5, places=6)
        self.assertEqual(t.drawings(2.0)[0][1], 1.0)
        self.assertEqual(t.drawings(3.0), [])

    def test_clear_other_layer_keeps_drawing_and_erase_by_id(self):
        t = tl([{"id": "a", "at": 0, "type": "cross", "center": [0.2, 0.2], "layer": "keep"},
                {"id": "b", "at": 0, "type": "cross", "center": [0.6, 0.6]},
                {"id": "k", "at": 1, "type": "clear", "layer": "analysis", "fade": 0},
                {"id": "e", "at": 2, "type": "erase", "target": "a"}])
        self.assertEqual([d["id"] for d, _, _ in t.drawings(1.5)], ["a"])
        self.assertEqual(t.drawings(2.5), [])

    def test_partial_polyline_length(self):
        poly = np.array([[0, 0], [10, 0], [10, 10]], float)
        p = partial(poly, 0.75)
        self.assertTrue(np.allclose(p[-1], [10, 5]))


class TestCoordinates(unittest.TestCase):
    def test_landscape_letterbox_and_portrait_crop(self):
        # 16:9 source into a 4:3 area -> letterboxed vertically
        rect = fit_rect(1920, 1080, (0, 0, 1440, 1080))
        self.assertAlmostEqual(rect[3], 810)
        self.assertAlmostEqual(rect[1], 135)
        vp = Viewport(rect)
        self.assertEqual(vp.to_px(0.5, 0.5), (720.0, 540.0))
        # portrait band with a crop of the source's middle third
        vp2 = Viewport((0, 432, 1080, 1080), crop=(1 / 3, 0, 1 / 3, 1))
        x, y = vp2.to_px(0.5, 0.25)
        self.assertAlmostEqual(x, 540)
        self.assertAlmostEqual(y, 432 + 270)


class TestClipDecoding(Fixtures):
    def test_frame_accurate_random_access(self):
        c = Clip(self.cfr)
        self.assertEqual(c.frame_count, N)
        rng = np.random.default_rng(3)
        for i in list(rng.integers(0, N, 60)) + [N - 1, 0, 75, 74, 73]:
            self.assertEqual(read_barcode(c.frame(int(i))), int(i))

    def test_vfr_uses_real_timestamps(self):
        c = Clip(self.vfr)
        self.assertTrue(c.is_vfr)
        self.assertEqual(c.frame_times[2], Fraction(3, 30))  # 1/30 then 2/30 durations
        self.assertEqual(read_barcode(c.frame_at(Fraction(31, 300))), 2)

    def test_missing_clip(self):
        with self.assertRaises(ClipError):
            Clip(self.tmp / "nope.mp4")


class TestCues(unittest.TestCase):
    TABLE = {"c1": {"start": 10.0, "end": 12.0, "words": [
        {"word": "Look", "start": 10.1, "end": 10.3}, {"word": "at", "start": 10.3, "end": 10.4},
        {"word": "the", "start": 10.4, "end": 10.5}, {"word": "wall.", "start": 10.5, "end": 10.9}]}}

    def test_word_phrase_and_edges(self):
        ev = resolve_cues([
            {"id": "a", "type": "pause", "at": {"cue": "c1"}},
            {"id": "b", "type": "pause", "at": {"cue": "c1", "word": 3, "offset": -0.05}},
            {"id": "c", "type": "pause", "at": {"cue": "c1", "phrase": "the wall", "edge": "end"}},
            {"id": "d", "type": "pause", "at": {"cue": "c1", "edge": "end"}}], self.TABLE)
        self.assertEqual([e["at"] for e in ev], [10.0, 10.45, 10.9, 12.0])

    def test_missing_cue_or_phrase(self):
        with self.assertRaises(CueError):
            resolve_cues([{"id": "a", "type": "pause", "at": {"cue": "zz"}}], self.TABLE)
        with self.assertRaises(CueError):
            resolve_cues([{"id": "a", "type": "pause", "at": {"cue": "c1", "phrase": "the door"}}], self.TABLE)


class TestRender(Fixtures):
    PROGRAM_EVENTS = [
        {"id": "e1", "at": 1.0, "type": "pause"},
        {"id": "e2", "at": 1.2, "type": "circle", "center": [0.5, 0.5], "radius": 0.08, "draw_duration": 0.5},
        {"id": "e3", "at": 2.0, "type": "replay", "start": 0.5, "end": 1.0, "speed": 0.25, "end_state": "paused"},
        {"id": "e4", "at": 2.0, "type": "clear", "fade": 0},
    ]

    def renderer(self, layout="fullscreen", size=(640, 360), chrome=True):
        prog = {"clip": {"id": "fixture", "path": str(self.cfr)}, "duration": 4.5, "events": self.PROGRAM_EVENTS}
        return ProgramRenderer(prog, theme=THEME, layout=layout, size=size, fps=FPS, chrome=chrome)

    def test_rendered_frames_show_expected_source_frames_and_annotation_timing(self):
        r = self.renderer(chrome=False)  # broadcast chrome would cover the barcode strip
        expect = {0: 0, 15: 15, 30: 30, 45: 30, 59: 30, 60: 15, 63: 15, 64: 16, 120: 29, 134: 29}
        for n, src in expect.items():
            frame, pb, vp = r.frame_at(n)
            self.assertEqual(pb.frame_index, src, f"output frame {n}")
            self.assertEqual(read_barcode(frame, tuple(int(round(v)) for v in r.content_rect(r.crop0))), src)
        # circle drawn starting at 1.2 s (frame 36): nothing at 35, stroke pixels by 37
        cx, cy = r.frame_at(0)[2].to_px(0.5, 0.42)  # near the top of the circle stroke start region
        before = r.frame_at(35)[0]
        after = r.frame_at(52)[0]
        yellow = lambda f: int(((f[..., 0] > 200) & (f[..., 1] > 170) & (f[..., 2] < 90)).sum())  # noqa: E731
        self.assertEqual(yellow(before), 0)
        self.assertGreater(yellow(after), 200)
        self.assertEqual(yellow(r.frame_at(61)[0]), 0)  # cleared at 2.0 s

    def test_portrait_layout_maps_marker(self):
        r = self.renderer(layout="portrait", size=(360, 640))
        frame, pb, vp = r.frame_at(29)  # marker is inside the centred 9:16 crop by frame 29
        self.assertEqual(pb.frame_index, 29)
        mx, my = marker_pos(29, N)
        x, y = vp.to_px(mx, my)
        px = frame[int(y), int(x)]
        self.assertGreater(int(px[0]), 180)  # red marker sits under the mapped point
        self.assertLess(int(px[1]), 120)

    def test_repeat_render_is_deterministic_and_audio_has_no_clicks(self):
        hashes = []
        for _ in range(2):
            r = self.renderer()
            h = hashlib.sha256()
            for n in range(0, 135, 7):
                h.update(r.frame_at(n)[0].tobytes())
            hashes.append(h.hexdigest())
        self.assertEqual(hashes[0], hashes[1])
        r = self.renderer()
        from starforge.replay.clip import load_audio
        src = load_audio(self.cfr)
        out = audio_mod.build_source_audio(r.timeline, src, duration=r.duration, fps=FPS)
        jumps = np.abs(np.diff(out[:, 0]))
        self.assertLess(float(jumps.max()), 0.05)          # 440 Hz @0.25 amp steps <= ~0.015; clicks would be big
        self.assertLess(float(np.abs(out[int(1.5 * 48000):int(1.9 * 48000)]).max()), 1e-4)  # paused -> silence

    def test_full_encode_writes_report_and_refuses_overwrite(self):
        r = self.renderer()
        out = self.tmp / "out" / "m2.mp4"
        rep = r.render(out, audio=True)
        self.assertTrue(out.is_file())
        self.assertEqual(rep["frames"], 135)
        with self.assertRaises(FileExistsError):
            self.renderer().render(out)
        c = Clip(out)
        self.assertEqual(c.frame_count, 135)


if __name__ == "__main__":
    unittest.main()
