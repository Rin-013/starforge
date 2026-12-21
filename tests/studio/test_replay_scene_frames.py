"""Scene replay programs on the stage backend.

A scene's ``tracks.replay`` program anchors its events with scene time refs ('L16.word:ball',
'marker:slow_end+0.1', cue dicts), and the stage backend plays a replay on a set screen only as an
exported ``starforge.replay_frames/1`` bundle (``overlays.replay`` frame feeds). Nothing connected the two:
the compiled render doc carried the raw program, the stage renderer ignored it without a word, and the
replay wall showed the set's default loop in every newsroom scene. Now:

* ``spec.compile.resolve_replay_program`` resolves a scene program's events against the real line timing and
  recognized words (word refs on the word's END by default, the telestrator convention; misheard anchors
  placed by script alignment with ``W_TIME_REF_WORD_ALIGNED``) on the program's own clock;
* a replay cue's ``frames`` (the exported bundle's index.json) compiles to a frame-feed overlay entry
  (start/end/fps/screen/frames_dir/index) that ``starforge.stage.replay_feed`` accepts;
* compiling for the stage backend warns ``W_BACKEND_UNSUPPORTED`` for a replay program without ``frames``;
* the validator reports a ``frames`` file that does not exist (``E_REPLAY_INDEX``);
* broadcast graphics stay in the compiled doc for the compositing stage (``starforge.broadcast.composite``);
* a seek to a frame time stored with 6 decimals (f1132 = 37.733333 s, a hair before 1132/30) shows that frame,
  not the one before (``Timeline.snap``).

Synthetic bundles go to a fresh ``output/.starforge/tests/replay_scene_frames/<run>/``.
"""
from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path

from starforge.project import ENGINE, ROOT

from starforge import api  # noqa: E402
from starforge.spec import SpecError  # noqa: E402
from starforge.spec import compile as cp  # noqa: E402
from starforge.stage import replay_feed as RF  # noqa: E402

RUN_REL = "output/.starforge/tests/replay_scene_frames/" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
CLIP = "shows/demo_sports/clips/incoming/demo/clip.mp4"


def words(start, text, step=0.3):
    return [{"word": w, "start": round(start + step * k, 6), "end": round(start + step * k + 0.25, 6)}
            for k, w in enumerate(text.split())]


def scene(replay_at=0, frames=None) -> dict:
    """Two timed lines (as in a plan's scene.resolved.json) and an embedded replay program on scene refs."""
    l1 = "Hold it there and mark the ball"
    l2 = "Slowly now watch the feet then back"
    cue = {"at": replay_at, "layout": "monitor",
           "program": {"schema_version": 1, "show": "demo_sports", "clip": {"id": "c", "path": CLIP}, "start_source": 6.5,
                       "autoplay": True, "events": [
                           {"id": "credit", "at": 0, "type": "label", "position": [0.1, 0.9], "text": "credit"},
                           {"id": "freeze", "at": "L1.word:there", "type": "pause"},
                           {"id": "ring", "at": "L1.word:ball", "type": "circle", "center": [0.5, 0.5],
                            "radius": [0.1, 0.1]},
                           {"id": "slow", "at": {"cue": "L2", "phrase": "the feet", "edge": "end"},
                            "type": "replay", "start": 9.0, "end": 9.5, "speed": 0.25},
                           {"id": "back", "at": "marker:slow_end+0.1", "type": "seek", "source_time": 9.0},
                           {"id": "start_l2", "at": "L2.start", "type": "pause"}]}}
    if frames:
        cue["frames"] = frames
    return {"schema": "starforge.scene/1", "id": "replay-frames-test", "rev": 0, "show": "demo_sports", "fps": 30,
            "cast": [{"id": "ada", "presenter": "ada", "avatar": "ada@v1", "mark": "seat_left",
                      "voice": "profile"}],
            "markers": {"slow_end": {"at": {"cue": "L2", "phrase": "the feet", "edge": "end", "offset": 2.0}}},
            "lines": [{"id": "L1", "speaker": "ada", "text": l1,
                       "timing": {"start": 1.0, "duration": 2.4, "words": words(1.0, l1)}},
                      {"id": "L2", "speaker": "ada", "text": l2,
                       "timing": {"start": 4.0, "duration": 2.4, "words": words(4.0, l2)}}],
            "tracks": {"replay": [cue]}, "duration": 10.0}


def make_bundle(n=12, fps=4) -> str:
    """A tiny valid frame bundle; returns its project-relative index.json."""
    from PIL import Image
    rel = f"{RUN_REL}/b{len(list((ROOT / RUN_REL).iterdir()))}"
    out = ROOT / rel
    (out / "frames").mkdir(parents=True)
    frames = []
    for k in range(n):
        p = out / "frames" / f"{k:06d}.png"
        Image.new("RGB", (8, 4), (10 * k, 80, 160)).save(p)
        frames.append({"frame": k, "time": k / fps, "file": f"frames/{k:06d}.png",
                       "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "source_frame": k,
                       "source_time": k / fps, "status": "paused", "speed": 0.0, "drawings": []})
    idx = {"schema": RF.SCHEMA, "ok": True, "timebase": "program_seconds", "fps": fps, "frame_count": n,
           "duration": n / fps, "width": 8, "height": 4, "frames_dir": "frames", "first_index": 0,
           "frame_pattern": "%06d.png", "layout": "monitor", "screen": "replay", "frames": frames}
    (out / "index.json").write_text(json.dumps(idx), encoding="utf-8")
    return f"{rel}/index.json"


def setUpModule():
    (ROOT / RUN_REL).mkdir(parents=True, exist_ok=False)


class ResolveReplayProgramTests(unittest.TestCase):
    def ats(self, prog):
        return {e["id"]: e["at"] for e in prog["events"]}

    def test_word_refs_land_on_word_end_by_default(self):
        prog = cp.resolve_replay_program(scene())
        at = self.ats(prog)
        # 'there' is word 3 of L1 (start 1.6, end 1.85); 'ball' is word 7 (2.8, 3.05)
        self.assertEqual((at["freeze"], at["ring"]), (1.85, 3.05))
        self.assertEqual(at["credit"], 0)
        self.assertEqual(at["start_l2"], 4.0)                       # line edges keep their edge
        self.assertEqual(at["slow"], 5.45)                          # explicit dict edge: end of 'feet'
        self.assertEqual(at["back"], 7.55)                          # marker (+2.0) and offset (+0.1)
        self.assertEqual(prog["duration"], 10.0)
        self.assertEqual(prog["scene_start"], 0.0)
        self.assertEqual(next(e for e in prog["events"] if e["id"] == "ring")["scene_ref"], "L1.word:ball")
        start = self.ats(cp.resolve_replay_program(scene(), word_edge="start"))
        self.assertEqual((start["freeze"], start["ring"], start["slow"]), (1.6, 2.8, 5.45))

    def test_program_clock_starts_at_the_cue(self):
        prog = cp.resolve_replay_program(scene(replay_at="L1.start"))
        at = self.ats(prog)
        self.assertEqual((at["freeze"], at["start_l2"], prog["scene_start"], prog["duration"]), (0.85, 3.0, 1.0, 9.0))

    def test_unresolvable_and_early_refs_raise(self):
        doc = scene()
        doc["tracks"]["replay"][0]["program"]["events"][1]["at"] = "L1.word:goalpost"
        with self.assertRaises(SpecError) as cm:
            cp.resolve_replay_program(doc)
        self.assertIn("E_TIME_REF_UNRESOLVED", str(cm.exception.issues if hasattr(cm.exception, "issues") else cm.exception))
        doc = scene(replay_at="L2.start")
        with self.assertRaises(SpecError):
            cp.resolve_replay_program(doc)   # 'L1.word:there' is before the replay starts

    def test_misheard_anchor_is_aligned_and_reported(self):
        doc = scene()
        doc["lines"][0]["timing"]["words"][6]["word"] = "bowl"       # 'ball' heard as 'bowl'
        report = []
        at = self.ats(cp.resolve_replay_program(doc, report=report))
        self.assertEqual(at["ring"], 3.05)
        self.assertEqual([i["code"] for i in report], ["W_TIME_REF_WORD_ALIGNED"])

    def test_original_scene_is_not_changed(self):
        doc = scene()
        before = copy.deepcopy(doc)
        cp.resolve_replay_program(doc)
        self.assertEqual(doc, before)

    def test_exported_frames_follow_the_resolved_times(self):
        from starforge.replay.render import ProgramRenderer
        theme = {"font": "tools/fonts/demo.ttf", "navy": "#101B2C", "gold": "#C5A56A",
                 "white": "#F4F4F4", "annotation": "#FACC15", "short_name": "T", "bug_label": "REPLAY"}
        r = ProgramRenderer(cp.resolve_replay_program(scene()), theme=theme, layout="monitor", size=(64, 36), fps=10)
        try:
            self.assertEqual(r.duration, 10.0)
            self.assertEqual(r.timeline.playback(Fraction(18, 10)).status, "live")
            self.assertEqual(r.timeline.playback(Fraction(19, 10)).status, "paused")
            ids = lambda t: [d["id"] for d, _, _ in r.timeline.drawings(Fraction(t, 10))]  # noqa: E731
            self.assertEqual((ids(30), ids(31)), (["credit"], ["credit", "ring"]))
        finally:
            r.clip.close()


class SeekSnapTests(unittest.TestCase):
    def test_six_decimal_frame_times_land_on_their_frame(self):
        from starforge.replay.timeline import Timeline, validate_events
        ft = [Fraction(i, 30) for i in range(1316)]
        ev = validate_events([{"id": "a", "at": 0, "type": "seek", "source_time": 37.733333},
                              {"id": "p", "at": 0, "type": "pause"},
                              {"id": "f", "at": 1, "type": "step", "frames": 1},
                              {"id": "b", "at": 2, "type": "step", "frames": -1},
                              {"id": "k", "at": 3, "type": "seek", "source_time": 37.066667},
                              {"id": "h", "at": 4, "type": "seek", "source_time": 37.75},
                              {"id": "r", "at": 5, "type": "replay", "start": 9.0, "end": 11.25, "speed": 0.5}],
                             clip_duration=43.8)
        tl = Timeline(ev, ft, Fraction(1316, 30), start_source=Fraction(6.5), autoplay=False)
        frames = [tl.playback(Fraction(x)).frame_index for x in ("0.5", "1.5", "2.5", "3.5", "4.5", "5", "9.6")]
        self.assertEqual(frames, [1132, 1133, 1132, 1112, 1132, 270, 337])   # 37.75 s is between 1132 and 1133
        self.assertEqual(tl.snap(Fraction("37.7333")), Fraction("37.7333"))  # 33 us away: not snapped


class ReplayFramesCompileTests(unittest.TestCase):
    def test_frames_become_a_frame_feed_the_stage_accepts(self):
        index = make_bundle()
        report = []
        doc = cp.to_render_doc(scene(replay_at=1.5, frames=index), width=640, height=360, report=report,
                               vocab={}, backend="stage")
        (e,) = doc["overlays"]["replay"]
        rel = index.rsplit("/", 1)[0]
        self.assertEqual({k: e[k] for k in ("start", "end", "fps", "screen", "frames_dir", "index")},
                         {"start": 1.5, "end": 4.5, "fps": 4, "screen": "replay", "frames_dir": f"{rel}/frames",
                          "index": index})
        self.assertIn("program", e)
        self.assertNotIn("W_BACKEND_UNSUPPORTED", [i["code"] for i in report])
        feeds, issues = RF.load_feeds(doc, root=ROOT, screens={"replay"})
        self.assertEqual(issues, [])
        self.assertEqual(len(feeds), 1)

    def test_screen_override(self):
        doc = scene(frames=make_bundle())
        doc["tracks"]["replay"][0]["screen"] = "backdrop"
        out = cp.to_render_doc(doc, vocab={}, backend="stage")
        self.assertEqual(out["overlays"]["replay"][0]["screen"], "backdrop")

    def test_stage_warns_for_a_program_without_frames(self):
        report = []
        cp.to_render_doc(scene(), vocab={}, backend="stage", report=report)
        w = [i for i in report if i["code"] == "W_BACKEND_UNSUPPORTED"]
        self.assertEqual([i["path"] for i in w], ["/tracks/replay/0"])
        report = []
        cp.to_render_doc(scene(), vocab={}, backend="legacy", report=report)
        self.assertNotIn("/tracks/replay/0", [i["path"] for i in report])

    def test_graphics_are_kept_for_compositing(self):
        doc = scene(frames=make_bundle())
        doc["tracks"]["graphics"] = [{"at": "L1.start", "type": "lower_third", "presenter": "ada"}]
        for backend in ("stage", "legacy"):
            report = []
            out = cp.to_render_doc(doc, vocab={}, backend=backend, report=report)
            self.assertNotIn(("W_BACKEND_UNSUPPORTED", "/tracks/graphics"), [(i["code"], i["path"]) for i in report])
            self.assertEqual(len(out["overlays"]["graphics"]), 1)

    def test_unreadable_or_wrong_bundle_is_an_error(self):
        with self.assertRaises(SpecError):
            cp.to_render_doc(scene(frames=f"{RUN_REL}/missing/index.json"), vocab={}, backend="stage")
        bad = ROOT / RUN_REL / "bad.json"
        bad.write_text(json.dumps({"schema": "something/1"}), encoding="utf-8")
        with self.assertRaises(SpecError):
            cp.to_render_doc(scene(frames=f"{RUN_REL}/bad.json"), vocab={}, backend="stage")

    def test_validator_reports_a_missing_bundle_and_schema_lists_frames(self):
        doc = scene(frames=f"{RUN_REL}/missing/index.json")
        r = api.validate_scene(doc, level="refs")
        self.assertIn(("E_REPLAY_INDEX", "/tracks/replay/0/frames"),
                      [(i["code"], i["path"]) for i in r["issues"]])
        doc = scene(frames=make_bundle())
        r = api.validate_scene(doc, level="refs")
        self.assertNotIn("/tracks/replay/0/frames", [i["path"] for i in r["issues"]])
        sch = json.loads((ENGINE / "schemas/scene.schema.json").read_text(encoding="utf-8"))
        self.assertIn("frames", sch["$defs"]["ReplayCue"]["properties"])
        self.assertIn("screen", sch["$defs"]["ReplayCue"]["properties"])


if __name__ == "__main__":
    unittest.main()
