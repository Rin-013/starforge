"""Engine fixes from a director's review of a finished episode.

* ``insert_screen``: a generic shot type that frames a screen of the scene's stage set (the replay wall). The
  stage renderer could already frame a screen; nothing upstream could ask for it (``insert_prop`` wants a prop
  id, so the replay wall was never on camera and no telestrator cue could be read). The validator checks the
  subject against the stage set's screens, compile names the stage camera ``insert_<screen>``, and the framing
  solver frames a screen square-on and whole (never a tighter, cropping variant).
* Shot policy rules (``starforge/plan/shot_rules.json``; all off by default): ``replay_insert`` cuts to the screen
  while a replay program on it seeks / freezes / slows / draws, then back to the speaker; ``overlap.pair_shot``
  frames the two people talking over each other; ``reaction`` breaks long singles with a listener shot. The
  policy also no longer swallows a cut back to the same shot when an authored lock cut away in between.
* ``replay`` events take ``sync: {source_time, at}``: the replay's start is solved on the real voice so a source
  moment lands on a word (the ball used to arrive 2 s after its word was said).
* Telestrator labels take ``align`` and ``size``; ``W_REPLAY_LABEL_OVERLAP`` reports a label under the replay
  chrome or the clip's declared HUD (``clip.hud_regions``) - a tag was once covered to its first two letters.
* ``starforge.broadcast.composite``: the compositing stage that draws scene graphics (lower thirds, title cards,
  score card, rankings) over rendered frames; render_preview / render_final run it after Blender.
"""
from __future__ import annotations

import copy
import json
import shutil
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from starforge.project import ROOT

from starforge import api  # noqa: E402
from starforge.plan import pipeline, shots  # noqa: E402
from starforge.registry import cameras as cams  # noqa: E402
from starforge.spec import SpecError  # noqa: E402
from starforge.spec import compile as cp  # noqa: E402
from starforge.stage import framing, moves  # noqa: E402

import hermetic  # noqa: E402

SPORTS_SET = "shows/demo_sports/stage/set.json"
CLIP = "shows/demo_sports/clips/incoming/demo/clip.mp4"
RUN_REL = "output/.starforge/tests/director_review/" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
_PIN = hermetic.pin(presenters="baseline")


def setUpModule():
    _PIN.start()


def tearDownModule():
    _PIN.stop()


def words(start, text, step=0.3):
    return [{"word": w, "start": round(start + step * k, 6), "end": round(start + step * k + 0.25, 6)}
            for k, w in enumerate(text.split())]


def stage_scene(**over) -> dict:
    d = {"schema": "starforge.scene/1", "id": "review-fixes", "show": "demo_sports", "fps": 30,
         "stage": {"set": SPORTS_SET},
         "cast": [{"id": "ada", "presenter": "ada", "mark": "seat_left", "voice": "profile"},
                  {"id": "bo", "presenter": "bo", "mark": "seat_center", "voice": "profile"}],
         "lines": [{"id": "L1", "speaker": "ada", "text": "Bo, stop the tape."},
                   {"id": "L2", "speaker": "bo", "text": "It is stopped. Mark the spot."}],
         "tracks": {"camera": {"locks": [{"at": "L2.start", "shot": "insert_screen", "subject": "replay"}]}}}
    d.update(over)
    return d


def codes(r) -> set:
    return {(i["code"], i["path"]) for i in r["issues"]}


def program(events, **clip) -> dict:
    return {"schema_version": 1, "show": "demo_sports", "clip": {"id": "c", "path": CLIP, **clip}, "start_source": 6.5,
            "autoplay": False, "events": events}


def timed_scene(events, layout="monitor", **clip) -> dict:
    l1 = "Half speed the ball finds the corner"
    l2 = "Slowly now watch the feet then stop"
    return {"schema": "starforge.scene/1", "id": "sync-test", "rev": 0, "show": "demo_sports", "fps": 30,
            "cast": [{"id": "bo", "presenter": "bo", "avatar": "bo@v1", "mark": "seat_center",
                      "voice": "profile"}],
            "lines": [{"id": "L1", "speaker": "bo", "text": l1,
                       "timing": {"start": 1.0, "duration": 2.4, "words": words(1.0, l1)}},
                      {"id": "L2", "speaker": "bo", "text": l2,
                       "timing": {"start": 4.0, "duration": 2.4, "words": words(4.0, l2)}}],
            "tracks": {"replay": [{"at": 0, "layout": layout, "program": program(events, **clip)}]},
            "duration": 10.0}


# ------------------------------------------------------------------------------------------- insert_screen
class InsertScreen(unittest.TestCase):
    def test_vocab_lists_insert_screen_with_a_screen_subject(self):
        self.assertEqual(cams.generic_shot_types()["insert_screen"]["subject"], "screen")

    def test_validator_accepts_a_set_screen(self):
        with hermetic.pin(renderer="stage"):
            r = api.validate_scene(stage_scene(), level="plan")
        bad = [i for i in r["issues"] if i["severity"] != "info" and "/tracks/camera" in i["path"]]
        self.assertEqual(bad, [])

    def test_validator_rejects_an_unknown_screen_with_the_sets_screens(self):
        doc = stage_scene()
        doc["tracks"]["camera"]["locks"][0]["subject"] = "jumbotron"
        with hermetic.pin(renderer="stage"):
            r = api.validate_scene(doc, level="plan")
        hit = [i for i in r["issues"] if i["code"] == "E_UNKNOWN_SUBJECT"]
        self.assertEqual([i["path"] for i in hit], ["/tracks/camera/locks/0/subject"])
        self.assertIn("replay", hit[0]["message"])

    def test_validator_rejects_insert_screen_without_a_stage_set(self):
        doc = stage_scene()
        doc.pop("stage")
        with hermetic.pin(renderer="legacy"):
            r = api.validate_scene(doc, level="plan")
        self.assertIn(("E_CAMERA_SUBJECT", "/tracks/camera/locks/0/subject"), codes(r))

    def test_resolve_lock_names_the_stage_camera(self):
        tables = cams.Tables(["cu_{actor}"], {"cu_single": "cu_{actor}"})
        fields, issues = cams.resolve_lock({"shot": "insert_screen", "subject": "replay"}, tables, ["ada"])
        self.assertEqual((fields.get("camera"), issues), ("insert_replay", []))
        fields, issues = cams.resolve_lock({"shot": "insert_screen"}, tables, ["ada"])
        self.assertEqual([i["code"] for i in issues], ["E_CAMERA_SUBJECT"])

    def test_compile_emits_insert_replay(self):
        doc = stage_scene()
        doc["lines"][0]["timing"] = {"start": 0.5, "duration": 1.5}
        doc["lines"][1]["timing"] = {"start": 2.2, "duration": 2.0}
        out = cp.to_render_doc(doc, vocab={}, backend="stage")
        cam = [e for e in out["events"] if e["type"] == "camera"]
        self.assertEqual([(e.get("camera"), e.get("subject")) for e in cam], [("insert_replay", "replay")])

    def test_stage_resolves_the_shot_to_an_insert_of_the_screen(self):
        subjects = {"ada": {"eye": [0, 0, 1.6]}, "replay": {"center": [-5, 0, 2], "size": [4, 2.25],
                                                                "normal": [1, 0.5, 0], "screen": True}}
        r = moves.resolve_shot({"shot": "insert_screen", "camera": "insert_replay", "subject": "replay"}, subjects)
        self.assertEqual((r["shot_type"], r["subjects"], r["resolved"]), ("insert", ["replay"], True))

    def test_a_screen_is_framed_whole_and_square_on(self):
        screen = {"id": "replay", "center": [0.0, -2.0, 2.0], "size": [4.0, 2.25], "normal": [0.0, 1.0, 0.0],
                  "screen": True}
        spec = framing.frame_shot("insert", [screen], aspect=16 / 9)
        R = framing.screen_insert_rules("insert")
        self.assertEqual(spec["lens_mm"], R["lens_mm"])
        self.assertAlmostEqual(spec["framing"]["fill"], R["fill"])
        self.assertTrue(screen_whole(spec, screen))           # never cropped
        # nearly square-on: the camera sits within a few degrees of the screen normal
        d = np.array(spec["position"]) - np.array(screen["center"])
        self.assertLess(abs(np.degrees(np.arctan2(d[2], d[1]))), R["elevation_deg"] + 0.5)
        # a prop insert keeps the prop grammar (tighter, from above)
        prop = framing.frame_shot("insert", [{"id": "mug", "center": [0, 0, 1], "size": 0.3}], aspect=16 / 9)
        self.assertEqual(prop["framing"]["fill"], framing.shot_rules("insert")["fill"])

    def test_an_occluded_screen_is_only_ever_widened(self):
        screen = {"id": "replay", "center": [0.0, -2.0, 2.0], "size": [4.0, 2.25], "normal": [0.0, 1.0, 0.0],
                  "screen": True}
        head = {"id": "ada", "eye": [1.9, 0.5, 2.0], "head_top": [1.9, 0.5, 2.12], "chin": [1.9, 0.5, 1.88]}
        spec = framing.frame_shot("insert", [screen], aspect=16 / 9, avoid=[head])
        v = spec["framing"]["avoid"]["variant"]
        if v is not None:
            self.assertLessEqual(v["fill"], framing.screen_insert_rules("insert")["fill"] + 1e-9)
        self.assertTrue(screen_whole(spec, screen))


def screen_whole(spec, screen) -> bool:
    """All four corners of a (normal +Y) screen inside the frame."""
    (cx, cy, cz), (w, h) = screen["center"], screen["size"]
    pts = [[cx + sx * w / 2, cy, cz + sz * h / 2] for sx in (-1, 1) for sz in (-1, 1)]
    return all(0.0 <= v <= 1.0 for p in pts for v in framing.frame_fraction(spec, p, 16 / 9))


# --------------------------------------------------------------------------------------------- shot policy
LINES = [{"id": "L1", "speaker": "a", "start": 0.5, "end": 12.0},
         {"id": "L2", "speaker": "b", "start": 11.6, "end": 16.0},
         {"id": "L3", "speaker": "a", "start": 16.3, "end": 30.0}]


class ShotPolicy(unittest.TestCase):
    def rules(self, **over):
        return shots.load_rules(over)

    def test_new_rules_are_off_by_default(self):
        r = shots.load_rules()
        self.assertIsNone(r["replay_insert"]["shot"])
        self.assertIsNone(r["overlap"]["pair_shot"])
        self.assertIsNone(r["reaction"]["max_hold_s"])
        ev = [{"t": 20.0, "type": "seek"}]
        self.assertEqual(shots.policy_locks(LINES, r, duration=31, replay_events=ev),
                         shots.policy_locks(LINES, r, duration=31))

    def test_schema_refuses_unknown_rule_keys(self):
        with self.assertRaises(shots.ShotRulesError):
            shots.load_rules({"replay_insert": {"shoot": "insert_screen"}})

    def test_replay_windows_merge_and_cover_slow_motion(self):
        r = self.rules(replay_insert={"shot": "insert_screen"})
        ev = [{"t": 10.0, "type": "seek", "id": "s"}, {"t": 10.6, "type": "circle", "id": "c"},
              {"t": 20.0, "type": "replay", "span": 4.0, "id": "r"}, {"t": 30.0, "type": "clear", "id": "x"}]
        w = shots.replay_windows(ev, r)
        self.assertEqual([(a, b) for a, b, _s, _i in w], [(9.7, 12.1), (19.7, 25.0)])
        self.assertEqual(w[0][3], ["s", "c"])

    def test_inserts_cut_to_the_screen_and_back_to_the_speaker(self):
        r = self.rules(replay_insert={"shot": "insert_screen"})
        out = shots.policy_locks(LINES, r, duration=31, replay_events=[{"t": 20.0, "type": "seek", "id": "s"}])
        got = [(e["at"], e["shot"], e.get("subject")) for e in out]
        self.assertIn((19.7, "insert_screen", "replay"), got)
        self.assertIn((21.0, "cu_single", "a"), got)          # back to L3's speaker when the insert ends

    def test_an_insert_beats_a_speaker_cut_just_before_it(self):
        r = self.rules(replay_insert={"shot": "insert_screen"}, reestablish={"shot": None})
        out = shots.policy_locks(LINES, r, duration=31, replay_events=[{"t": 16.8, "type": "seek"}])
        got = [(e["at"], e["shot"]) for e in out]
        self.assertIn((16.3, "insert_screen"), got)          # takes over the speaker cut's point
        self.assertNotIn((16.3, "cu_single"), got)

    def test_setup_events_at_the_program_start_do_not_cut(self):
        events = [{"id": "cue", "at": 0, "type": "seek", "source_time": 6.5},
                  {"id": "credit", "at": 0, "type": "label", "position": [0.5, 0.86], "text": "credit"},
                  {"id": "freeze", "at": "L1.word:corner", "type": "pause"}]
        ev = pipeline._replay_screen_events(timed_scene(events), [])
        self.assertEqual([e["id"] for e in ev], ["freeze"])
        self.assertEqual(pipeline._replay_screen_events(timed_scene(events, layout="fullscreen"), []), [])

    def test_pair_shot_frames_the_two_overlapping_speakers(self):
        r = self.rules(overlap={"pair_shot": "two_shot"})
        out = shots.policy_locks(LINES, r, duration=31)
        pair = [e for e in out if e["shot"] == "two_shot"]
        self.assertEqual([(e["at"], e["subject"]) for e in pair], [(11.6, ["a", "b"])])

    def test_reactions_break_long_singles(self):
        r = self.rules(reaction={"max_hold_s": 8.0, "every_s": 6.0, "hold_s": 1.8}, reestablish={"shot": None})
        out = shots.policy_locks(LINES, r, duration=31)
        got = [(e["at"], e["shot"], e.get("subject")) for e in out]
        self.assertIn((22.3, "cu_single", "b"), got)          # L3 (a) holds 16.3 -> end: b reacts at +6 s
        self.assertIn((24.1, "cu_single", "a"), got)
        holds = [b["at"] - a["at"] for a, b in zip(out, out[1:])]
        self.assertTrue(all(h <= 8.0 + 1e-6 for h in holds[1:]), holds)

    def test_a_cut_back_after_an_authored_lock_is_not_deduplicated(self):
        lines = [{"id": "L1", "speaker": "a", "start": 3.0, "end": 8.0},
                 {"id": "L2", "speaker": "b", "start": 8.2, "end": 12.0},
                 {"id": "L3", "speaker": "a", "start": 12.2, "end": 18.0}]
        r = self.rules(speaker={"alternate_every": 0})
        out = shots.policy_locks(lines, r, windows=[(8.2, 11.2)], duration=20)
        self.assertIn((12.2, "cu_single", "a"), [(e["at"], e["shot"], e.get("subject")) for e in out])


# ----------------------------------------------------------------------------------------- listener gaze
class ListenerGaze(unittest.TestCase):
    """'*listeners' rule 'speaker': a presenter with gaze cues of their own still follows the speaker outside
    them (or he looks at the lens through every line before his own and turns late)."""

    def controller(self, rule=True):
        from starforge.stage.controller import PerformanceController
        from test_stage_controller import tpose_skeleton
        actors = [{"id": "a0", "mark": {"position": [-1.0, 0, 0], "facing_deg": 0}, "skeleton": tpose_skeleton(-1.0)},
                  {"id": "a1", "mark": {"position": [1.0, 0, 0], "facing_deg": 0}, "skeleton": tpose_skeleton(1.0)}]
        gaze = [{"actor": "a1", "time": 6.0, "until": 8.0, "target": "a0"}]
        if rule:
            gaze.insert(0, {"actor": "*listeners", "rule": "speaker"})
        doc = {"duration": 12, "gaze": gaze,
               "lines": [{"speaker": "a0", "start": 1.0, "duration": 4.5, "look_at": "camera"},
                         {"speaker": "a1", "start": 6.0, "duration": 2.0, "look_at": "a0"},
                         {"speaker": "a0", "start": 8.2, "duration": 3.0, "look_at": "camera"}]}
        return PerformanceController(actors, doc, targets={"camera": [0, 6, 1.6]}, seed=1)

    def test_a_presenter_with_cues_follows_the_speaker_outside_them(self):
        c = self.controller()
        at = c.gaze["a1"]["target_at"]
        self.assertEqual(at(3.0), "a0")       # listening before its own cue
        self.assertEqual(at(7.0), "a0")       # its own cue
        self.assertEqual(at(9.5), "a0")       # listening again after it

    def test_without_the_rule_the_old_behaviour_stands(self):
        at = self.controller(rule=False).gaze["a1"]["target_at"]
        self.assertNotEqual(at(3.0), "a0")


# --------------------------------------------------------------------------------------------- replay sync
class ReplaySync(unittest.TestCase):
    def ev(self, sync, start=9.0):
        return [{"id": "slow", "at": {"cue": "L1", "phrase": "Half speed", "edge": "end"}, "type": "replay",
                 "start": start, "end": 11.25, "speed": 0.5, "end_state": "paused", "sync": sync}]

    def test_start_is_solved_so_the_source_moment_lands_on_the_word(self):
        prog = cp.resolve_replay_program(timed_scene(self.ev({"source_time": 11.0, "at": "L1.word:corner"})))
        e = prog["events"][0]
        # 'Half speed' ends at 1.55 (word 2), 'corner' ends at 3.05 (word 7): 1.5 s at 0.5x = 0.75 s of source
        self.assertEqual(e["at"], 1.55)
        self.assertAlmostEqual(e["start"], 11.0 - 0.5 * (3.05 - 1.55))
        self.assertEqual(e["start_requested"], 9.0)
        self.assertEqual(e["sync"]["scene_time"], 3.05)
        from starforge.replay.timeline import validate_events
        validate_events(prog["events"])                         # the renderer accepts the resolved event

    def test_a_sync_word_before_the_replay_is_an_error(self):
        with self.assertRaises(SpecError):
            cp.resolve_replay_program(timed_scene(self.ev({"source_time": 11.0, "at": "L1.start"})))

    def test_a_start_earlier_than_the_authored_one_is_an_error(self):
        with self.assertRaises(SpecError) as cm:
            cp.resolve_replay_program(timed_scene(self.ev({"source_time": 9.2, "at": "L2.word:stop"})))
        self.assertIn("start", json.dumps(cm.exception.issues))

    def test_validator_checks_sync(self):
        doc = timed_scene([{"id": "p", "at": "L1.start", "type": "pause", "sync": {"source_time": 1, "at": 0}},
                           *self.ev({"source_time": 11.0, "at": "L1.word:nowhere"})])
        r = api.validate_scene(doc, level="refs")
        found = {(i["code"], i["path"]) for i in r["issues"]}
        self.assertIn(("E_REPLAY_EVENT", "/tracks/replay/0/program/events/0/sync"), found)
        self.assertTrue(any(p.startswith("/tracks/replay/0/program/events/1/sync/at") for _c, p in found), found)


# ------------------------------------------------------------------------------------------ label safe zones
class LabelSafeZones(unittest.TestCase):
    def lab(self, pos, **kw):
        return {"id": "hyp", "at": "L1.start", "type": "label", "position": pos, "text": "HYPOTHESIS", **kw}

    def overlaps(self, *events, **clip):
        r = api.validate_scene(timed_scene(list(events), **clip), level="refs")
        return [i for i in r["issues"] if i["code"] == "W_REPLAY_LABEL_OVERLAP"]

    def test_the_old_top_left_position_is_under_the_replay_bug(self):
        hit = self.overlaps(self.lab([0.03, 0.06]))
        self.assertEqual([i["path"] for i in hit], ["/tracks/replay/0/program/events/0/position"])
        self.assertIn("bug", hit[0]["message"])

    def test_centred_under_the_scorebug_is_clear(self):
        hud = [[0.23, 0.0, 0.77, 0.13]]
        self.assertEqual(self.overlaps(self.lab([0.5, 0.195], align="center", size=54), hud_regions=hud), [])
        # left-aligned at the same x it runs off the centre; still clear of the HUD box, which is above it
        hit = self.overlaps(self.lab([0.5, 0.1], align="center", size=54), hud_regions=hud)
        self.assertTrue(any("HUD" in i["message"] for i in hit))

    def test_align_moves_the_plate(self):
        from starforge.telestrator.draw import Viewport, label_box
        vp = Viewport((0, 0, 1920, 1080))
        left = label_box({"type": "label", "text": "HYPOTHESIS", "position": [0.5, 0.5]}, vp)
        mid = label_box({"type": "label", "text": "HYPOTHESIS", "position": [0.5, 0.5], "align": "center"}, vp)
        self.assertAlmostEqual(left[0], 960.0)
        self.assertAlmostEqual((mid[0] + mid[2]) / 2, 960.0, delta=1.0)

    def test_bad_align_is_refused(self):
        from starforge.replay.timeline import ValidationError, validate_events
        with self.assertRaises(ValidationError):
            validate_events([{"id": "l", "at": 0, "type": "label", "position": [0.5, 0.5], "text": "x",
                              "align": "middle"}])


# ----------------------------------------------------------------------------------- graphics compositing
class Compositing(unittest.TestCase):
    DOC = {"fps": 30, "show": "demo_sports", "stage": {"cast": [{"id": "ada"}]},
           "overlays": {"graphics": [
               {"type": "lower_third", "time": 1.0, "duration": 2.0, "presenter": "ada", "params": {"tag": ""}},
               {"type": "score_card", "time": 4.0, "duration": 3.0, "params": {"data": {
                   "title": "Final Score", "dimensions": [["Skill", 3], ["Timing", 5]], "total": 8,
                   "total_max": 20}}},
               {"type": "rankings", "time": 8.0, "params": {"title": "Rankings", "rows": [
                   {"title": "Double miss", "rank": 1, "score": 24, "total_max": 50}]}},
               {"type": "title_card", "time": 0.0, "duration": 0.5, "params": {"title": "Calculated?"}},
               {"type": "unknown_widget", "time": 0.0}]}}

    def test_events_map_payloads_and_defaults(self):
        from starforge.broadcast import composite as C
        ev = C.graphic_events(self.DOC)
        self.assertEqual([e["type"] for e in ev], ["lower_third", "score_card", "rankings", "title_card"])
        self.assertEqual(ev[2]["duration"], C.DEFAULT_DURATION["rankings"])
        self.assertEqual(ev[0]["tag"], "")
        self.assertEqual([e["type"] for e, _l, _n in C.active(ev, 1.5)], ["lower_third"])

    def test_names_and_roles_come_from_profiles_and_the_show(self):
        from starforge.broadcast import composite as C
        p = C.presenters_for("demo_sports", ["ada"])["ada"]
        self.assertEqual(p["name"], json.loads((ROOT / "presenters/ada/profile.json").read_text(
            encoding="utf-8"))["name"])
        self.assertTrue(p["role"])

    def test_lower_third_draws_lower_left_and_cards_dim_the_frame(self):
        from starforge.broadcast import composite as C
        comp = C.Compositor(self.DOC, theme={"font": "tools/fonts/demo.ttf"},
                            presenters={"ada": {"name": "Ada Lane", "role": "Commentator"}})
        base = np.full((360, 640, 3), 200, np.uint8)
        f = base.copy()
        self.assertTrue(comp.frame(f, 2.0))
        diff = np.abs(f.astype(int) - base).sum(axis=2) > 0
        ys, xs = np.nonzero(diff)
        self.assertGreater(ys.min(), 360 * 0.6)              # lower third: bottom of frame
        self.assertLess(xs.min(), 640 * 0.2)                 # ... from the left
        f = base.copy()
        comp.frame(f, 5.5)
        self.assertLess(f[5, 5].mean(), 80)                  # full-frame card: the studio is dimmed to navy
        f = base.copy()
        self.assertFalse(comp.frame(f, 3.5))                 # nothing on screen
        self.assertTrue((f == base).all())

    def test_composite_dir_keeps_clean_plates(self):
        from PIL import Image
        from starforge.broadcast import composite as C
        out = ROOT / RUN_REL / "render"
        (out / "frames").mkdir(parents=True)
        for n in (9, 60, 105):                                  # 0.3 s (title), 2.0 s (lower third), 3.5 s (none)
            Image.new("RGB", (64, 36), (120, 120, 120)).save(out / "frames" / f"{n:05d}.png")
        try:
            res = C.composite_dir(out, self.DOC, theme={"font": "tools/fonts/demo.ttf"})
            self.assertEqual(sorted(res["frames"]), ["00009.png", "00060.png"])
            self.assertTrue((out / "clean_frames" / "00060.png").is_file())
            self.assertFalse((out / "clean_frames" / "00105.png").exists())
            with Image.open(out / "clean_frames" / "00060.png") as im:
                self.assertEqual(im.getpixel((5, 30)), (120, 120, 120))
        finally:
            shutil.rmtree(ROOT / RUN_REL, ignore_errors=True)

    def test_empty_tag_draws_no_tag_box(self):
        from starforge.broadcast.graphics import Graphics
        g = Graphics({"font": "tools/fonts/demo.ttf", "short_name": "SHOW"})
        self.assertLess(g.lower_third("A B", "C", tag="").shape[1], g.lower_third("A B", "C").shape[1])

    def test_backend_caps_no_longer_warn_graphics(self):
        from starforge.render import capabilities as bc
        for b in ("legacy", "stage"):
            self.assertNotIn("overlays.graphics", bc.backend_caps(b).get("warn_doc_fields") or {})


if __name__ == "__main__":
    unittest.main()
