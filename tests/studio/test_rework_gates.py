"""Rework gates: ``starforge.qa.rework``.

* ``drawing_visibility``: a telestrator drawing nobody sees (drawn and cleared on face shots) is an error; one
  drawn off air but seen later in a wide/insert is a warning; fullscreen windows count as on air.
* ``preview_report_problems``: over-face graphics, render issues (W_VRM_VALIDATION excepted) and failed renders
  in the preview report block the final; a segment the report lacks blocks too.
* ``render_doc_key`` / ``stale_or_duplicate``: the key ignores words, feed paths, raw program text and mix, and
  changes with the picture or a program sha; a newer rendered preview makes a final stale; another run's
  finished render of the identical key is a duplicate.
* ``decide`` / ``enforce``: errors block unless an override names who and why; the override is recorded.

Synthetic data only (temporary folders under the system temp dir); CPU only.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path


from starforge.qa import rework as rw  # noqa: E402

SHOTS = [{"t": 0.0, "until": 2.0, "camera": "ext_wide"},
         {"t": 2.0, "until": 6.0, "camera": "cu_ada"},
         {"t": 6.0, "until": 8.0, "camera": "insert_replay"},
         {"t": 8.0, "until": 12.0, "camera": "cu_cy"},
         {"t": 12.0, "until": 14.0, "camera": "med_wide"}]


def program(events, scene_start=0.0, duration=20.0):
    return {"scene_start": scene_start, "duration": duration, "events": events}


def codes(probs):
    return sorted(p["code"] for p in probs)


class DrawingVisibility(unittest.TestCase):
    def test_on_air_drawing_passes(self):
        prog = program([{"id": "c", "type": "circle", "at": 6.2, "layer": "analysis"}])
        self.assertEqual(rw.drawing_visibility({"shots": SHOTS, "duration": 20}, prog), [])

    def test_drawn_and_cleared_on_a_face_is_never_seen(self):
        prog = program([{"id": "c", "type": "circle", "at": 3.0, "layer": "analysis"},
                        {"id": "x", "type": "clear", "at": 5.0, "layer": "analysis"}])
        probs = rw.drawing_visibility({"shots": SHOTS, "duration": 20, "segment": "seg5"}, prog)
        self.assertEqual(codes(probs), ["E_DRAWING_NEVER_SEEN"])
        p = probs[0]
        self.assertEqual((p["drawing"], p["at"], p["until"], p["segment"], p["severity"]), ("c", 3.0, 5.0, "seg5",
                                                                                             "error"))
        self.assertEqual(p["cameras_at_draw"], ["cu_ada"])

    def test_drawn_off_air_but_seen_later_warns(self):
        prog = program([{"id": "c", "type": "arrow", "at": 3.0, "layer": "analysis"}])   # never cleared
        self.assertEqual(codes(rw.drawing_visibility(SHOTS, prog, duration=20)), ["W_DRAWING_DRAWN_OFF_AIR"])
        # a wide later in its life also counts as seen
        prog = program([{"id": "c", "type": "arrow", "at": 9.0, "layer": "analysis"},
                        {"type": "clear", "at": 13.0, "layer": "analysis"}])
        self.assertEqual(codes(rw.drawing_visibility(SHOTS, prog, duration=20)), ["W_DRAWING_DRAWN_OFF_AIR"])

    def test_scene_start_offset_layers_and_erase(self):
        # program time 1.0 + scene_start 5.0 = 6.0 s: inside the insert
        self.assertEqual(rw.drawing_visibility(SHOTS, program([{"id": "c", "type": "circle", "at": 1.0}], 5.0)), [])
        # a clear on another layer does not end it (seen in the later wide); erase by id does
        evs = [{"id": "c", "type": "circle", "at": 3.0, "layer": "analysis"},
               {"type": "clear", "at": 4.0, "layer": "award"}]
        self.assertEqual(codes(rw.drawing_visibility(SHOTS, program(evs), duration=20)), ["W_DRAWING_DRAWN_OFF_AIR"])
        evs.append({"type": "erase", "at": 5.0, "target": ["c"]})
        self.assertEqual(codes(rw.drawing_visibility(SHOTS, program(evs), duration=20)), ["E_DRAWING_NEVER_SEEN"])
        # a clear with no layer clears every layer
        evs = [{"id": "c", "type": "circle", "at": 3.0, "layer": "award"}, {"type": "clear", "at": 4.0}]
        self.assertEqual(codes(rw.drawing_visibility(SHOTS, program(evs), duration=20)), ["E_DRAWING_NEVER_SEEN"])

    def test_credit_layer_playback_and_fullscreen(self):
        evs = [{"id": "credit", "type": "label", "at": 3.0, "layer": "credit", "text": "x"},
               {"id": "s", "type": "seek", "at": 3.0, "source_time": 1.0},
               {"id": "c", "type": "circle", "at": 3.0, "layer": "analysis"},
               {"type": "clear", "at": 5.0, "layer": "analysis"}]
        self.assertEqual(codes(rw.drawing_visibility(SHOTS, program(evs), duration=20)), ["E_DRAWING_NEVER_SEEN"])
        self.assertEqual(rw.drawing_visibility(SHOTS, program(evs), fullscreen_windows=[[2.5, 4.0]]), [])
        prep = {"shots": SHOTS, "fullscreen_windows": [[2.5, 4.0]], "duration": 20}
        self.assertEqual(rw.drawing_visibility(prep, [program(evs)]), [])

    def test_bare_events_and_segment_folder(self):
        evs = [{"id": "c", "type": "circle", "at": 3.0}, {"type": "clear", "at": 5.0}]
        self.assertEqual(codes(rw.drawing_visibility(SHOTS, evs)), ["E_DRAWING_NEVER_SEEN"])
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td) / "seg8_table"
            sd.mkdir()
            (sd / "prep.json").write_text(json.dumps({"shots": SHOTS, "duration": 20, "fullscreen_windows": []}),
                                          encoding="utf-8")
            for i, ev in enumerate(([{"id": "a", "type": "circle", "at": 6.5}], evs)):
                (sd / f"replay_program_{i}.resolved.json").write_text(json.dumps(program(ev)), encoding="utf-8")
            probs = rw.drawing_visibility_dir(sd)
            self.assertEqual([(p["code"], p["program"], p["segment"]) for p in probs],
                             [("E_DRAWING_NEVER_SEEN", 1, "seg8_table")])

    def test_drawing_types_match_the_replay_timeline(self):
        from starforge.replay.timeline import DRAWING
        self.assertEqual(set(rw.DRAWING_TYPES), set(DRAWING))


class PreviewReport(unittest.TestCase):
    REPORT = {"run": "output/x/preview-1", "segments": {
        "seg1": {"over_face_issues": [], "render_issues": [], "failed_renders": []},
        "seg2": {"over_face_issues": [{"code": "W_GRAPHIC_OVER_FACE", "message": "title covers 2%"}],
                 "render_issues": ["W_GRAPHIC_OVER_FACE"], "failed_renders": []},
        "seg3": {"render_issues": [{"code": "W_VRM_VALIDATION", "count": 8}, "W_SOMETHING"],
                 "failed_renders": [{"kind": "stills", "code": "E_RENDER_FAILED", "message": "x"}]}}}

    def test_clean_segment_passes(self):
        self.assertEqual(rw.preview_report_problems(self.REPORT, ["seg1"]), [])
        self.assertEqual(rw.preview_report_problems(self.REPORT, "seg1"), [])

    def test_over_face_render_issue_and_failed_render_block(self):
        self.assertEqual(codes(rw.preview_report_problems(self.REPORT, ["seg2"])), ["E_PREVIEW_OVER_FACE"])
        self.assertEqual(codes(rw.preview_report_problems(self.REPORT, ["seg3"])),
                         ["E_PREVIEW_RENDER_FAILED", "E_PREVIEW_RENDER_ISSUE"])
        self.assertEqual(len(rw.preview_report_problems(self.REPORT)), 3)       # every segment by default

    def test_missing_segment_or_report(self):
        self.assertEqual(codes(rw.preview_report_problems(self.REPORT, ["seg9"])), ["E_PREVIEW_REPORT_NO_SEGMENT"])
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(codes(rw.preview_report_problems(Path(td) / "report.json", ["seg1"])),
                             ["E_PREVIEW_REPORT_MISSING"])
            p = Path(td) / "report.json"
            p.write_text(json.dumps(self.REPORT), encoding="utf-8")
            self.assertEqual(rw.preview_report_problems(p, ["seg1"]), [])


class StaleDuplicate(unittest.TestCase):
    DOC = {"fps": 30, "width": 1920, "height": 1080, "mix": "a/mix.wav",
           "lines": [{"id": "L1", "words": [{"w": "hi"}], "start": 0.0}],
           "overlays": {"replay": [{"screen": "replay", "frames_dir": "a/frames", "index": "a/index.json",
                                    "program": {"events": []}, "start": 0.0}]},
           "stage": {"cast": [{"id": "a", "avatar": "a@v1"}]}}

    def test_key_ignores_feed_paths_words_and_mix(self):
        other = json.loads(json.dumps(self.DOC))
        other["mix"] = "b/mix.wav"
        other["lines"][0]["words"] = []
        other["overlays"]["replay"][0].update(frames_dir="b/frames", index="b/index.json", program={"x": 1})
        self.assertEqual(rw.render_doc_key(self.DOC, ["abc"]), rw.render_doc_key(other, {"0": "abc"}))
        self.assertNotEqual(rw.render_doc_key(self.DOC, ["abc"]), rw.render_doc_key(self.DOC, ["abd"]))
        moved = json.loads(json.dumps(self.DOC))
        moved["lines"][0]["start"] = 0.1
        self.assertNotEqual(rw.render_doc_key(self.DOC, ["abc"]), rw.render_doc_key(moved, ["abc"]))
        self.assertEqual(self.DOC["mix"], "a/mix.wav")                       # the input is not modified
        self.assertEqual(len(rw.render_doc_key(self.DOC)), 64)

    def test_stale_and_duplicate(self):
        key = rw.render_doc_key(self.DOC, ["abc"])
        others = [
            {"kind": "preview", "run": "out/preview-a", "segment": "seg7", "created": 100.0, "rendered": True},
            {"kind": "preview", "run": "out/preview-b", "segment": "seg7", "created": 200.0, "rendered": True},
            {"kind": "preview", "run": "out/preview-c", "segment": "seg7", "created": 300.0, "rendered": False},
            {"kind": "final", "run": "out/final-1/lane0", "segment": "seg7", "key": key, "status": "done",
             "started": 400.0, "finished": 500.0},
            {"kind": "final", "run": "out/final-1/lane2", "segment": "seg7", "key": key, "status": "started",
             "started": 450.0, "finished": None},
            {"kind": "final", "run": "out/final-1/lane3", "segment": "seg7", "key": "other", "status": "done",
             "started": 400.0, "finished": 450.0},
        ]
        cand = {"segment": "seg7", "key": key, "run": "out/final-1/lane1", "preview_run": "out/preview-a"}
        self.assertEqual(rw.stale_or_duplicate(cand, others, as_of=150.0), [])
        self.assertEqual(codes(rw.stale_or_duplicate(cand, others, as_of=250.0)), ["E_RENDER_STALE_PREVIEW"])
        self.assertEqual(codes(rw.stale_or_duplicate(cand, others, as_of=460.0)),
                         ["E_RENDER_STALE_PREVIEW", "W_RENDER_DUPLICATE_IN_FLIGHT", "W_RENDER_DUPLICATE_IN_FLIGHT"])
        self.assertEqual(codes(rw.stale_or_duplicate(cand, others, as_of=600.0)),
                         ["E_RENDER_DUPLICATE", "E_RENDER_STALE_PREVIEW", "W_RENDER_DUPLICATE_IN_FLIGHT"])
        # the unrendered newer preview counts only when asked
        cur = dict(cand, preview_run="out/preview-b")
        self.assertEqual(rw.stale_or_duplicate(cur, others[:3], as_of=600.0), [])
        self.assertEqual(codes(rw.stale_or_duplicate(cur, others[:3], as_of=600.0, require_rendered_preview=False)),
                         ["E_RENDER_STALE_PREVIEW"])
        # the candidate's own run (a resume) is never its own duplicate; other segments never count
        self.assertEqual(rw.stale_or_duplicate(dict(cur, run="out/final-1/lane0"), others[:4], as_of=600.0), [])
        self.assertEqual(rw.stale_or_duplicate(dict(cur, segment="seg8"), others, as_of=600.0), [])

    def test_scan_runs_reads_preview_and_final_folders(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pv = root / "preview-x"
            (pv / "seg7").mkdir(parents=True)
            (pv / "state.prep.json").write_text(json.dumps({"created": "2026-12-03T13:18:14+00:00",
                                                            "script": "s.py"}), encoding="utf-8")
            (pv / "seg7" / "prep.json").write_text("{}", encoding="utf-8")
            (pv / "seg7" / "renders.json").write_text("[]", encoding="utf-8")
            doc_p = root / "render.json"
            doc_p.write_text(json.dumps(self.DOC), encoding="utf-8")
            sd = root / "final-y" / "lane0" / "seg7"
            sd.mkdir(parents=True)
            (sd / "prep.json").write_text(json.dumps({"render_doc": str(doc_p), "preview_run": str(pv),
                                                      "replays": [{"index": 0, "program_sha256": "abc"}]}),
                                          encoding="utf-8")
            (sd.parent / "log.jsonl").write_text(json.dumps({"at": "2026-12-03T14:00:00+00:00", "seg": "seg7",
                                                             "event": "render_final_start"}) + "\n", encoding="utf-8")
            recs = rw.scan_runs(root)
            kinds = sorted((r["kind"], r["segment"]) for r in recs)
            self.assertEqual(kinds, [("final", "seg7"), ("preview", "seg7")])
            fin = next(r for r in recs if r["kind"] == "final")
            self.assertEqual(fin["key"], rw.render_doc_key(self.DOC, ["abc"]))
            self.assertEqual(fin["status"], "started")
            pre = next(r for r in recs if r["kind"] == "preview")
            self.assertTrue(pre["rendered"])
            self.assertEqual(rw._iso(pre["created"]), "2026-12-03T13:18:14+00:00")
            (sd / "renders.json").write_text("[]", encoding="utf-8")
            self.assertEqual(rw.final_record(sd)["status"], "done")


class Decide(unittest.TestCase):
    ERR = [{"gate": "g", "code": "E_X", "severity": "error", "message": "bad"},
           {"gate": "g", "code": "W_Y", "severity": "warning", "message": "meh"}]

    def test_errors_block_and_warnings_do_not(self):
        d = rw.decide(self.ERR, gate="g")
        self.assertFalse(d["ok"])
        self.assertEqual(([p["code"] for p in d["errors"]], [p["code"] for p in d["warnings"]]), (["E_X"], ["W_Y"]))
        self.assertTrue(rw.decide(self.ERR[1:])["ok"])
        with self.assertRaises(rw.GateRefused) as cm:
            rw.enforce(self.ERR, gate="g")
        self.assertFalse(cm.exception.decision["ok"])

    def test_override_is_explicit_and_recorded(self):
        d = rw.enforce(self.ERR, override=rw.parse_override("dana: the editor accepts the 2% overlap"), gate="g")
        self.assertTrue(d["ok"])
        self.assertEqual((d["override"]["by"], d["override"]["reason"], d["override"]["codes"]),
                         ("dana", "the editor accepts the 2% overlap", ["E_X"]))
        self.assertEqual([p["code"] for p in d["overridden"]], ["E_X"])
        self.assertIsNone(rw.decide(self.ERR[1:], override={"by": "a", "reason": "b"})["override"])
        for bad in ({"by": "", "reason": "x"}, {"by": "x"}, {"by": "x", "reason": "  "}):
            with self.assertRaises(ValueError):
                rw.decide(self.ERR, override=bad)
        for bad in ("dana", ":why", "who:"):
            with self.assertRaises(ValueError):
                rw.parse_override(bad)
        self.assertIsNone(rw.parse_override(""))


if __name__ == "__main__":
    unittest.main()
