"""Stage v2 Blender backend (starforge/render/stage_blender.py) without Blender, plus backend plumbing.

* the backend's pure half: CLI parsing, new-output-dir refusal, frame lists, show / set / mark resolution,
  prop placement, set-aware wide framing, its own preflight, and the legacy-shaped failure manifest when
  Blender (bpy) is absent;
* ``starforge.render.renderer_for`` / ``resolve_backend`` (argument > env STARFORGE_RENDERER > show config);
* the pass-order extensions it relies on: ``light_rig.plan_lights`` with animated ``head_track`` and a
  ``camera_track``, ``moves.plan_camera_track(subjects_at=...)``;
* ``api.render_preview`` / ``render_final`` and the MCP tool schemas carrying ``backend``, with
  ``fixtures/fake_blender.py`` standing in for Blender (the real renderer argument list is kept).

All engine state goes to a fresh ``output/.starforge/tests/stage_backend/<run>/`` (env STARFORGE_STATE_DIR).
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from starforge.project import ENGINE, ROOT

from starforge import api, render  # noqa: E402
from starforge.render import stage_blender as SB  # noqa: E402
from starforge.stage import framing, light_rig, moves, set_spec  # noqa: E402
from starforge.spec import compile as cp  # noqa: E402

import hermetic  # noqa: E402
import test_contract_render_doc as contract  # noqa: E402

FIX = ROOT / "fixtures"
FAKE_BLENDER = FIX / "fake_blender.py"
STATE_REL = "output/.starforge/tests/stage_backend/" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
SF_SET = "shows/demo_show/stage/set.json"
SPORTS_SET = "shows/demo_sports/stage/set.json"
_saved: dict = {}


def setUpModule():
    for k in ("STARFORGE_STATE_DIR", "STARFORGE_RENDERER", "FAKE_BLENDER_FAIL", "FAKE_BLENDER_SLEEP"):
        _saved[k] = os.environ.get(k)
        os.environ.pop(k, None)
    os.environ["STARFORGE_STATE_DIR"] = STATE_REL
    (ROOT / STATE_REL).mkdir(parents=True, exist_ok=False)


def tearDownModule():
    for k, v in _saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def doc(**over) -> dict:
    d = {"schema": "starforge.render/1", "fps": 24, "width": 640, "height": 360, "duration": 6.0,
         "stage": {"set": None, "cast": [{"id": "ada", "presenter": "ada"},
                                         {"id": "bo", "presenter": "bo"},
                                         {"id": "cy", "presenter": "cy"}], "props": [{"id": "fan"}]},
         "lines": [{"id": "L1", "speaker": "ada", "text": "x", "start": 0.2, "duration": 2.0,
                    "gesture": "lean_in", "look_at": "fan"}],
         "events": [{"type": "camera", "shot": "ext_wide", "time": 0.0},
                    {"type": "camera", "shot": "cu_single", "camera": "cu_ada", "subject": "ada", "time": 2.0},
                    {"type": "camera", "shot": "insert_dial", "time": 4.0}],
         "performance": [{"actor": "ada", "gesture": "lean_in", "time": 0.3, "hold": 0.6}],
         "lighting": {"preset": None, "rig": None, "moods": []}}
    d.update(over)
    return d


def codes(issues) -> list[str]:
    return [i["code"] for i in issues]


# ------------------------------------------------------------------------------------------ CLI / pure
class CliTests(unittest.TestCase):
    def test_parses_the_legacy_cli_after_double_dash(self):
        a = SB.parse_args(["blender", "--background", "--python", "x.py", "--", "--render-doc", "d.json",
                           "--profile", "final", "--frames", "3-9", "--strict", "--out", "output/x",
                           "--set", SF_SET, "--light-qa"])
        self.assertEqual((a.render_doc, a.profile, a.frames, a.strict, a.out, a.set_path, a.light_qa),
                         ("d.json", "final", "3-9", True, "output/x", SF_SET, True))
        self.assertEqual(SB.parse_args(["--", "--render-doc", "d.json"]).profile, "preview")

    def test_rejects_bad_combinations(self):
        with mock.patch("sys.stderr"):
            for argv in (["--", "--render-doc", "d", "--stills", "1", "--frames", "0-2"],
                         ["--", "--render-doc", "d", "--profile", "ultra"],
                         ["--", "--render-doc", "d", "--fps", "25"],
                         ["--", "--stills", "1"]):
                with self.assertRaises(SystemExit, msg=argv):
                    SB.parse_args(argv)

    def test_out_dir_must_be_new_and_under_output(self):
        existing = ROOT / STATE_REL / "exists"
        existing.mkdir()
        with self.assertRaises(SB.StageInputError) as cm:
            SB.resolve_out(f"{STATE_REL}/exists")
        self.assertEqual(cm.exception.issue["code"], "E_OUTPUT_EXISTS")
        with self.assertRaises(SB.StageInputError) as cm:
            SB.resolve_out("shows/demo_show/not_output")
        self.assertEqual(cm.exception.issue["code"], "E_PATH_OUTSIDE_STUDIO")
        fresh = SB.resolve_out(f"{STATE_REL}/fresh")
        self.assertFalse(fresh.exists())
        auto = SB.resolve_out(None).relative_to(ROOT).as_posix()
        self.assertTrue(auto.startswith(SB.DEFAULT_OUT_ROOT + "/stage-"), auto)

    def test_existing_out_is_refused_before_blender(self):
        existing = ROOT / STATE_REL / "exists2"
        existing.mkdir()
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit) as cm:
            SB.main(["--", "--render-doc", "x.json", "--stills", "1", "--out", f"{STATE_REL}/exists2"])
        self.assertEqual(cm.exception.code, 2)
        self.assertEqual(list(existing.iterdir()), [])     # nothing written into the existing dir

    def test_failure_manifest_shape_without_blender(self):
        """Plain python has no bpy: the backend still writes the legacy failure manifest."""
        d = doc(width=320, height=180)
        p = ROOT / STATE_REL / "doc_fail.json"
        p.write_text(json.dumps(d), encoding="utf-8")
        out = f"{STATE_REL}/fail_run"
        with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            code = SB.main(["--", "--render-doc", f"{STATE_REL}/doc_fail.json", "--stills", "1", "--out", out,
                            "--set", SF_SET])
        self.assertEqual(code, 2)
        for name in ("report.json", "render_manifest.json"):
            m = json.loads((ROOT / out / name).read_text(encoding="utf-8"))
            self.assertEqual(m["schema"], "starforge.render_result/1")
            self.assertFalse(m["ok"])
            self.assertEqual((m["frames_dir"], m["frame_range"], m["status"]), ("frames", [], "failed"))
            self.assertEqual((m["width"], m["height"], m["fps"]), (320, 180, 24))
            self.assertTrue({"blend", "cameras", "expression_trace", "warnings", "errors"} <= set(m))
            self.assertEqual(m["errors"][0]["code"], "E_RENDER_FAILED")
            self.assertEqual(m["errors"][0]["severity"], "error")
        self.assertTrue((ROOT / out / "frames").is_dir())

    def test_frame_lists(self):
        ns = SB.build_parser().parse_args
        self.assertEqual(SB.frame_list(ns(["--render-doc", "d", "--stills", "0.5,1,1.01"]), 24), [12, 24])
        self.assertEqual(SB.frame_list(ns(["--render-doc", "d", "--frames", "5-8"]), 24), [5, 6, 7, 8])
        self.assertEqual(SB.frame_list(ns(["--render-doc", "d"]), 24, 3), [0, 1, 2])
        for bad in (["--frames", "8-5"], ["--frames", "a-b"], ["--stills", "-1"], ["--stills", "x"]):
            with self.assertRaises(SB.StageInputError):
                SB.frame_list(ns(["--render-doc", "d", *bad]), 24)


class ResolveTests(unittest.TestCase):
    def test_set_resolution_order(self):
        w: list = []
        self.assertEqual(SB.resolve_set(SPORTS_SET, doc(), "demo_show")[1], "arg")
        p, src = SB.resolve_set(None, doc(stage={"set": "demo_newsroom"}), "demo_show")
        self.assertEqual((p.as_posix().endswith(SPORTS_SET), src), (True, "doc"))
        p, src = SB.resolve_set(None, doc(stage={"set": SPORTS_SET}), None)
        self.assertEqual((p.as_posix().endswith(SPORTS_SET), src), (True, "doc"))
        p, src = SB.resolve_set(None, doc(), "demo_sports")
        self.assertEqual((p.as_posix().endswith(SPORTS_SET), src), (True, "show"))
        p, src = SB.resolve_set(None, doc(stage={"set": "studio_v1"}), "demo_show", warnings=w)
        self.assertTrue(p.as_posix().endswith(SF_SET))
        self.assertEqual(codes(w), ["W_STAGE_SET_FALLBACK"])
        with self.assertRaises(SB.StageInputError) as cm:
            SB.resolve_set(None, doc(), None)
        self.assertEqual(cm.exception.issue["code"], "E_UNKNOWN_SET")

    def test_show_from_doc_or_plan_job_scene(self):
        self.assertEqual(SB.show_of({"show": "demo_sports"}), "demo_sports")
        d = ROOT / STATE_REL / "job"
        d.mkdir()
        (d / "scene.json").write_text(json.dumps({"show": "demo_show"}), encoding="utf-8")
        self.assertEqual(SB.show_of({}, d / "render.json"), "demo_show")
        self.assertIsNone(SB.show_of({}, ROOT / STATE_REL / "nowhere" / "render.json"))

    def test_marks_keep_cast_order_and_explicit_marks(self):
        marks = set_spec.set_anchors(set_spec.load_set(SF_SET))["marks"]
        cast = [{"id": "a", "position": [-1.65, 0, 0]}, {"id": "b", "position": [0, 0, 0]},
                {"id": "c", "position": [1.65, 0, 0]}]
        got = SB.assign_marks(cast, marks)
        xs = [marks[got[c]]["position"][0] for c in ("a", "b", "c")]
        self.assertEqual(xs, sorted(xs))
        got = SB.assign_marks([dict(cast[0], mark="seat_right"), cast[1], cast[2]], marks)
        self.assertEqual(got["a"], "seat_right")
        self.assertEqual(len(set(got.values())), 3)
        with self.assertRaises(SB.StageInputError) as cm:
            SB.assign_marks(cast + [{"id": "d", "position": [3, 0, 0]}], marks)
        self.assertEqual(cm.exception.issue["code"], "E_STAGE_NO_MARK")

    def test_props_never_stand_in_front_of_a_presenter(self):
        for path in (SF_SET, SPORTS_SET):
            raw_anchors = set_spec.set_anchors(set_spec.load_set(path))
            marks_x = [m["position"][0] for m in raw_anchors["marks"].values()]
            spec, placed = SB._spec_with_props(ROOT / path, doc())
            mods = {m["id"]: m for m in spec["modules"]}
            self.assertIn("prop_fan", mods)
            self.assertEqual(mods["prop_fan_dial"]["params"]["kind"], "dial")
            self.assertTrue(all(abs(mods["prop_fan"]["position"][0] - x) >= 0.45 for x in marks_x), path)
            self.assertEqual(set(placed), {"fan", "dial", "fan_look"})
        # a curved desk: the prop follows the arc's mid line
        desk = {"arc": {"center": [0, 3.35, 0], "radius_front": 3.525, "radius_back": 4.275,
                        "concave_toward_camera": True}}
        x, y, z = SB.prop_position([0.0, -0.55, 1.05], [-1.64, 0.0, 1.64], desk)
        self.assertAlmostEqual(abs(x), 0.82)
        self.assertAlmostEqual((x ** 2 + (y - 3.35) ** 2) ** 0.5, 3.9, places=6)
        self.assertEqual(z, 1.05)

    def test_set_aware_wide_keeps_the_sign_in_frame(self):
        for path in (SF_SET, SPORTS_SET):
            spec = set_spec.load_set(path)
            marks = set_spec.set_anchors(spec)["marks"]
            top = SB.set_top(spec, marks)
            self.assertGreater(top, 3.0)
            ov = SB.wide_overrides(spec, marks, 2.15)
            subs = [{"id": k, "eye": [m["position"][0], m["position"][1], 1.95], "head_top": [m["position"][0],
                     m["position"][1], 2.15], "chin": [m["position"][0], m["position"][1], 1.8],
                     "hip": [m["position"][0], m["position"][1], 1.1], "shoulder_width": 0.5,
                     "facing_deg": m["facing_deg"]} for k, m in marks.items()]
            cam = framing.frame_shot("ext_wide", subs, aspect=16 / 9, overrides=ov,
                                     camera_zone=set_spec.set_anchors(spec)["camera_zone"])
            mid = [0.0, sum(m["position"][1] for m in marks.values()) / len(marks), top]
            fy = framing.frame_fraction(cam, mid, 16 / 9)[1]
            self.assertGreater(fy, 0.0, f"{path}: the set top must be inside the frame")
            floor = framing.frame_fraction(cam, [0.0, subs[0]["eye"][1], 0.0], 16 / 9)[1]
            self.assertLess(floor, 1.0)

    def test_mood_cues_from_compiled_lighting(self):
        self.assertEqual(SB.mood_cues({"moods": [{"time": 2, "preset": "dramatic_verdict", "transition": 0.5},
                                                 {"time": 3}]}),
                         [{"time": 2.0, "preset": "dramatic_verdict", "blend_s": 0.5}])


class PreflightTests(unittest.TestCase):
    def test_real_compiled_doc_is_clean_on_both_sets(self):
        tl = contract.pilot_slice_timeline()
        d = cp.to_render_doc(contract.pilot_slice_scene(renderable=False), cp.resolved_from_timeline(tl), backend="stage")
        d["stage"].update(set=None, props=[{"id": "fan"}])   # each show brings its own set
        for show in ("demo_show", "demo_sports"):
            issues = SB.preflight_doc(d, strict=True, show=show)
            self.assertEqual([i for i in issues if i["severity"] == "error"], [], show)
            self.assertIn("W_STAGE_PROP_STATIC", codes(issues))

    def test_strict_refuses_what_the_stage_cannot_play(self):
        d = doc()
        d["lines"].append({"id": "L2", "speaker": "nobody", "start": 3, "duration": 1})
        d["performance"].append({"actor": "bo", "gesture": "moonwalk", "time": 1})
        d["events"].append({"type": "camera", "shot": "insert_spaceship", "time": 5.0})
        d["events"].append({"type": "confetti", "time": 5.5})
        d["lighting"] = {"preset": "no_such_preset", "moods": []}
        strict = SB.preflight_doc(d, strict=True, show="demo_show")
        errs = {(i["code"], i["path"]) for i in strict if i["severity"] == "error"}
        self.assertIn(("E_UNKNOWN_SPEAKER", "/lines/1/speaker"), errs)
        self.assertIn(("E_BACKEND_UNSUPPORTED", "/performance/1/gesture"), errs)
        self.assertIn(("E_BACKEND_UNSUPPORTED", "/events/3/shot"), errs)
        self.assertIn(("E_BACKEND_UNSUPPORTED", "/events/4/type"), errs)
        self.assertIn(("E_UNKNOWN_LIGHTING_PRESET", "/lighting/preset"), errs)
        loose = SB.preflight_doc(d, strict=False, show="demo_show")
        self.assertNotIn("E_BACKEND_UNSUPPORTED", codes(loose))
        self.assertIn("W_BACKEND_UNSUPPORTED", codes(loose))

    def test_every_backend_code_is_catalogued(self):
        cat = json.loads((ENGINE / "schemas/issue_codes.json").read_text(encoding="utf-8"))["codes"]
        import re
        files = [ENGINE / "render/stage_blender.py", *(ENGINE / "stage").glob("*.py")]
        text = "".join(p.read_text(encoding="utf-8") for p in files)
        for c in sorted(set(re.findall(r'"([EW]_[A-Z_]+)"', text))):
            self.assertIn(c, cat, c)


# ------------------------------------------------------------------------------------------ extensions
class PassOrderExtensionTests(unittest.TestCase):
    def test_plan_lights_from_animated_heads_and_camera_track(self):
        still = light_rig.plan_lights("broadcast_neutral", subjects=[{"id": "a", "head": [0, 0, 1.7]}],
                                      camera=[0, 6, 1.7])
        track = [[0.0, 0.0, 1.7], [0.3, 0.0, 1.7], [-0.3, 0.05, 1.68]]
        moving = light_rig.plan_lights("broadcast_neutral", subjects=[{"id": "a", "head_track": track}],
                                       camera=[0, 6, 1.7])
        k0 = next(l for l in still["lights"] if l["role"] == "key")
        k1 = next(l for l in moving["lights"] if l["role"] == "key")
        self.assertGreater(k1["size"], k0["size"])                  # the source grows with the head's extent
        self.assertAlmostEqual(moving["inputs"]["subjects"][0]["extent_m"], 0.3, delta=0.01)
        # a camera track from the subject's right puts the key relative to that camera, not the main one
        side = light_rig.plan_lights("broadcast_neutral", subjects=[{"id": "a", "head": [0, 0, 1.7]}],
                                     camera=[0, 6, 1.7],
                                     camera_track=[{"position": [-4, 3, 1.7], "subjects": ["a"]}] * 3)
        ks = next(l for l in side["lights"] if l["role"] == "key")
        ang = light_rig.light_angles(ks["location"], [0, 0, 1.7], [-4, 3, 1.7])
        self.assertTrue(30 <= abs(ang["azimuth_deg"]) <= 45, ang)
        self.assertEqual(light_rig.get_preset("broadcast_neutral")["render"]["light_linking"], [])
        self.assertEqual(still["render"]["light_linking"], [])     # one rig lights characters and set

    def test_camera_track_frames_the_animated_landmarks(self):
        s = {"id": "a", "eye": [0, 0, 1.7], "head_top": [0, 0, 1.85], "chin": [0, 0, 1.58], "hip": [0, 0, 1.0],
             "shoulder_width": 0.45, "facing_deg": 0}
        moved = dict(s, eye=[0.4, 0, 1.6], head_top=[0.4, 0, 1.75], chin=[0.4, 0, 1.48], hip=[0.4, 0, 0.95])
        ev = [{"type": "camera", "shot": "cu_single", "subject": "a", "time": 0.0}]
        static = moves.plan_camera_track(ev, {"a": s}, fps=24, duration=1.0, aspect=16 / 9)
        live = moves.plan_camera_track(ev, {"a": s}, fps=24, duration=1.0, aspect=16 / 9,
                                       subjects_at=lambda t0, t1: {"a": moved})
        self.assertAlmostEqual(live[0]["spec"]["target"][0] - static[0]["spec"]["target"][0], 0.4, delta=0.1)
        fx, fy = framing.frame_fraction(live[0]["spec"], moved["head_top"], 16 / 9)
        self.assertGreater(fy, 0.0)                                 # the moved head is not cropped


# ------------------------------------------------------------------------------------------ backend choice
class RendererForTests(unittest.TestCase):
    def setUp(self):
        os.environ.pop("STARFORGE_RENDERER", None)

    def test_show_config_decides_by_default(self):
        # Live shows: the expectation is read from each show's config.
        for show in ("demo_show", "demo_sports"):
            want = render.RENDERERS[hermetic.live_show_backend(show)]
            self.assertEqual(render.renderer_for(show), want, show)
            self.assertEqual(render.renderer_for({"show": show, "schema": "starforge.scene/1"}), want, show)
        # Fixture show configs: each value decides, and no renderer means the engine default: the project's own
        # legacy renderer when it has one, else the stage.
        own = ROOT / STATE_REL / "studio_scene.py"
        own.write_text("", encoding="utf-8")
        for legacy, default in ((own, own), (own.with_name("absent.py"), render.STAGE_RENDERER)):
            with mock.patch.object(render, "STUDIO_SCENE", legacy), \
                    mock.patch.dict(render.RENDERERS, {"legacy": legacy}):
                self.assertEqual(render.renderer_for({"show_id": "x", "stage": {"renderer": "stage"}}), render.STAGE_RENDERER)
                self.assertEqual(render.renderer_for({"show_id": "x", "stage": {"renderer": "legacy"}}), legacy)
                self.assertEqual(render.renderer_for({"show_id": "x", "stage": {"set": "s.json"}}), default)
                self.assertEqual(render.renderer_for({"show_id": "x", "stage": {"renderer": "cycles"}}), default)
                self.assertEqual(render.renderer_for(None), default)
                self.assertEqual(render.renderer_for("no_such_show"), default)
        self.assertEqual(render.STAGE_RENDERER, ENGINE / "render" / "stage_blender.py")
        self.assertTrue(render.STAGE_RENDERER.is_file())

    def test_argument_then_env_override(self):
        self.assertEqual(render.renderer_for("demo_sports", backend="legacy"), render.STUDIO_SCENE)
        self.assertEqual(render.renderer_for("demo_show", backend="stage"), render.STAGE_RENDERER)
        with mock.patch.dict(os.environ, {"STARFORGE_RENDERER": "stage"}):
            self.assertEqual(render.renderer_for("demo_show"), render.STAGE_RENDERER)
            self.assertEqual(render.renderer_for("demo_show", backend="legacy"), render.STUDIO_SCENE)
        with mock.patch.dict(os.environ, {"STARFORGE_RENDERER": "legacy"}):
            self.assertEqual(render.renderer_for("demo_sports"), render.STUDIO_SCENE)
        with self.assertRaises(ValueError):
            render.resolve_backend("demo_sports", "cycles")

    def test_show_configs_carry_stage_entries(self):
        # Every show config names a known renderer and an existing set; which renderer is the show's call
        # (live config), so the value itself is not hard-coded here.
        for show in ("demo_show", "demo_sports"):
            cfg = hermetic.show_config(show)
            self.assertIn(cfg["stage"]["renderer"], render.BACKENDS, show)
            self.assertEqual(render.show_backend(show), cfg["stage"]["renderer"], show)
            self.assertTrue((ROOT / cfg["stage"]["set"]).is_file(), show)


# ------------------------------------------------------------------------------------------ api / MCP
class FakeBlender:
    """Launch fixtures/fake_blender.py with the renderer's real argument list; record which script was asked."""

    def __init__(self):
        self.renderers: list = []

    def __enter__(self):
        orig = render.blender_command

        def cmd(blender, **kw):
            real = orig(blender, **kw)
            self.renderers.append(Path(real[real.index("--python") + 1]))
            return [sys.executable, str(FAKE_BLENDER)] + real[real.index("--"):]
        self.patches = [mock.patch.object(render, "find_blender", lambda: Path(sys.executable)),
                        mock.patch.object(render, "blender_command", cmd)]
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.stop()


class ApiBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_plan_jobs as tp
        cls.tp = tp
        sc = api.scaffold_scene("demo_show", scene_id="stage-backend-unit")
        assert sc["ok"], sc
        d = sc["scene"]
        d["lines"] = [{"id": "L1", "speaker": "cy", "text": "The stage backend reads the almanac."},
                      {"id": "L2", "speaker": "ada", "text": "Nobody trusts the stage almanac."}]
        p = ROOT / STATE_REL / "scenes" / "stage_backend.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(d, indent=1), encoding="utf-8")
        cls.path = p.relative_to(ROOT).as_posix()
        with tp.Fakes():
            cls.plan = api.plan_shots(path=cls.path)
        assert cls.plan.get("job_id") and cls.plan.get("render_doc"), cls.plan

    def test_tool_schemas_carry_backend(self):
        for tool in ("render_preview", "render_final"):
            prop = api.TOOLS[tool]["input_schema"]["properties"]["backend"]
            self.assertEqual(prop["enum"], ["legacy", "stage"])
            self.assertEqual(api.check_arguments(tool, {"job_id": "x", "backend": "stage"}), [])
            self.assertEqual(api.check_arguments(tool, {"job_id": "x", "backend": "cycles"})[0]["path"], "/backend")
        from starforge import mcp_server
        listed = {t["name"]: t for t in mcp_server.tool_list()}
        self.assertIn("backend", listed["render_preview"]["inputSchema"]["properties"])
        r = api.call_tool("render_preview", {"job_id": self.plan["job_id"], "stills": [0.5], "backend": "cycles"})
        self.assertEqual(r["code"], "E_BAD_ARGUMENT")

    def test_preview_stage_backend_launches_the_stage_renderer(self):
        with self.tp.Fakes(), FakeBlender() as fb:
            r = api.render_preview(job_id=self.plan["job_id"], stills=[0.5, 1.0], backend="stage")
        self.assertTrue(r["ok"], r.get("message"))
        self.assertEqual(fb.renderers, [render.STAGE_RENDERER])
        self.assertEqual(r["backend"], "stage")
        self.assertEqual([Path(p).name for p in r["pngs"]], ["00012.png", "00024.png"])
        job = api.job_status(r["job_id"])["job"]
        self.assertEqual(job["params"]["backend"], "stage")
        self.assertIn("--render-doc", job["children"][0]["cmd"])

    def test_preview_default_follows_the_show_config(self):
        default = hermetic.live_show_backend("demo_show")      # the show's choice, read from the config
        with self.tp.Fakes(), FakeBlender() as fb:
            r = api.render_preview(job_id=self.plan["job_id"], stills=[0.5], strict=False)
        self.assertTrue(r["ok"], r.get("message"))
        self.assertEqual((fb.renderers, r["backend"]), ([render.RENDERERS[default]], default))
        for pinned in render.BACKENDS:                              # the env pin beats the show config
            # Strict for stage (as before); the legacy preflight refuses what a stage-planned doc keeps
            # (lighting playback), so legacy is launched non-strict, like the legacy default used to be.
            with self.tp.Fakes(), FakeBlender() as fb, hermetic.pin(renderer=pinned):
                r = api.render_preview(job_id=self.plan["job_id"], stills=[0.5], strict=pinned == "stage")
            self.assertTrue(r["ok"], r.get("message"))
            self.assertEqual((fb.renderers, r["backend"]), ([render.RENDERERS[pinned]], pinned))

    def test_bad_backend_launches_nothing(self):
        with self.tp.Fakes(), FakeBlender() as fb:
            r = api.render_preview(job_id=self.plan["job_id"], stills=[0.5], backend="stgae")
            f = api.render_final(path=self.path, backend="stgae")
        self.assertEqual((r["code"], r["issues"][0]["path"]), ("E_BAD_ARGUMENT", "/backend"))
        self.assertEqual(r["issues"][0]["fix"][0]["value"], "stage")
        self.assertEqual(f["code"], "E_BAD_ARGUMENT")
        self.assertEqual(fb.renderers, [])

    def test_stage_preflight_refusal_launches_nothing(self):
        with self.tp.Fakes(), FakeBlender() as fb, \
                mock.patch.object(SB, "preflight_doc", lambda d, **k: [{
                    "code": "E_BACKEND_UNSUPPORTED", "severity": "error", "path": "/events/0/type",
                    "message": "nope", "auto_fixable": False}]):
            r = api.render_preview(job_id=self.plan["job_id"], stills=[0.5], backend="stage")
        self.assertEqual(r["code"], "E_BACKEND_UNSUPPORTED")
        self.assertEqual(r["issues"][0]["source"], "starforge.render.stage_blender")
        self.assertEqual(fb.renderers, [])

    def test_final_stage_backend_chunks_through_the_stage_renderer(self):
        with self.tp.Fakes(), FakeBlender() as fb, mock.patch.object(api, "_show_render_root", lambda d: None):
            r = api.render_final(path=self.path, frames=[0, 5], chunk_frames=3, backend="stage")
        if r.get("code") == "E_RENDER_FINAL_BLOCKED":
            self.skipTest("final-level validation blocks this scene in this workspace: " + r["message"][:120])
        self.assertTrue(r["ok"], r.get("message"))
        self.assertEqual(fb.renderers, [render.STAGE_RENDERER] * 2)
        self.assertEqual(r["backend"], "stage")


if __name__ == "__main__":
    unittest.main()
