"""plan_shots pipeline, content-hash cache, job runner, GPU lock and render tools.

Everything here runs with test doubles for the slow external steps: TTS is
``fixtures/fake_build_v3.py`` (same CLI and result.json contract as build_v3), Blender is
``fixtures/fake_blender.py`` (same arguments and render_manifest.json as studio_scene.py), and
visemes / word timings are in-process fakes. The renderer's real pure preflight
(production/v3/studio_vocab.py) and the real compiler are used: this module tests the pipeline against the
legacy backend, pinned with env STARFORGE_RENDERER=legacy (hermetic.py), whatever renderer a show's config
selects (Stage v2 has its own tests: test_stage_backend*.py). All engine state goes to a fresh
``output/.starforge/tests/plan_jobs/<run>/`` (env STARFORGE_STATE_DIR), so the first plan is all
cache misses.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from starforge.project import ENGINE, ROOT

from starforge import api, cache, jobs, render  # noqa: E402
from starforge.jobs import gpu  # noqa: E402
from starforge.jobs.procs import pid_alive  # noqa: E402
from starforge.plan import pipeline, shots  # noqa: E402

import hermetic  # noqa: E402
import test_contract_render_doc as contract  # noqa: E402

# The render_final gate is exercised with a candidate avatar of the hermetic fixture presenter profiles
# (env STARFORGE_PRESENTERS_DIR, hermetic.py): the VRM 1.0 roundtrip registered as cy@v1_vrm1 with profile
# status 'candidate', which is never final-renderable. The live profiles are not read (variants are approved
# there after QA), and the pin reaches the job subprocesses. The renderer is pinned to the legacy
# backend these fakes and preflight expectations describe (see the module docstring).
CANDIDATE_VRM = hermetic.CANDIDATE_VRM
_PIN = hermetic.pin(presenters="with_candidate", renderer="legacy")

FIX = ROOT / "fixtures"
FAKE_TTS = FIX / "fake_build_v3.py"
FAKE_BLENDER = FIX / "fake_blender.py"
PROD_VOCAB = ROOT / "production" / "v3" / "studio_vocab.json"
STATE_REL = "output/.starforge/tests/plan_jobs/" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
_saved_env: dict = {}


def setUpModule():
    for k in ("STARFORGE_STATE_DIR", "FAKE_TTS_FAIL", "FAKE_BLENDER_SLEEP", "FAKE_BLENDER_FAIL"):
        _saved_env[k] = os.environ.get(k)
        os.environ.pop(k, None)
    os.environ["STARFORGE_STATE_DIR"] = STATE_REL
    (ROOT / STATE_REL).mkdir(parents=True, exist_ok=False)
    _PIN.start()


def tearDownModule():
    _PIN.stop()
    for k, v in _saved_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def state() -> Path:
    return ROOT / STATE_REL


def tts_calls() -> list[dict]:
    p = state() / "fake_tts_calls.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.is_file() else []


CALLS: dict = {"visemes": [], "words": []}


def fake_visemes(wav, text, fps, line_id):
    CALLS["visemes"].append(line_id)
    d = state() / "fake_visemes"
    d.mkdir(exist_ok=True)
    p = d / f"{cache.sha256_json([cache.sha256_file(wav), text, fps, line_id])}.json"
    p.write_text(json.dumps({"schema": "starforge.visemes/1", "line_id": line_id, "text": text}), encoding="utf-8")
    return {"path": str(p), "backend": "fake-1", "frame_count": 1, "duration": 1.0}


def fake_words(wav):
    CALLS["words"].append(Path(wav).name)
    return [{"word": "hello", "start": 0.05, "end": 0.3}, {"word": "there", "start": 0.35, "end": 0.6}]


class Fakes:
    """Patch the pipeline's external steps (TTS subprocess, visemes, words) and pin the renderer vocab."""

    def __init__(self, tts_ok: bool = True):
        self.tts_ok = tts_ok
        self.patches = []

    def __enter__(self):
        R = pipeline.RUNTIME
        self.patches = [
            mock.patch.object(R, "tts_command", lambda: [sys.executable, str(FAKE_TTS)]),
            mock.patch.object(R, "tts_available", (lambda: (True, "fake")) if self.tts_ok else
                              (lambda: (False, "no TTS model cached under local-models/huggingface (test)"))),
            mock.patch.object(R, "tts_version", lambda: {"fake": 1}),
            mock.patch.object(R, "visemes", fake_visemes),
            mock.patch.object(R, "visemes_version", lambda: {"fake": 1}),
            mock.patch.object(R, "words", fake_words),
            mock.patch.object(R, "voice_prompt_status", lambda prompt: (True, None)),
            mock.patch.dict(os.environ, {"STARFORGE_STUDIO_VOCAB": str(PROD_VOCAB)}),
        ]
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.stop()


class FakeBlender:
    """render_preview / render_final launch fake_blender.py with the renderer's real argument list."""

    def __enter__(self):
        orig = render.blender_command

        def cmd(blender, **kw):
            real = orig(blender, **kw)
            return [sys.executable, str(FAKE_BLENDER)] + real[real.index("--"):]
        self.patches = [mock.patch.object(render, "find_blender", lambda: Path(sys.executable)),
                        mock.patch.object(render, "blender_command", cmd)]
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.stop()


def three_line_scene(sid: str, tag: str = "") -> dict:
    """Three lines without audio. ``tag`` makes the texts (and so the TTS cache keys) unique to a test."""
    sc = api.scaffold_scene("demo_show", scene_id=sid)
    assert sc["ok"], sc
    doc = sc["scene"]
    doc["lines"] = [{"id": "L1", "speaker": "cy", "text": f"It will rain, says the almanac{tag}."},
                    {"id": "L2", "speaker": "ada", "text": f"Nobody trusts the almanac{tag}."},
                    {"id": "L3", "speaker": "bo", "text": f"I print the almanac{tag}, actually."}]
    return doc


def write_scene(doc: dict, name: str) -> str:
    p = state() / "scenes" / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return p.relative_to(ROOT).as_posix()


def pilot_slice(renderable: bool) -> dict:
    sc = contract.pilot_slice_scene(renderable=renderable)
    sc["show"] = "demo_show"
    return sc


def stage(r: dict, name: str) -> dict:
    return next(s for s in r["stages"] if s["name"] == name)


def codes(r: dict) -> list[str]:
    return [i["code"] for i in r.get("issues") or []]


ALL_ISSUES: list[dict] = []


def assert_gpu_released(tc: unittest.TestCase, job_id: str | None = None) -> None:
    """gpu.py keeps the lock record after release, marked ``released: true`` (diagnostics), and frees the
    OS mutex."""
    tc.assertTrue(gpu.lock_path().is_file())
    h = gpu.read_holder()
    tc.assertTrue(h and h.get("released"), h)
    tc.assertTrue(h.get("released_at"), h)
    if job_id is not None:
        tc.assertEqual(h.get("job_id"), job_id)
    tc.assertFalse(gpu.mutex_held())


def keep(r: dict) -> dict:
    ALL_ISSUES.extend(r.get("issues") or [])
    return r


# ------------------------------------------------------------------------------------------ cache
class CacheTests(unittest.TestCase):
    def test_canonical_json(self):
        a = cache.canonical_json({"b": 1.0, "a": [0.1234567891, -0.0, (1, 2)], "c": Path("x/y")})
        self.assertEqual(a, b'{"a":[0.123457,0,[1,2]],"b":1,"c":"x/y"}')
        self.assertEqual(cache.canonical_json({"x": 1}), cache.canonical_json({"x": 1.0000000001}))
        with self.assertRaises(cache.CacheError):
            cache.canonical_json({"x": float("nan")})

    def test_key_covers_inputs_versions_and_upstream(self):
        k = cache.make_key("visemes", {"t": "a"}, versions={"v": 1}, upstream=["u"])
        self.assertEqual(k, cache.make_key("visemes", {"t": "a"}, versions={"v": 1}, upstream=["u"]))
        self.assertEqual(len({k, cache.make_key("visemes", {"t": "b"}, versions={"v": 1}, upstream=["u"]),
                              cache.make_key("visemes", {"t": "a"}, versions={"v": 2}, upstream=["u"]),
                              cache.make_key("visemes", {"t": "a"}, versions={"v": 1}, upstream=["w"]),
                              cache.make_key("words", {"t": "a"}, versions={"v": 1}, upstream=["u"])}), 5)
        with self.assertRaises(cache.CacheError):
            cache.make_key("Bad Stage", {})

    def test_put_lookup_never_overwrite(self):
        key = cache.make_key("unit", {"n": time.time()})
        self.assertIsNone(cache.lookup("unit", key))
        src = state() / "unit_src.bin"
        src.write_bytes(b"abc")
        e = cache.put("unit", key, {"answer": 42}, files={"data.bin": src, "note.txt": b"hi"})
        self.assertEqual(e.dir, state() / "cache" / "unit" / key)
        self.assertEqual(e.file("data.bin").read_bytes(), b"abc")
        again = cache.put("unit", key, {"answer": 0}, files={"other.bin": b"x"})
        self.assertEqual(again.outputs, {"answer": 42})            # first entry kept
        self.assertFalse((e.dir / "other.bin").exists())
        self.assertEqual(cache.lookup("unit", key).outputs["answer"], 42)
        with self.assertRaises(cache.CacheError):
            cache.put("unit", cache.make_key("unit", {"m": 1}), {}, files={"../escape": b"x"})

    def test_lookup_rejects_incomplete_entry(self):
        key = cache.make_key("unit", {"incomplete": time.time()})
        d = cache.entry_dir("unit", key)
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps({"stage": "unit", "key": key, "files": ["missing.bin"],
                                                     "outputs": {}}), encoding="utf-8")
        self.assertIsNone(cache.lookup("unit", key))

    def test_state_dir_must_stay_under_output(self):
        for bad in ("shows/x", "C:/Windows/Temp/x", "output/../starforge"):
            with mock.patch.dict(os.environ, {"STARFORGE_STATE_DIR": bad}):
                with self.assertRaises(cache.CacheError):
                    cache.state_dir()


# --------------------------------------------------------------------------------------- gpu lock
class GpuLockTests(unittest.TestCase):
    def test_exclusive_and_released(self):
        with gpu.GpuLock(job_id="t1", purpose="unit", timeout=1, wait_external=False) as a:
            self.assertTrue(gpu.lock_path().is_file())
            self.assertEqual(gpu.read_holder()["pid"], os.getpid())
            t0 = time.monotonic()
            with self.assertRaises(gpu.GpuBusy) as cm:
                gpu.GpuLock(job_id="t2", timeout=0.4, poll=0.1, wait_external=False).acquire()
            self.assertLess(time.monotonic() - t0, 3)
            self.assertEqual(cm.exception.holder["job_id"], "t1")
            a.set_child(12345)
            self.assertEqual(gpu.read_holder()["child_pid"], 12345)
        assert_gpu_released(self, "t1")

    def test_stale_lock_of_dead_process_is_recovered(self):
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        self.assertFalse(pid_alive(p.pid))
        gpu.lock_path().parent.mkdir(parents=True, exist_ok=True)
        gpu.lock_path().write_text(json.dumps({"pid": p.pid, "job_id": "crashed", "token": "x"}), encoding="utf-8")
        self.assertTrue(gpu.status()["stale"])
        with gpu.GpuLock(job_id="t3", timeout=2, wait_external=False) as lk:
            self.assertEqual(lk.recovered[0]["job_id"], "crashed")
            self.assertEqual(gpu.read_holder()["job_id"], "t3")
        assert_gpu_released(self, "t3")

    def test_pid_alive_is_a_probe(self):
        self.assertTrue(pid_alive(os.getpid()))
        self.assertFalse(pid_alive(0))
        self.assertFalse(pid_alive(None))


# ------------------------------------------------------------------------------------- job runner
class JobRunnerTests(unittest.TestCase):
    def test_foreground_job_with_subprocess_logs(self):
        job = jobs.create("plan", scene_id="unit", scene_rev=3)

        def body(ctx):
            r = ctx.run([sys.executable, "-c", "print('hello from child')"], log="child")
            ctx.progress({"name": "child", "cache": "off", "seconds": r["seconds"]})
            return {"ok": True, "result": {"rc": r["returncode"], "log": r["stdout"]}}
        rec = jobs.run(job, body)
        self.assertEqual(rec["status"], "done")
        self.assertEqual(rec["result"]["rc"], 0)
        self.assertIn("hello from child", (ROOT / rec["result"]["log"]).read_text(encoding="utf-8"))
        self.assertEqual([c["running"] for c in rec["children"]], [False])
        self.assertEqual(rec["stages"][0]["name"], "child")
        self.assertEqual(rec["runner_pid"], os.getpid())
        self.assertEqual(api.job_status(job["id"])["job"]["status"], "done")

    def test_crash_becomes_failed_job(self):
        rec = jobs.run(jobs.create("plan"), lambda ctx: 1 / 0)
        self.assertEqual(rec["status"], "failed")
        self.assertEqual(rec["issues"][0]["code"], "E_INTERNAL")
        self.assertIn("ZeroDivisionError", rec["issues"][0]["message"])

    def test_subprocess_timeout(self):
        rec = jobs.run(jobs.create("render_preview"), lambda ctx: ctx.run(
            [sys.executable, "-c", "import time; time.sleep(30)"], log="slow", timeout=1) and {"ok": True})
        self.assertEqual(rec["status"], "failed")
        self.assertEqual(rec["issues"][0]["code"], "E_JOB_TIMEOUT")

    def test_cancel_terminates_running_subprocess(self):
        job = jobs.create("render_preview", scene_id="cancel-unit")
        jobs.run(job, lambda ctx: ctx.run([sys.executable, "-c", "import time; time.sleep(60)"], log="sleeper")
                 and {"ok": True}, background=True)
        child = None
        for _ in range(100):
            kids = (jobs.load(job["id"]) or {}).get("children") or []
            if kids and kids[0].get("running"):
                child = kids[0]["pid"]
                break
            time.sleep(0.1)
        self.assertIsNotNone(child)
        t0 = time.monotonic()
        r = api.cancel_job(job["id"])
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["status"], "cancelled")
        self.assertLess(time.monotonic() - t0, 20)
        for _ in range(50):
            if not pid_alive(child):
                break
            time.sleep(0.1)
        self.assertFalse(pid_alive(child))
        self.assertEqual(jobs.wait(job["id"], timeout=10)["status"], "cancelled")
        again = api.cancel_job(job["id"])
        self.assertEqual((again["ok"], again["cancelled"]), (True, False))

    def test_abandoned_running_job_is_reported_failed(self):
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        job = jobs.create("render_final", scene_id="abandoned-unit")
        jobs.update(job["id"], status="running", runner_pid=p.pid)
        r = api.job_status(job["id"])
        self.assertEqual(r["job"]["status"], "failed")
        self.assertIn("E_JOB_ABANDONED", codes(r))

    def test_list_jobs_and_bad_ids(self):
        a = jobs.create("plan", scene_id="list-unit")
        jobs.run(a, lambda ctx: {"ok": True, "result": {}})
        r = api.list_jobs(kind="plan", scene_id="list-unit")
        self.assertTrue(r["ok"])
        self.assertEqual([j["id"] for j in r["jobs"]][0], a["id"])
        self.assertIn("gpu", r)
        self.assertEqual(api.list_jobs(kind="plans")["code"], "E_BAD_ARGUMENT")
        bad = api.job_status(a["id"][:-1])
        self.assertEqual(bad["code"], "E_JOB_NOT_FOUND")
        self.assertEqual(bad["issues"][0]["did_you_mean"][0], a["id"])
        self.assertEqual(api.call_tool("job_status", {})["issues"][0]["path"], "/job_id")


# ------------------------------------------------------------------------------------- pipeline
class PlanPipelineTests(unittest.TestCase):
    def test_one_line_edit_reruns_only_that_line(self):
        doc = three_line_scene("plan-edit-unit", " (edit test)")
        path = write_scene(doc, "edit")
        with Fakes():
            n0 = len(tts_calls())
            r1 = keep(api.plan_shots(path=path, stages=["words", "visemes"]))
            self.assertTrue(r1["ok"], r1.get("message"))
            self.assertEqual(r1["status"], "done")
            for name in ("tts", "words", "visemes"):
                s = stage(r1, name)
                self.assertEqual((s["cache"], s["hits"], s["misses"]), ("miss", 0, 3), name)
            self.assertEqual(tts_calls()[n0:], [{"lines": ["L1", "L2", "L3"], "rerender": "", "seed": 0,
                                                 "takes": pipeline.TTS_TAKES}])
            rd = json.loads((ROOT / r1["render_doc"]).read_text(encoding="utf-8"))
            self.assertEqual([ln["id"] for ln in rd["lines"]], ["L1", "L2", "L3"])
            for ln in rd["lines"]:
                self.assertTrue(ln["audio_path"].startswith(STATE_REL + "/cache/tts/"), ln["audio_path"])
                self.assertTrue(ln["visemes"].startswith(STATE_REL + "/cache/visemes/"))
                self.assertTrue((ROOT / ln["audio_path"]).is_file())
            self.assertTrue(rd["mix"].endswith("/mix.wav") and (ROOT / rd["mix"]).is_file())
            self.assertEqual((rd["width"], rd["height"]), (640, 360))
            self.assertGreater(r1["estimate"]["frames"], 0)
            self.assertGreater(r1["estimate"]["seconds_final"], r1["estimate"]["seconds_preview"])
            # unchanged: every stage is a cache hit and TTS is not launched
            n1 = len(tts_calls())
            r2 = keep(api.plan_shots(path=path, stages=["words", "visemes"]))
            self.assertTrue(r2["ok"])
            self.assertEqual({s["name"]: s["cache"] for s in r2["stages"]},
                             {"validate": "off", "tts": "hit", "timing": "hit", "words": "hit", "visemes": "hit",
                              "shots": "hit", "lighting": "hit", "compile": "hit"})
            self.assertEqual(len(tts_calls()), n1)
            self.assertNotEqual(r2["job_id"], r1["job_id"])
            # one line edited: only that line's tts / words / visemes run again
            doc["lines"][1]["text"] = "Nobody, and I mean nobody, trusts the almanac."
            path2 = write_scene(doc, "edit-2")
            vis0, words0 = len(CALLS["visemes"]), len(CALLS["words"])
            r3 = keep(api.plan_shots(path=path2, stages=["words", "visemes"]))
            self.assertTrue(r3["ok"], r3.get("message"))
            for name in ("tts", "words", "visemes"):
                s = stage(r3, name)
                self.assertEqual((s["hits"], s["misses"], s["missed"]), (2, 1, ["L2"]), name)
            self.assertEqual(tts_calls()[n1:], [{"lines": ["L2"], "rerender": "", "seed": 0,
                                                 "takes": pipeline.TTS_TAKES}])
            self.assertEqual(CALLS["visemes"][vis0:], ["L2"])
            self.assertEqual(len(CALLS["words"]) - words0, 1)
            rd3 = json.loads((ROOT / r3["render_doc"]).read_text(encoding="utf-8"))
            by1 = {ln["id"]: ln for ln in rd["lines"]}
            by3 = {ln["id"]: ln for ln in rd3["lines"]}
            self.assertEqual(by3["L1"]["audio_path"], by1["L1"]["audio_path"])
            self.assertNotEqual(by3["L2"]["audio_path"], by1["L2"]["audio_path"])
            self.assertGreater(by3["L2"]["duration"], by1["L2"]["duration"])
            self.assertGreater(by3["L3"]["start"], by1["L3"]["start"])   # later line laid out after the longer one

    def test_imported_audio_is_reused_and_a_text_edit_resynthesizes_one_line(self):
        doc = pilot_slice(renderable=True)
        path = write_scene(doc, "pilot-reuse")
        with Fakes():
            n0 = len(tts_calls())
            r1 = keep(api.plan_shots(path=path, stages=["visemes"]))
            self.assertTrue(r1["ok"], r1.get("message"))
            s = stage(r1, "tts")
            self.assertEqual((s["cache"], s["hits"], s["misses"]), ("hit", 3, 0))
            self.assertEqual(len(tts_calls()), n0)                         # TTS never launched
            self.assertNotIn("words", [x["name"] for x in r1["stages"]])
            rd1 = json.loads((ROOT / r1["render_doc"]).read_text(encoding="utf-8"))
            src = {ln["id"]: ln for ln in contract.pilot_slice_timeline()["lines"]}
            for ln in rd1["lines"]:
                self.assertEqual(ln["audio_path"], src[ln["id"]]["audio_path"])
                self.assertEqual(ln["start"], src[ln["id"]]["start"])
            self.assertEqual(stage(r1, "timing")["outputs"]["changed"], [])
            # edit the middle line: only it is synthesized; the line after it moves by the duration change
            mid = doc["lines"][1]["id"]
            doc["lines"][1]["text"] = "Completely different words now."
            r2 = keep(api.plan_shots(path=write_scene(doc, "pilot-reuse-2"), stages=["visemes"]))
            self.assertTrue(r2["ok"], r2.get("message"))
            s2 = stage(r2, "tts")
            self.assertEqual((s2["hits"], s2["misses"], s2["missed"]), (2, 1, [mid]))
            self.assertEqual(tts_calls()[n0:][-1]["lines"], [mid])
            self.assertEqual(stage(r2, "visemes")["missed"], [mid])
            rd2 = json.loads((ROOT / r2["render_doc"]).read_text(encoding="utf-8"))
            a, b = ({ln["id"]: ln for ln in d["lines"]} for d in (rd1, rd2))
            first, last = doc["lines"][0]["id"], doc["lines"][2]["id"]
            self.assertEqual(b[first]["start"], a[first]["start"])
            delta = b[mid]["duration"] - a[mid]["duration"]
            self.assertAlmostEqual(b[last]["start"], a[last]["start"] + delta, places=5)
            self.assertNotEqual(rd2.get("mix"), rd1.get("mix"))
            self.assertTrue((ROOT / rd2["mix"]).is_file())
            # tts='reuse' keeps the stale audio and says so
            r3 = keep(api.plan_shots(path=write_scene(doc, "pilot-reuse-3"), stages=[], tts="reuse"))
            self.assertIn("W_PLAN_AUDIO_STALE", codes(r3))
            self.assertEqual(stage(r3, "tts")["misses"], 0)

    def test_missing_tts_model_is_reported_and_nothing_launched(self):
        doc = three_line_scene("plan-no-model-unit")
        doc["lines"][0]["text"] = "A line nobody has synthesized yet."
        with Fakes(tts_ok=False):
            n0 = len(tts_calls())
            r = keep(api.plan_shots(doc))
            self.assertFalse(r["ok"])
            self.assertEqual(r["code"], "E_TTS_FAILED")
            self.assertEqual(r["error_kind"], "runtime")
            self.assertIn("I_NETWORK_REQUIRED", codes(r))
            self.assertEqual(len(tts_calls()), n0)
            self.assertEqual(r["status"], "failed")
            self.assertIsNone(r["render_doc"])
            self.assertEqual(stage(r, "tts")["status"], "failed")
            reuse = keep(api.plan_shots(doc, tts="reuse"))
            self.assertEqual(reuse["code"], "E_PLAN_AUDIO_MISSING")
            self.assertEqual(reuse["issues"][0]["path"], "/lines/0")

    def test_tts_subprocess_failure_surfaces_its_issues(self):
        doc = three_line_scene("plan-tts-fail-unit")
        doc["lines"][2]["text"] = "This one fails to synthesize."
        with Fakes(), mock.patch.dict(os.environ, {"FAKE_TTS_FAIL": "1"}):
            r = keep(api.plan_shots(doc))
        self.assertEqual(r["code"], "E_TTS_FAILED")
        self.assertIn("I_NETWORK_REQUIRED", codes(r))
        self.assertIn("starforge.voice.tts.build_v3", [i.get("source") for i in r["issues"]])
        job = api.job_status(r["job_id"])["job"]
        self.assertTrue(any(c["log"] == "tts" for c in job["children"]))

    def test_words_unavailable_is_a_warning(self):
        from starforge.replay.cues import WordTimingsUnavailable

        def no_model(wav):
            raise WordTimingsUnavailable("E_WHISPER_MODEL_NOT_CACHED", "model 'small' is not cached", "fetch it")
        doc = three_line_scene("plan-words-unit")
        with Fakes(), mock.patch.object(pipeline.RUNTIME, "words", no_model), \
                mock.patch.object(pipeline.RUNTIME, "words_version", lambda: {"model": "none-test"}):
            r = keep(api.plan_shots(doc, stages=["words"]))
        self.assertTrue(r["ok"], r.get("message"))
        self.assertIn("W_PLAN_WORDS_UNAVAILABLE", codes(r))
        self.assertIn("I_NETWORK_REQUIRED", codes(r))
        self.assertEqual(stage(r, "words")["status"], "unavailable")

    def test_default_shot_policy_and_locks(self):
        doc = three_line_scene("plan-shots-unit")
        doc["lines"] += [{"id": f"L{i}", "speaker": ["cy", "ada", "bo"][i % 3],
                          "text": "More words so that time passes in this scene, quite a few of them."}
                         for i in range(4, 12)]
        with Fakes():
            r = keep(api.plan_shots(doc, stages=[], detail="full"))
            self.assertTrue(r["ok"], r.get("message"))
            sh = r["shots"]
            self.assertEqual((sh[0]["t"], sh[0]["camera"], sh[0]["source"]), (0, "ext_wide", "policy"))
            cams = {s["camera"] for s in sh}
            self.assertTrue({"cu_cy", "cu_ada", "cu_bo"} & cams, cams)
            self.assertIn("med_ada", cams | {"med_cy", "med_bo"} and cams)
            self.assertEqual(r["shot_count"]["policy"], len(sh))
            gaps = [b["t"] - a["t"] for a, b in zip(sh, sh[1:])]
            self.assertGreaterEqual(min(gaps), shots.load_rules()["min_cut_s"] - 1e-6)
            self.assertIn("documents", r)
            self.assertTrue(any(lk.get("x_legacy", {}).get("source") == "shot_policy" for lk in
                                r["documents"]["resolved_scene"]["tracks"]["camera"]["locks"]))
            # a lock wins inside its window; camera.auto = none means locks only
            doc["tracks"].setdefault("camera", {})["locks"] = [{"at": "L2.start", "shot": "two_shot",
                                                                "subject": ["ada", "bo"], "min_hold": 1.0}]
            r2 = keep(api.plan_shots(doc, stages=[]))
            locked = [s for s in r2["shots"] if s["source"] == "lock"]
            self.assertEqual([s["camera"] for s in locked], ["two_ada_bo"])
            t = locked[0]["t"]
            self.assertFalse([s for s in r2["shots"] if s["source"] == "policy" and t <= s["t"] < t + 3.0])
            doc["tracks"]["camera"]["auto"] = "none"
            r3 = keep(api.plan_shots(doc, stages=[]))
            self.assertEqual([s["source"] for s in r3["shots"]], ["lock"])
            # shot rules are data; bad overrides come back with a fix restoring the default
            doc["tracks"]["camera"]["auto"] = None
            doc["plan"] = {"shot_rules": {"min_cut_s": -1}}
            bad = keep(api.plan_shots(doc, stages=[]))
            self.assertEqual(bad["code"], "E_SHOT_RULES_INVALID")
            self.assertEqual(bad["issues"][0]["path"], "/plan/shot_rules/min_cut_s")
            self.assertEqual(bad["issues"][0]["fix"][0]["value"], shots.load_rules()["min_cut_s"])

    def test_show_level_shot_rules_moves_and_graphic_safe(self):
        # a show config's plan.shot_rules sit under the scene's own; a wide rhythm with moving wides, and a title
        # card that would open on an authored close-up waits for the next clear shot (resolved scene only)
        doc = three_line_scene("plan-shots-show-rules", tag=" (show rules)")
        doc["lines"] += [{"id": f"L{i}", "speaker": ["cy", "ada", "bo"][i % 3],
                          "text": f"More words so that time passes in this scene, quite a few of them {i}."}
                         for i in range(4, 12)]
        doc["tracks"].setdefault("camera", {})["locks"] = [{"at": "L5.start", "shot": "cu_single",
                                                            "subject": "cy", "min_hold": 1.0}]
        doc["tracks"]["graphics"] = [{"at": "L5.start", "type": "title_card", "duration": 3.0,
                                      "params": {"title": "Segment"}}]
        show = {"wide_rhythm": {"max_gap_s": 6.0, "max_singles": 2, "hold_s": 2.5}, "wide_moves": {"share": 1.0},
                "graphic_safe": {"graphics": ["title_card"], "max_delay_s": 30.0}}
        with Fakes(), mock.patch.object(pipeline, "_show_shot_rules", lambda _show: dict(show)):
            r = keep(api.plan_shots(doc, stages=[], detail="full"))
            self.assertTrue(r["ok"], r.get("message"))
            rep = stage(r, "shots")["outputs"]
            self.assertTrue(rep["show_rules"])
            self.assertEqual(rep["graphic_delays"], 1)
            self.assertGreater(rep["moving_wides"], 0)
            res = r["documents"]["resolved_scene"]
            g = res["tracks"]["graphics"][0]
            self.assertEqual(g["x_legacy"]["graphic_safe"]["authored_at"], "L5.start")
            self.assertIsInstance(g["at"], (int, float))
            self.assertNotIn("x_legacy", doc["tracks"]["graphics"][0])          # the agent's scene is untouched
            moving = [s for s in r["shots"] if s.get("move")]
            self.assertTrue(moving)
            self.assertTrue(all(s["shot"] in ("ext_wide", "med_wide") and s["source"] == "policy" for s in moving))
            self.assertTrue({m["move"]["type"] for m in moving} <= {"pan_wide", "arc_wide"})
            wides = [s["t"] for s in r["shots"] if s["shot"] in ("ext_wide", "med_wide")]
            self.assertGreater(len(wides), 2)
            # the scene's own plan.shot_rules win over the show's
            doc["plan"] = {"shot_rules": {"wide_moves": {"share": 0.0}}}
            r2 = keep(api.plan_shots(doc, stages=[]))
            self.assertFalse([s for s in r2["shots"] if s.get("move")])
            self.assertEqual(stage(r2, "shots")["outputs"]["moving_wides"], 0)

    def test_policy_unit(self):
        rules = shots.load_rules({"reestablish": {"every_s": 5.0}})
        lines = [{"id": f"L{i}", "speaker": "a" if i % 2 else "b", "start": 3.0 * i, "end": 3.0 * i + 2.8}
                 for i in range(6)]
        locks = shots.policy_locks(lines, rules, duration=20.0)
        self.assertEqual(locks[0]["at"], 0.0)
        self.assertEqual(locks[0]["shot"], "ext_wide")
        self.assertTrue(all(lk["x_legacy"]["source"] == shots.SOURCE for lk in locks))
        wides = [lk["at"] for lk in locks if lk["shot"] == "ext_wide"]
        self.assertGreaterEqual(len(wides), 2)
        held = shots.policy_locks(lines, rules, windows=[(5.0, 10.0)], duration=20.0)
        self.assertFalse([lk for lk in held if 5.0 <= lk["at"] < 10.0])
        overlap = shots.policy_locks([{"id": "A", "speaker": "a", "start": 0.0, "end": 6.0},
                                      {"id": "B", "speaker": "b", "start": 4.0, "end": 8.0}], rules)
        self.assertIn("med_wide", [lk["shot"] for lk in overlap])

    def test_performance_stage_is_opt_in(self):
        doc = three_line_scene("plan-perf-unit")
        with Fakes():
            r0 = keep(api.plan_shots(doc))
            self.assertNotIn("performance", [s["name"] for s in r0["stages"]])
            doc["plan"] = {"auto_performance": True, "seed": 4}
            r1 = keep(api.plan_shots(doc, detail="full"))
            self.assertTrue(r1["ok"], r1.get("message"))
            self.assertEqual(stage(r1, "performance")["cache"], "miss")
            res = r1["documents"]["resolved_scene"]
            auto = [g for g in res["tracks"]["gestures"] if g.get("auto")]
            self.assertTrue(auto)
            import importlib.util as ilu
            spec = ilu.spec_from_file_location("_t_vocab", ROOT / "production" / "v3" / "studio_vocab.py")
            sv = ilu.module_from_spec(spec)
            spec.loader.exec_module(sv)
            self.assertEqual({g["gesture"] for g in auto} - {k for k, v in sv.GESTURES.items()
                                                             if v["status"] == "implemented"}, set())
            self.assertEqual(stage(keep(api.plan_shots(doc)), "performance")["cache"], "hit")
            self.assertIn("performance", [s["name"] for s in
                                          keep(api.plan_shots(three_line_scene("plan-perf-unit"),
                                                              stages=["performance"]))["stages"]])
            # the scene file itself is never changed
            self.assertNotIn("auto", json.dumps(doc["tracks"]))

    def test_strict_preflight_points_into_the_scene(self):
        raw = pilot_slice(renderable=False)
        with Fakes():
            r = keep(api.plan_shots(raw, stages=[]))
            self.assertFalse(r["ok"])
            self.assertEqual(r["status"], "done")
            self.assertTrue(r["render_doc"])
            self.assertFalse(r["render_ready"])
            self.assertTrue(r["render_ready_nonstrict"])
            bad = [i for i in r["issues"] if i["code"] == "E_BACKEND_UNSUPPORTED"]
            self.assertEqual(sorted(i["got"] for i in bad), ["facepalm", "nod"])
            for i in bad:
                self.assertRegex(i["path"], r"^/tracks/gestures/\d+/gesture$")
                self.assertEqual(contract.pointer_get(raw, i["path"]), i["got"])
                self.assertEqual([op["op"] for op in i["fix"]], ["test", "remove"])   # guarded
            from starforge.validate import apply_patch
            fixed = apply_patch(raw, r["fix_patch"])           # one ordered patch for all of them
            ok = keep(api.plan_shots(fixed, stages=[]))
            self.assertTrue(ok["ok"], ok.get("message"))
            self.assertTrue(keep(api.plan_shots(raw, stages=[], strict=False))["ok"])

    def test_preflight_paths_survive_replaced_auto_entries(self):
        doc = three_line_scene("plan-autoshift-unit")
        doc["plan"] = {"auto_performance": True}
        doc["tracks"]["gestures"] = [
            {"actor": "cy", "at": "L1.start+0.2", "gesture": "nod", "auto": True},   # replaced by the planner
            {"actor": "ada", "at": "L2.start+0.3", "gesture": "nod"}]                # authored, unsupported
        with Fakes():
            r = keep(api.plan_shots(doc, stages=["performance"]))
        bad = [i for i in r["issues"] if i["code"] == "E_BACKEND_UNSUPPORTED"]
        self.assertEqual([(i["path"], i["got"]) for i in bad], [("/tracks/gestures/1/gesture", "nod")])
        self.assertEqual(bad[0]["fix"], [{"op": "test", "path": "/tracks/gestures/1/gesture", "value": "nod"},
                                         {"op": "remove", "path": "/tracks/gestures/1"}])

    def test_force_and_argument_errors(self):
        doc = three_line_scene("plan-args-unit")
        with Fakes():
            keep(api.plan_shots(doc))
            r = keep(api.plan_shots(doc, force=["visemes:L1", "compile"]))
            self.assertEqual(stage(r, "visemes")["missed"], ["L1"])
            self.assertEqual(stage(r, "tts")["misses"], 0)
        e = api.plan_shots(doc, stages=["visemez"])
        self.assertEqual((e["code"], e["issues"][0]["path"], e["issues"][0]["did_you_mean"]),
                         ("E_BAD_ARGUMENT", "/stages/0", ["visemes"]))
        self.assertEqual(api.plan_shots(doc, tts="reus")["issues"][0]["fix"][0]["value"], "reuse")
        self.assertEqual(api.plan_shots(doc, profile="huge")["code"], "E_BAD_ARGUMENT")
        self.assertEqual(api.plan_shots(doc, force=["bogus:L1"])["code"], "E_BAD_ARGUMENT")
        self.assertEqual(api.plan_shots({"schema": "nope"})["code"], "E_NOT_A_SCENE")
        self.assertEqual(api.call_tool("plan_shots", {"pth": "x"})["issues"][0]["did_you_mean"], ["path"])

    def test_issues_follow_the_issue_schema_and_catalogue(self):
        import jsonschema
        schema = json.loads((ENGINE / "schemas" / "issue.schema.json").read_text(encoding="utf-8"))
        cat = api.get_schema("issue_codes")["schema"]["codes"]
        with Fakes(tts_ok=False):
            keep(api.plan_shots(three_line_scene("plan-issues-unit")))
        self.assertGreater(len(ALL_ISSUES), 5)
        for i in ALL_ISSUES:
            jsonschema.validate(i, schema)
            self.assertIn(i["code"], cat)
            self.assertEqual(cat[i["code"]]["severity"], i["severity"], i["code"])
        import re
        for f in ("starforge/plan/pipeline.py", "starforge/plan/stage_kit.py", "starforge/plan/speech.py",
                  "starforge/plan/shots.py", "starforge/jobs/__init__.py",
                  "starforge/jobs/gpu.py", "starforge/render/__init__.py"):
            found = set(re.findall(r"[\"']([EWI]_[A-Z][A-Z0-9_]+)[\"']", (ENGINE.parent / f).read_text(encoding="utf-8")))
            self.assertEqual(sorted(found - set(cat)), [], f)


# ---------------------------------------------------------------------------------------- render
class RenderToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = three_line_scene("render-unit")
        cls.doc.pop("show", None)       # renders stay under the test state dir
        cls.path = write_scene(cls.doc, "render")
        with Fakes():
            cls.plan = api.plan_shots(path=cls.path)
        assert cls.plan["ok"], cls.plan

    def test_preview_stills_hold_the_gpu_lock(self):
        with Fakes(), FakeBlender():
            r = keep(api.render_preview(job_id=self.plan["job_id"], stills=[0.5, 1.0]))
        self.assertTrue(r["ok"], r.get("message"))
        self.assertEqual(r["status"], "done")
        self.assertEqual(r["plan_job"], self.plan["job_id"])
        self.assertEqual(r["output_dir"], f"{STATE_REL}/renders/{r['job_id']}")
        self.assertEqual([Path(p).name for p in r["pngs"]], ["00012.png", "00024.png"])
        self.assertTrue(all((ROOT / p).is_file() for p in r["pngs"]))
        self.assertTrue((ROOT / r["contact_sheet"]).is_file())
        self.assertEqual([f["frame"] for f in r["frames"]], [12, 24])
        self.assertTrue(all(f["camera"] for f in r["frames"]))
        m = json.loads((ROOT / r["render"]["manifest"]).read_text(encoding="utf-8"))
        self.assertEqual((m["gpu_lock_holder"]["pid"], m["gpu_lock_holder"]["job_id"]), (os.getpid(), r["job_id"]))
        self.assertTrue(m["strict"])
        assert_gpu_released(self, r["job_id"])
        job = api.job_status(r["job_id"])["job"]
        self.assertEqual(job["kind"], "render_preview")
        self.assertIn("--render-doc", job["children"][0]["cmd"])

    def test_preview_from_scene_replans_from_cache(self):
        with Fakes(), FakeBlender():
            r = keep(api.render_preview(path=self.path, frames=[0, 2]))
        self.assertTrue(r["ok"], r.get("message"))
        self.assertEqual(len(r["pngs"]), 3)
        plan = api.job_status(r["plan_job"])
        self.assertEqual({s["cache"] for s in plan["stages"] if s["name"] != "validate"}, {"hit"})

    def test_preview_argument_checks(self):
        jid = self.plan["job_id"]
        e = api.render_preview(job_id=jid, stills=[999.0])
        self.assertEqual((e["code"], e["issues"][0]["path"]), ("E_BAD_ARGUMENT", "/stills/0"))
        self.assertLess(e["issues"][0]["fix"][0]["value"], 999)
        self.assertEqual(api.render_preview(job_id=jid)["code"], "E_BAD_ARGUMENT")
        self.assertEqual(api.render_preview(job_id=jid, frames=[0, 5000])["code"], "E_BAD_ARGUMENT")
        self.assertEqual(api.render_preview(job_id=jid, stills=[0.1] * 13)["code"], "E_BAD_ARGUMENT")
        self.assertEqual(api.render_preview(job_id="plan-x", stills=[1])["code"], "E_JOB_NOT_FOUND")
        self.assertEqual(api.render_preview(job_id=jid, path=self.path, stills=[1])["code"], "E_BAD_ARGUMENT")

    def test_preflight_refusal_launches_nothing(self):
        raw = pilot_slice(renderable=False)
        raw["id"] = "render-refused-unit"
        with Fakes(), FakeBlender():
            r = keep(api.render_preview(raw, stills=[21.0]))
        self.assertEqual(r["code"], "E_BACKEND_UNSUPPORTED")
        self.assertEqual(api.list_jobs(kind="render_preview", scene_id="render-refused-unit")["jobs"], [])

    def test_render_failure_is_reported(self):
        with Fakes(), FakeBlender(), mock.patch.dict(os.environ, {"FAKE_BLENDER_FAIL": "1"}):
            r = keep(api.render_preview(job_id=self.plan["job_id"], stills=[0.5]))
        self.assertFalse(r["ok"])
        self.assertEqual(r["code"], "E_RENDER_FAILED")
        self.assertEqual(r["status"], "failed")
        assert_gpu_released(self)

    def test_cancel_a_running_render(self):
        with Fakes(), FakeBlender(), mock.patch.dict(os.environ, {"FAKE_BLENDER_SLEEP": "60"}):
            r = api.render_preview(job_id=self.plan["job_id"], stills=[0.5], wait=False)
            self.assertTrue(r["ok"], r)
            self.assertIn(r["status"], ("queued", "running"))
            for _ in range(150):
                job = jobs.load(r["job_id"])
                if any(c.get("running") for c in job.get("children") or []):
                    break
                time.sleep(0.1)
            self.assertTrue(gpu.lock_path().exists())
            c = api.cancel_job(r["job_id"])
        self.assertEqual(c["status"], "cancelled")
        done = jobs.wait(r["job_id"], timeout=20)
        self.assertEqual(done["status"], "cancelled")
        for _ in range(50):
            if (gpu.read_holder() or {}).get("released"):
                break
            time.sleep(0.1)
        assert_gpu_released(self)
        self.assertIn("I_JOB_CANCELLED", codes(done))

    def test_inspect_render(self):
        with Fakes(), FakeBlender():
            r = api.render_preview(job_id=self.plan["job_id"], stills=[0.4, 1.2, 2.0])
        a = api.inspect_render(r["job_id"], columns=2)
        self.assertTrue(a["ok"], a)
        self.assertEqual(a["contact_sheet"], f"{r['output_dir']}/inspect/contact_sheet.png")
        b = api.inspect_render(render_dir=r["output_dir"])
        self.assertEqual(b["contact_sheet"], f"{r['output_dir']}/inspect/contact_sheet-1.png")   # never overwrites
        self.assertEqual(b["total"], 3)
        self.assertTrue(all(f["speakers"] is not None for f in b["frames"]))
        f = api.inspect_render(r["job_id"], mode="frame", at=1.25)
        self.assertEqual(f["frame"]["frame"], round(1.2 * 24))
        from PIL import Image
        with Image.open(ROOT / a["contact_sheet"]) as im:
            self.assertGreater(im.size[0], 100)
        self.assertEqual(api.inspect_render(r["job_id"], mode="vlm")["code"], "E_NOT_IMPLEMENTED")
        self.assertEqual(api.inspect_render()["code"], "E_BAD_ARGUMENT")
        self.assertEqual(api.inspect_render(self.plan["job_id"])["code"], "E_BAD_ARGUMENT")

    def test_render_final_refuses_unapproved_avatars(self):
        sc = pilot_slice(renderable=True)
        sc["id"] = "final-refused-unit"
        sc["cast"][0]["avatar"] = CANDIDATE_VRM            # see CANDIDATE_VRM (full-suite repair)
        with Fakes(), FakeBlender():
            r = api.render_final(sc)
        self.assertEqual(r["code"], "E_RENDER_FINAL_BLOCKED", r)
        self.assertIn("E_AVATAR_CANDIDATE_FINAL", codes(r))
        self.assertEqual(api.list_jobs(kind="render_final", scene_id="final-refused-unit")["jobs"], [])

    def test_render_final_in_chunks(self):
        import starforge.validate as v
        with Fakes(), FakeBlender(), mock.patch.object(v, "validate_scene", lambda doc, **kw: []):
            r = keep(api.render_final(job_id=self.plan["job_id"], frames=[0, 4], chunk_frames=2))
        self.assertTrue(r["ok"], r.get("message"))
        self.assertEqual([c["frames"] for c in r["chunks"]], [[0, 1], [2, 3], [4, 4]])
        self.assertEqual(r["rendered_frames"], 5)
        self.assertIn("not published", r["publication"])
        self.assertTrue(r["output_dir"].startswith(f"{STATE_REL}/renders/render-unit/"))
        self.assertTrue((ROOT / r["contact_sheet"]).is_file())
        plan = api.job_status(r["plan_job"])
        self.assertEqual(plan["profile"], "final")
        doc = json.loads((ROOT / plan["render_doc"]).read_text(encoding="utf-8"))
        self.assertEqual((doc["width"], doc["height"]), (1920, 1080))
        approval = [p for p in (ROOT / r["output_dir"]).rglob("approval*.json")]
        self.assertEqual(approval, [])

    def test_render_final_background_composite_matches_between_chunks(self):
        """Speed-up item 6: chunk graphics composited on one ordered background worker (while the next chunk
        renders) give the same chunks, graphics summaries and issues as compositing between chunks."""
        import threading
        import starforge.validate as v
        from starforge.broadcast import composite as C
        calls: list = []
        real = C.composite_dir

        def spy(out_dir, doc, **kw):
            calls.append((Path(out_dir).name, threading.current_thread().name))
            return real(out_dir, doc, **kw)
        runs = {}
        for bg in (False, True):
            calls.clear()
            with Fakes(), FakeBlender(), mock.patch.object(v, "validate_scene", lambda doc, **kw: []),                     mock.patch.object(C, "composite_dir", spy):
                r = keep(api.render_final(job_id=self.plan["job_id"], frames=[0, 4], chunk_frames=2,
                                          background_composite=bg))
                if bg:
                    bad = api.render_final(job_id=self.plan["job_id"], background_composite="yes")
                    self.assertEqual(bad["code"], "E_BAD_ARGUMENT")
            self.assertTrue(r["ok"], r.get("message"))
            runs[bg] = (r, list(calls))
        (seq, seq_calls), (bgr, bg_calls) = runs[False], runs[True]
        self.assertEqual([c[0] for c in bg_calls], ["chunk-000-00000-00001", "chunk-001-00002-00003",
                                                    "chunk-002-00004-00004"])
        self.assertEqual([c[0] for c in seq_calls], [c[0] for c in bg_calls])
        self.assertTrue(all(c[1] == "starforge-composite" for c in bg_calls))
        self.assertFalse(any(c[1] == "starforge-composite" for c in seq_calls))
        self.assertEqual([c["frames"] for c in bgr["chunks"]], [[0, 1], [2, 3], [4, 4]])
        self.assertEqual([c.get("graphics") for c in bgr["chunks"]], [c.get("graphics") for c in seq["chunks"]])
        self.assertTrue(all(c.get("graphics") is not None for c in bgr["chunks"]))
        self.assertEqual(bgr["rendered_frames"], 5)
        self.assertEqual(sorted(i["code"] for i in bgr["issues"]), sorted(i["code"] for i in seq["issues"]))
        self.assertTrue((ROOT / bgr["contact_sheet"]).is_file())

    def test_render_final_background_composite_failure_fails_loudly(self):
        """A background composite that raises must not leave an ok chunk without graphics: the chunk and every
        later chunk are marked not ok, the job fails with E_GRAPHICS_COMPOSITE and stops rendering."""
        import starforge.validate as v
        from starforge.broadcast import composite as C
        real = C.composite_dir

        def boom(out_dir, doc, **kw):
            if Path(out_dir).name.startswith("chunk-001"):
                raise OSError("disk full (test)")
            return real(out_dir, doc, **kw)
        with Fakes(), FakeBlender(), mock.patch.object(v, "validate_scene", lambda doc, **kw: []), \
                mock.patch.object(C, "composite_dir", boom):
            r = keep(api.render_final(job_id=self.plan["job_id"], frames=[0, 4], chunk_frames=2,
                                      background_composite=True))
        self.assertFalse(r["ok"])
        self.assertEqual(r["code"], "E_GRAPHICS_COMPOSITE")
        ch = r["chunks"]
        self.assertTrue(ch[0]["ok"])
        self.assertIsNotNone(ch[0].get("graphics"))
        self.assertGreaterEqual(len(ch), 2)
        self.assertTrue(all(c["ok"] is False and c.get("graphics_error") for c in ch[1:]))
        self.assertIn("disk full", ch[1]["graphics_error"])
        self.assertEqual([i["code"] for i in r["issues"]].count("E_GRAPHICS_COMPOSITE"), 1)
        self.assertNotIn("W_GRAPHICS_COMPOSITE", [i["code"] for i in r["issues"]])


# ---------------------------------------------------------------------------------- front doors
class FrontDoorTests(unittest.TestCase):
    def test_mcp_lists_job_tools(self):
        from starforge import mcp_server
        names = {t["name"] for t in mcp_server.tool_list()}
        self.assertTrue(set(api.JOB_TOOLS) <= names)
        self.assertNotIn("register_asset", names)
        for n in api.JOB_TOOLS:
            self.assertGreater(len(api.TOOLS[n]["description"]), 80)
            self.assertNotIn(n, api.PLANNED)
        s = mcp_server.Server()
        resp = s.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                         "params": {"name": "list_jobs", "arguments": {"limit": 3}}})
        self.assertFalse(resp["result"]["isError"])
        self.assertIn("jobs", resp["result"]["structuredContent"])

    def test_cli_plan_status_and_list(self):
        sc = pilot_slice(renderable=True)
        sc["id"] = "cli-unit"
        path = write_scene(sc, "cli")
        env = {**os.environ, "STARFORGE_STUDIO_VOCAB": str(PROD_VOCAB)}

        def cli(*args):
            return subprocess.run([sys.executable, "-m", "starforge", *args], cwd=ROOT, capture_output=True,
                                  text=True, encoding="utf-8", env=env, timeout=300)
        p = cli("plan_shots", path, "--stages", "shots", "--json")
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])
        r = json.loads(p.stdout)
        self.assertTrue(r["render_ready"])
        s = cli("job_status", r["job_id"], "--json")
        self.assertEqual(s.returncode, 0)
        self.assertEqual(json.loads(s.stdout)["job"]["status"], "done")
        lj = json.loads(cli("list_jobs", "--scene", "cli-unit", "--json").stdout)
        self.assertEqual(lj["jobs"][0]["id"], r["job_id"])
        bad = cli("render_preview", "--job", r["job_id"], "--frames", "9-x", "--json")
        self.assertEqual(bad.returncode, 2)
        self.assertEqual(cli("cancel_job", r["job_id"], "--json").returncode, 0)
        none = json.loads(cli("plan_shots", path, "--stages", "none", "--json").stdout)
        self.assertEqual([s["name"] for s in none["stages"]],
                         ["validate", "tts", "timing", "shots", "lighting", "compile"])

    def test_agent_loop_without_code_edits(self):
        """import -> validate -> plan -> (apply preflight fixes) -> preview -> inspect / run_qa -> patch one
        line -> re-plan (only that line re-runs) -> render_final gate -> assemble (validate)."""
        tl = contract.pilot_slice_timeline()
        src = state() / "scenes" / "loop_timeline.json"
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_text(json.dumps(tl), encoding="utf-8")
        out = (state() / "scenes" / "loop_scene.json").relative_to(ROOT).as_posix()
        with Fakes(), FakeBlender():
            imp = api.import_scene(src.relative_to(ROOT).as_posix(), out=out, show="demo_show",
                                   scene_id="agent-loop", agent_id="test-agent")
            self.assertTrue(imp["ok"], imp)
            self.assertTrue(api.validate_scene(path=out)["ok"])
            p1 = keep(api.plan_shots(path=out, stages=["visemes"]))
            self.assertFalse(p1["render_ready"])                      # pilot gestures the renderer refuses
            self.assertTrue(p1["blocked"])
            pt = api.patch_scene(out, p1["fix_patch"], if_rev=0, agent_id="test-agent")
            self.assertTrue(pt["ok"], pt)
            p2 = keep(api.plan_shots(path=out, stages=["visemes"]))
            self.assertTrue(p2["ok"], p2.get("message"))
            self.assertEqual((stage(p2, "tts")["cache"], stage(p2, "visemes")["cache"]), ("hit", "hit"))
            pv = keep(api.render_preview(job_id=p2["job_id"], stills=[16.5, 22.0]))
            self.assertTrue(pv["ok"], pv.get("message"))
            ins = api.inspect_render(pv["job_id"])
            self.assertTrue(ins["ok"])
            qa = api.run_qa(path=p2["resolved_scene"], gates=["timing"])
            self.assertIn("gates", qa)
            got = api.get_scene(out)
            line = got["scene"]["lines"][0]
            pt2 = api.patch_scene(out, [{"op": "replace", "path": "/lines/0/text",
                                         "value": line["text"] + " Again."}], if_rev=got["rev"],
                                  agent_id="test-agent")
            self.assertTrue(pt2["ok"], pt2)
            p3 = keep(api.plan_shots(path=out, stages=["visemes"]))
            self.assertTrue(p3["ok"], p3.get("message"))
            self.assertEqual(stage(p3, "tts")["missed"], [line["id"]])
            self.assertEqual(stage(p3, "visemes")["missed"], [line["id"]])
            cand = json.loads(json.dumps(api.get_scene(out)["scene"]))
            cand["cast"][0]["avatar"] = CANDIDATE_VRM      # see CANDIDATE_VRM (full-suite repair)
            fin = api.render_final(cand)
            self.assertEqual(fin.get("code"), "E_RENDER_FINAL_BLOCKED", fin)   # the candidate is not human-approved
            self.assertIn("E_AVATAR_CANDIDATE_FINAL", codes(fin))
            rundown = {"schema_version": 1, "width": 640, "height": 360, "fps": 24,
                       "items": [{"id": f"s{i}", "type": "still", "path": p, "duration": 1.0}
                                 for i, p in enumerate(pv["pngs"])]}
            asm = api.assemble_episode(rundown, validate_only=True)
            self.assertTrue(asm["ok"], asm)
        self.assertEqual(json.loads((ROOT / out).read_text(encoding="utf-8"))["rev"], 2)


if __name__ == "__main__":
    unittest.main()
