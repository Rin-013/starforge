"""Regression tests from the engine review: GPU lock, job runner, MCP server, render gates and cache."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

from starforge.project import ROOT

from starforge import api, cache, jobs, mcp_server, render
from starforge.jobs import gpu
from starforge.jobs.procs import kill_tree, pid_alive, process_start_time

from plan_doubles import (FakeBlender, Fakes, SLEEP, STATE_REL, TIMELINE, dead_pid, pilot_slice, setUpModule,
                          sleeper, stage, tearDownModule, three_line_scene, wait_for, write_record, write_scene)


# ======================================================================================== GPU lock
class GpuLockReviewTests(unittest.TestCase):
    def tearDown(self):
        try:
            gpu.lock_path().unlink()
        except OSError:
            pass

    def test_release_with_a_concurrent_reader_frees_the_gpu(self):
        """review 1: a reader holding gpu.lock open (no FILE_SHARE_DELETE) must not keep the GPU locked."""
        lk = gpu.GpuLock(job_id="reader-1", timeout=1, wait_external=False).acquire()
        f = open(gpu.lock_path(), "rb")
        try:
            lk.release()
        finally:
            f.close()
        self.assertFalse(gpu.status()["locked"])
        t0 = time.monotonic()
        with gpu.GpuLock(job_id="reader-2", timeout=2, poll=0.1, wait_external=False) as b:
            self.assertTrue(b.held)
            self.assertEqual(gpu.read_holder()["job_id"], "reader-2")
        self.assertLess(time.monotonic() - t0, 2)

    def test_set_child_never_raises_and_a_failing_record_never_orphans_a_child(self):
        """review 2: set_child is best effort; a failure around Popen kills the child instead of leaking it."""
        with gpu.GpuLock(job_id="child-1", timeout=1, wait_external=False) as lk:
            f = open(gpu.lock_path(), "rb")
            try:
                lk.set_child(4242, 1)          # os.replace fails while the reader has the file open
            finally:
                f.close()

        class BadGpu:
            def set_child(self, pid, start=None):
                raise PermissionError("simulated sharing violation")
        rec = jobs.run(jobs.create("render_preview"), lambda ctx: ctx.run(SLEEP, log="victim", gpu=BadGpu())
                       and {"ok": True})
        self.assertEqual(rec["status"], "failed")
        child = rec["children"][0]
        self.assertFalse(child["running"])
        self.assertFalse(wait_for(lambda: not pid_alive(child["pid"]), 10) is None)

    def test_two_recoverers_of_a_stale_lock_never_both_hold_it(self):
        """review 3: exclusivity is an OS file lock, so the stale-recovery race cannot grant it twice."""
        write_record({"pid": dead_pid(), "job_id": "crashed", "token": "old"})
        holding, peak, got = [0], [0], []
        guard = threading.Lock()
        barrier = threading.Barrier(3)

        def taker(name):
            barrier.wait()
            with gpu.GpuLock(job_id=name, timeout=10, poll=0.02, wait_external=False) as lk:
                with guard:
                    holding[0] += 1
                    peak[0] = max(peak[0], holding[0])
                got.append((name, [r.get("job_id") for r in lk.recovered]))
                time.sleep(0.3)
                with guard:
                    holding[0] -= 1
        ts = [threading.Thread(target=taker, args=(n,)) for n in ("A", "B", "C")]
        for t in ts:
            t.start()
        for t in ts:
            t.join(30)
        self.assertEqual(peak[0], 1)
        self.assertEqual(sorted(n for n, _ in got), ["A", "B", "C"])
        self.assertEqual(sum(1 for _, rec in got if "crashed" in rec), 1)   # recovered exactly once

    def test_lock_is_freed_when_the_holding_process_dies(self):
        code = ("import sys, time; sys.path.insert(0, sys.argv[1]); from starforge.jobs.gpu import GpuLock; "
                "GpuLock(job_id='dies', timeout=5, wait_external=False).acquire(); print('held', flush=True); "
                "time.sleep(60)")
        p = subprocess.Popen([sys.executable, "-c", code, str(ROOT)], stdout=subprocess.PIPE,
                             env={**os.environ, "STARFORGE_STATE_DIR": STATE_REL})
        try:
            self.assertEqual(p.stdout.readline().strip(), b"held")
            self.assertTrue(gpu.status()["locked"])
            with self.assertRaises(gpu.GpuBusy):
                gpu.GpuLock(job_id="too-early", timeout=0.3, poll=0.1, wait_external=False).acquire()
        finally:
            p.kill()          # TerminateProcess: no cleanup code runs in the holder
            p.wait()
            p.stdout.close()
        with gpu.GpuLock(job_id="after-death", timeout=3, poll=0.1, wait_external=False) as lk:
            self.assertEqual([r["job_id"] for r in lk.recovered], ["dies"])

    def test_an_orphaned_gpu_child_keeps_the_gpu_busy(self):
        """review 6: the runner died but its Blender/TTS child still runs: the GPU is not free."""
        s = sleeper()
        try:
            write_record({"pid": dead_pid(), "job_id": "orphan-job", "token": "t", "mutex": True,
                          "child_pid": s.pid, "child_start": process_start_time(s.pid)})
            st = gpu.status()
            self.assertTrue(st["locked"])
            self.assertEqual(st["orphan_child"]["pid"], s.pid)
            with self.assertRaises(gpu.GpuBusy) as cm:
                gpu.GpuLock(job_id="next", timeout=0.5, poll=0.1, wait_external=False).acquire()
            self.assertIn("cancel_job('orphan-job')", str(cm.exception))
        finally:
            s.kill()
            s.wait()
        with gpu.GpuLock(job_id="next", timeout=2, poll=0.1, wait_external=False) as lk:
            self.assertEqual(lk.recovered[0]["job_id"], "orphan-job")

    def test_a_cancelled_job_stops_waiting_for_the_gpu(self):
        """review 9: the lock waits poll the job's cancel request."""
        with gpu.GpuLock(job_id="holder", timeout=1, wait_external=False):
            job = jobs.create("render_preview", scene_id="cancel-wait-unit")

            def body(ctx):
                with gpu.GpuLock(job_id=ctx.id, timeout=60, poll=0.05, wait_external=False, cancel=ctx.check_cancel):
                    return {"ok": True}
            jobs.run(job, body, background=True)
            self.assertTrue(wait_for(lambda: (jobs.load(job["id"]) or {}).get("status") == "running"))
            t0 = time.monotonic()
            (jobs.job_dir(job["id"]) / "cancel.request").write_text("now", encoding="utf-8")
            done = wait_for(lambda: (jobs.load(job["id"]) or {}).get("status") in jobs.TERMINAL and jobs.load(job["id"]))
            self.assertEqual(done["status"], "cancelled")
            self.assertLess(time.monotonic() - t0, 5)


# ===================================================================================== job runner
class JobSafetyTests(unittest.TestCase):
    def _abandoned_job(self, child_pid: int, start) -> str:
        job = jobs.create("render_final", scene_id="abandoned-safety")
        jobs.update(job["id"], status="running", runner_pid=dead_pid(), runner_start=1,
                    children=[{"pid": child_pid, "start": start, "running": True, "log": "blender-x",
                               "image": "python.exe"}])
        return job["id"]

    def test_status_reads_never_kill_and_cancel_kills_only_the_same_process(self):
        """review 4: job_status / list_jobs report an orphan; only cancel_job terminates it, identity-checked."""
        s = sleeper()
        try:
            jid = self._abandoned_job(s.pid, process_start_time(s.pid))
            r = api.job_status(jid)
            self.assertEqual(r["job"]["status"], "failed")
            ab = next(i for i in r["issues"] if i["code"] == "E_JOB_ABANDONED")
            self.assertIn(str(s.pid), ab["message"])
            self.assertEqual(ab["got"][0]["pid"], s.pid)
            api.list_jobs(scene_id="abandoned-safety")
            time.sleep(0.3)
            self.assertTrue(pid_alive(s.pid))                 # nothing was killed by reading
            c = api.cancel_job(jid)
            self.assertTrue(c["ok"], c)
            self.assertEqual(c["orphans_killed"], [s.pid])
            self.assertTrue(wait_for(lambda: not pid_alive(s.pid), 10))
        finally:
            s.kill()
            s.wait()

    def test_a_reused_pid_is_never_killed(self):
        s = sleeper()
        try:
            wrong = (process_start_time(s.pid) or 0) + 12345     # the recorded process was a different one
            jid = self._abandoned_job(s.pid, wrong)
            self.assertFalse(kill_tree(s.pid, wrong))
            api.job_status(jid)
            c = api.cancel_job(jid)
            self.assertTrue(c["ok"])
            self.assertFalse(c["cancelled"])
            time.sleep(0.3)
            self.assertTrue(pid_alive(s.pid))
        finally:
            s.kill()
            s.wait()

    @unittest.skipUnless(sys.platform == "win32", "Job Objects are Windows-only")
    def test_children_die_with_their_runner(self):
        """review 6: a runner killed outright takes its GPU child with it (kill-on-close Job Object)."""
        code = ("import sys, time; sys.path.insert(0, sys.argv[1]); from starforge import jobs\n"
                "job = jobs.create('render_preview', scene_id='runner-dies')\n"
                "def body(ctx):\n    return ctx.run([sys.executable, '-c', 'import time; time.sleep(60)'], log='k') and {}\n"
                "jobs.run(job, body, background=True)\n"
                "for _ in range(200):\n"
                "    kids = (jobs.load(job['id']) or {}).get('children') or []\n"
                "    if kids:\n        print(kids[0]['pid'], kids[0].get('contained'), flush=True); break\n"
                "    time.sleep(0.05)\n"
                "time.sleep(60)\n")
        p = subprocess.Popen([sys.executable, "-c", code, str(ROOT)], stdout=subprocess.PIPE,
                             env={**os.environ, "STARFORGE_STATE_DIR": STATE_REL})
        try:
            pid_s, contained = p.stdout.readline().split()
            child = int(pid_s)
            self.assertEqual(contained, b"True")
            self.assertTrue(pid_alive(child))
            p.kill()
            p.wait()
            self.assertTrue(wait_for(lambda: not pid_alive(child), 10), "child outlived its runner")
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            p.stdout.close()

    def test_shutdown_cancels_this_process_jobs(self):
        job = jobs.create("render_preview", scene_id="shutdown-unit")
        jobs.run(job, lambda ctx: ctx.run(SLEEP, log="sleeper") and {"ok": True}, background=True)
        kid = wait_for(lambda: next((c for c in (jobs.load(job["id"]) or {}).get("children") or []
                                     if c.get("running")), None))
        self.assertIsNotNone(kid)
        self.assertIn(job["id"], jobs.active())
        self.assertEqual(jobs.shutdown(timeout=15), [job["id"]])
        self.assertEqual(jobs.load(job["id"])["status"], "cancelled")
        self.assertTrue(wait_for(lambda: not pid_alive(kid["pid"]), 10))


# ======================================================================================= MCP server
class _Out(io.RawIOBase):
    """Collects the server's JSON-RPC lines and lets a test wait for a response id."""

    def __init__(self):
        self.buf = b""
        self.msgs: dict = {}
        self.cv = threading.Condition()

    def writable(self):
        return True

    def write(self, b):
        with self.cv:
            self.buf += bytes(b)
            while b"\n" in self.buf:
                line, self.buf = self.buf.split(b"\n", 1)
                if line.strip():
                    m = json.loads(line)
                    self.msgs[m.get("id")] = m
            self.cv.notify_all()
        return len(b)

    def wait(self, id_, timeout=30.0):
        with self.cv:
            self.cv.wait_for(lambda: id_ in self.msgs, timeout)
            return self.msgs.get(id_)


class McpConcurrencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        doc = three_line_scene("mcp-concurrency")
        doc.pop("show", None)
        with Fakes():
            cls.plan = api.plan_shots(path=write_scene(doc, "mcp-concurrency"))
        assert cls.plan["ok"], cls.plan

    def _server(self):
        r, w = os.pipe()
        rin, win = os.fdopen(r, "rb"), os.fdopen(w, "wb")
        out = _Out()
        t = threading.Thread(target=mcp_server.serve, args=(rin, out), daemon=True)
        t.start()
        self.addCleanup(rin.close)

        def send(msg):
            win.write(json.dumps(msg).encode("utf-8") + b"\n")
            win.flush()
        return send, win, out, t

    def _running_render(self):
        def find():
            for j in jobs.list_jobs(kind="render_preview", status_="running", limit=50):
                rec = jobs.load(j["id"])
                if rec.get("parent") == self.plan["job_id"] and any(c.get("running") for c in rec.get("children") or []):
                    return rec
            return None
        return wait_for(find, 30)

    def test_cancel_job_answers_while_a_wait_true_render_runs(self):
        """review 9: long calls run on worker threads, so cancel_job is served meanwhile."""
        with Fakes(), FakeBlender(), mock.patch.dict(os.environ, {"FAKE_BLENDER_SLEEP": "60"}):
            send, win, out, t = self._server()
            try:
                send({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
                    "name": "render_preview", "arguments": {"job_id": self.plan["job_id"], "stills": [0.5]}}})
                rec = self._running_render()
                self.assertIsNotNone(rec, "render did not start")
                send({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
                    "name": "job_status", "arguments": {"job_id": rec["id"]}}})
                st = out.wait(2, 20)
                self.assertEqual(st["result"]["structuredContent"]["status"], "running")
                self.assertIsNone(out.msgs.get(1))                       # the render call is still waiting
                send({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                    "name": "cancel_job", "arguments": {"job_id": rec["id"]}}})
                c = out.wait(3, 30)
                self.assertTrue(c["result"]["structuredContent"]["cancelled"], c)
                r1 = out.wait(1, 30)
                self.assertEqual(r1["result"]["structuredContent"]["status"], "cancelled")
            finally:
                win.close()
                t.join(40)
            self.assertFalse(t.is_alive())
            kid = rec["children"][0]["pid"]
            self.assertTrue(wait_for(lambda: not pid_alive(kid), 10))
            self.assertFalse(gpu.status()["locked"])

    def test_client_disconnect_cancels_running_jobs(self):
        """review 6: stdin EOF -> drain briefly -> cancel this process's jobs -> no orphaned GPU process."""
        with Fakes(), FakeBlender(), mock.patch.dict(os.environ, {"FAKE_BLENDER_SLEEP": "60"}), \
                mock.patch.object(mcp_server, "DRAIN_S", 0.5):
            send, win, out, t = self._server()
            send({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
                "name": "render_preview", "arguments": {"job_id": self.plan["job_id"], "stills": [0.5]}}})
            rec = self._running_render()
            self.assertIsNotNone(rec)
            win.close()
            t.join(60)
            self.assertFalse(t.is_alive())
        self.assertEqual(jobs.load(rec["id"])["status"], "cancelled")
        self.assertTrue(wait_for(lambda: not pid_alive(rec["children"][0]["pid"]), 10))
        self.assertFalse(gpu.status()["locked"])

    def test_threaded_calls_do_not_deadlock_on_a_real_stdin_pipe(self):
        """A worker-thread tool that starts subprocesses while the main thread has a read pending on stdin
        (Windows: subprocesses duplicate the std input handle) must still answer. Stdin stays open."""
        p = subprocess.Popen([sys.executable, "-m", "starforge", "mcp"], cwd=ROOT, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             env={**os.environ, "STARFORGE_STATE_DIR": STATE_REL})
        got: list = []
        try:
            src = TIMELINE.relative_to(ROOT).as_posix()
            for i, msg in enumerate([
                    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18",
                                                                                   "capabilities": {}}},
                    {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
                        "name": "import_scene", "arguments": {"src": src, "detail": "summary"}}},
                    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                        "name": "lipsync", "arguments": {"wav": "output/demo-001/audio/t1.wav",
                                                         "text": "Tonight's topic."}}}]):
                p.stdin.write(json.dumps(msg).encode("utf-8") + b"\n")
                p.stdin.flush()
            reader = threading.Thread(target=lambda: [got.append(json.loads(p.stdout.readline())) for _ in range(3)],
                                      daemon=True)
            reader.start()
            reader.join(90)
            self.assertEqual(sorted(m.get("id") for m in got), [1, 2, 3], "the server stopped answering")
            imp = next(m for m in got if m["id"] == 2)["result"]["structuredContent"]
            self.assertTrue(imp["ok"], imp)
        finally:
            p.stdin.close()
            try:
                p.wait(30)
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()
                p.stdout.close()
        self.assertEqual(p.returncode, 0)

    def test_a_blocked_plan_is_not_an_mcp_error(self):
        """F5: a finished plan whose findings block a strict render returns isError=false + blocked."""
        raw = pilot_slice(renderable=False, sid="mcp-blocked")
        with Fakes():
            resp = mcp_server.Server().handle({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {
                "name": "plan_shots", "arguments": {"scene": raw, "stages": []}}})
        res = resp["result"]
        self.assertFalse(res["isError"])
        body = res["structuredContent"]
        self.assertEqual((body["ok"], body["blocked"], body["status"]), (False, True, "done"))
        self.assertTrue(body["job_id"] and body["fix_patch"] and body["render_ready_nonstrict"])


# ========================================================================================= api gates
class RenderGateTests(unittest.TestCase):
    def test_render_preview_is_preview_only(self):
        """review 5: render_preview cannot be used to bypass render_final's approval gate."""
        r = api.render_preview(pilot_slice(), profile="final", frames=[0, 10])
        self.assertEqual((r["code"], r["issues"][0]["path"]), ("E_BAD_ARGUMENT", "/profile"))
        self.assertEqual(r["issues"][0]["fix"][0]["value"], "preview")
        self.assertEqual(api.TOOLS["render_preview"]["input_schema"]["properties"]["profile"]["enum"], ["preview"])
        self.assertEqual(api.call_tool("render_preview", {"scene": pilot_slice(), "profile": "final",
                                                          "stills": [1]})["code"], "E_BAD_ARGUMENT")

    def test_a_plan_of_an_older_revision_is_not_rendered(self):
        """review 17: render_preview / render_final with job_id refuse a plan whose scene file changed."""
        doc = three_line_scene("stale-render")
        doc.pop("show", None)
        path = write_scene(doc, "stale-render")
        with Fakes(), FakeBlender():
            p = api.plan_shots(path=path)
            self.assertTrue(p["ok"], p.get("message"))
            got = api.get_scene(path)
            pt = api.patch_scene(path, [{"op": "replace", "path": "/lines/0/text", "value": "Changed words."}],
                                 if_rev=got["rev"])
            self.assertTrue(pt["ok"], pt)
            r = api.render_preview(job_id=p["job_id"], stills=[0.5])
            self.assertEqual(r["code"], "E_PLAN_STALE")
            self.assertEqual((r["plan_rev"], r["current_rev"]), (0, 1))
            self.assertEqual(r["issues"][0]["fix"][1], {"op": "add", "path": "/path", "value": path})
            self.assertEqual(api.render_final(job_id=p["job_id"])["code"], "E_PLAN_STALE")
            fresh = api.plan_shots(path=path)
            ok = api.render_preview(job_id=fresh["job_id"], stills=[0.5])
            self.assertTrue(ok["ok"], ok.get("message"))


# ============================================================================================ cache
class CacheReviewTests(unittest.TestCase):
    def test_forced_put_replaces_a_differing_entry_and_keeps_an_identical_one(self):
        key = cache.make_key("unit", {"forced": time.time()})
        a = cache.put("unit", key, {"v": 1}, files={"x.bin": b"one"})
        same = cache.put("unit", key, {"v": 1}, files={"x.bin": b"one"}, replace=True)
        self.assertIsNone(same.superseded)
        b = cache.put("unit", key, {"v": 2}, files={"x.bin": b"two"}, replace=True)
        self.assertEqual((b.outputs, b.file("x.bin").read_bytes()), ({"v": 2}, b"two"))
        self.assertTrue(b.superseded and (ROOT / b.superseded / "x.bin").read_bytes() == b"one")   # moved, kept
        self.assertEqual(cache.lookup("unit", key).outputs, {"v": 2})
        self.assertEqual(cache.put("unit", key, {"v": 3}).outputs, {"v": 2})                      # unforced: kept
        self.assertEqual(a.dir, b.dir)

    def test_a_damaged_entry_is_moved_aside_and_rewritten(self):
        """review 16: a missing artifact no longer poisons its key (was E_INTERNAL forever)."""
        key = cache.make_key("unit", {"damaged": time.time()})
        e = cache.put("unit", key, {"v": 1}, files={"x.bin": b"data"})
        e.file("x.bin").unlink()
        self.assertEqual(cache.check_entry("unit", key), "artifact file(s) missing: ['x.bin']")
        again = cache.put("unit", key, {"v": 1}, files={"x.bin": b"data"})
        self.assertIn("artifact file(s) missing", again.repaired)
        self.assertEqual(again.file("x.bin").read_bytes(), b"data")
        doc = three_line_scene("cache-damage", " (damage)")
        with Fakes():
            r1 = api.plan_shots(doc)
            self.assertTrue(r1["ok"], r1.get("message"))
            rd = json.loads((ROOT / r1["render_doc"]).read_text(encoding="utf-8"))
            vis = ROOT / rd["lines"][0]["visemes"]
            vis.unlink()
            r2 = api.plan_shots(doc)
        self.assertTrue(r2["ok"], r2.get("message"))
        self.assertEqual(stage(r2, "visemes")["missed"], ["L1"])
        self.assertTrue(any(d.name.startswith(".broken-") for d in vis.parent.parent.iterdir()))


if __name__ == "__main__":
    unittest.main()
