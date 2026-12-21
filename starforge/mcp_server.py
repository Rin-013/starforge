"""Dependency-free MCP server for Starforge over stdio (``python -m starforge mcp``).

Transport: JSON-RPC 2.0 messages, one per line, UTF-8, on stdin/stdout (MCP stdio transport).
Everything else - logs, warnings, stray prints from libraries - goes to stderr, so stdout carries
protocol messages only.

Implemented: ``initialize`` (protocol ``2025-06-18``; also answers 2025-03-26 and 2024-11-05
clients in their own version), ``notifications/initialized``, ``notifications/cancelled``, ``ping``,
``tools/list`` and ``tools/call``. Tools are :data:`starforge.api.TOOLS`; a call returns the tool's
result dict as JSON text content (plus ``structuredContent``) with ``isError`` set when ``ok`` is
false, so the agent can read the Issues and self-correct. Planned tools (register_asset, synthesize_lines)
answer ``E_NOT_IMPLEMENTED``. Job tools (plan_shots, render_*) may run on a background thread (wait=false).

Concurrency: long tool calls (:data:`THREADED_TOOLS`) run on worker threads and answer when done
(responses carry the request id, so they may arrive out of order), which keeps ``job_status``,
``list_jobs`` and ``cancel_job`` responsive while a render runs with wait=true. A
``notifications/cancelled`` for such a request cancels the job(s) it started.

Shutdown: when stdin closes (the client went away), in-flight calls get :data:`DRAIN_S` seconds to
finish; then every job still running in this process is cancelled (subprocesses terminated, GPU lock
released) before the server exits, so no Blender or TTS process outlives its owner. Set env
``STARFORGE_MCP_KEEP_JOBS=1`` to let background (wait=false) jobs finish first instead.

The official ``mcp`` SDK is not installed in the studio interpreter, which is why
this speaks the protocol directly; it needs only the standard library plus starforge.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import Any, BinaryIO

PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_INFO = {"name": "starforge", "title": "Starforge animation engine", "version": "0.4.0"}
INSTRUCTIONS = (
    "Starforge is a data-driven animation engine: you describe a scene as JSON (starforge.scene/1) and the "
    "engine resolves timing, lip sync, performance, cameras, lighting and assembly. Scene workflow: describe "
    "-> scaffold_scene (or get_schema name=scene) -> get_scene (document + rev) -> edit with patch_scene "
    "(JSON Patch, if_rev=rev) -> validate_scene after every edit and apply the 'fix' patches it suggests. "
    "list_assets kind=scene lists scene files. Performance: plan_performance proposes beat gestures, nods, gaze "
    "and blinks (entries marked \"auto\": true; authored entries never change) and returns a JSON Patch to save "
    "with patch_scene. Body motion: make_motion writes a clip (key poses, or a recorded .bvh fitted to an avatar), "
    "check_motion measures it and draws the figure, and a tracks.motion cue plays it. Media: key_footage keys green-screen clips; lipsync makes visemes for one line WAV; assemble_episode "
    "assembles EXISTING clips and stills from a rundown (get_schema name=rundown). Self-check: run_qa runs "
    "data-level quality gates (lip-sync offset and coverage, loudness, clipping, dead air, pacing, gesture "
    "density and overlap, unresolved refs) and returns each gate's measurement, threshold and fix_hint. "
    "Scene -> media: "
    "plan_shots (cached stages: tts reusing existing line audio, timing, words, visemes, optional "
    "auto-performance, shots, lighting, compile + renderer preflight -> a render doc in a job folder; after a "
    "patch only the changed lines re-run) -> render_preview (stills or a few frames, Blender under the studio "
    "GPU lock) -> inspect_render (labelled contact sheet + per-frame camera/speaker/expression data) and "
    "run_qa -> patch_scene -> plan_shots again -> render_final (chunked; refuses avatars a human has not "
    "approved) -> assemble_episode. Long jobs: pass wait=false, then job_status / list_jobs / cancel_job "
    "(cancel_job also works while a wait=true call is still running; jobs run inside this server process and "
    "are cancelled if the client disconnects). Use "
    "only names that describe/list_assets return. Every error "
    "has a code, a JSON Pointer path and, when possible, did_you_mean and a JSON Patch fix. Paths are "
    "project-relative; tools write only under output/. Nothing is ever uploaded.")

THREADED_TOOLS = ("plan_shots", "render_preview", "render_final", "assemble_episode", "run_qa", "lipsync",
                  "plan_performance", "import_scene", "storyboard", "make_motion", "check_motion",
                  "key_footage")
DRAIN_S = 5.0

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603


def log(*parts: Any) -> None:
    print("[starforge-mcp]", *parts, file=sys.stderr, flush=True)


def tool_list() -> list[dict]:
    from starforge import api
    out = []
    for name, t in api.TOOLS.items():
        entry = {"name": name, "description": t["description"], "inputSchema": t["input_schema"]}
        if t.get("annotations"):
            entry["title"] = t["annotations"].get("title", name)
            entry["annotations"] = t["annotations"]
        out.append(entry)
    return out


def _error(id_: Any, code: int, message: str, data: Any = None) -> dict:
    err = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": id_, "error": err}


def _result(id_: Any, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": id_, "result": result}


class Server:
    def __init__(self):
        self.initialized = False
        self.client: dict = {}
        self.protocol = PROTOCOL_VERSION
        self.inflight: dict = {}          # request id -> worker thread ident (threaded tool calls)

    def is_long_call(self, msg: Any) -> bool:
        return (isinstance(msg, dict) and msg.get("method") == "tools/call" and "id" in msg
                and isinstance(msg.get("params"), dict) and msg["params"].get("name") in THREADED_TOOLS)

    def cancel_request(self, request_id: Any) -> list[str]:
        """notifications/cancelled: cancel the jobs the cancelled tools/call started (if still running)."""
        from starforge import jobs
        ident = self.inflight.get(request_id)
        if ident is None:
            return []
        out = []
        for jid in jobs.active_for_thread(ident):
            try:
                jobs.cancel(jid)
                out.append(jid)
            except (KeyError, OSError, ValueError):
                pass
        if out:
            log(f"request {request_id!r} cancelled by the client; cancelled jobs {out}")
        return out

    # -- dispatch ---------------------------------------------------------------------------------
    def handle(self, msg: Any) -> dict | None:
        """One decoded JSON-RPC message -> one response dict (None for notifications/responses)."""
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return _error(msg.get("id") if isinstance(msg, dict) else None, INVALID_REQUEST,
                          "expected a JSON-RPC 2.0 object (batches are not supported in 2025-06-18)")
        method = msg.get("method")
        id_ = msg.get("id")
        is_request = "id" in msg and method is not None
        if method is None:  # a response to something we never send
            return None
        if not isinstance(method, str):
            return _error(id_, INVALID_REQUEST, "method must be a string") if is_request else None
        params = msg.get("params") or {}
        if not isinstance(params, dict):
            return _error(id_, INVALID_PARAMS, "params must be an object") if is_request else None
        if not is_request:
            if method == "notifications/initialized":
                self.initialized = True
            elif method == "notifications/cancelled":
                self.cancel_request(params.get("requestId"))
            return None  # notifications: nothing to answer
        try:
            if method == "initialize":
                return _result(id_, self._initialize(params))
            if method == "ping":
                return _result(id_, {})
            if method == "tools/list":
                return _result(id_, {"tools": tool_list()})
            if method == "tools/call":
                return self._call(id_, params)
            return _error(id_, METHOD_NOT_FOUND, f"method {method!r} is not supported; this server offers "
                          "initialize, ping, tools/list and tools/call")
        except Exception as e:  # pragma: no cover - last-resort guard; the server must keep running
            log(f"internal error in {method}: {type(e).__name__}: {e}")
            return _error(id_, INTERNAL_ERROR, f"{type(e).__name__}: {e}")

    def _initialize(self, params: dict) -> dict:
        asked = params.get("protocolVersion")
        self.protocol = asked if asked in SUPPORTED_VERSIONS else PROTOCOL_VERSION
        self.client = params.get("clientInfo") or {}
        log(f"initialize from {self.client.get('name', '?')} {self.client.get('version', '')}, protocol "
            f"{self.protocol}")
        return {"protocolVersion": self.protocol, "capabilities": {"tools": {}}, "serverInfo": SERVER_INFO,
                "instructions": INSTRUCTIONS}

    def _call(self, id_: Any, params: dict) -> dict:
        from starforge import api
        name = params.get("name")
        if not isinstance(name, str):
            return _error(id_, INVALID_PARAMS, "tools/call needs params.name (string)")
        if name not in api.TOOLS and name not in api.PLANNED:
            from starforge.validate.issues import suggest
            dym = suggest(name, list(api.TOOLS), cutoff=0.5)
            return _error(id_, INVALID_PARAMS, f"unknown tool {name!r}" + (f"; did you mean {dym[0]!r}?" if dym else ""),
                          {"available": sorted(api.TOOLS), "did_you_mean": dym})
        t0 = time.perf_counter()
        result = api.call_tool(name, params.get("arguments") or {})
        log(f"tools/call {name} -> ok={result.get('ok')} {result.get('code', '')} in {time.perf_counter() - t0:.2f}s")
        text = json.dumps(result, ensure_ascii=False, default=str)
        # a finished plan blocked by findings (result.blocked) is a successful call that reports problems,
        # not a tool failure: the agent must read job_id, fix_patch and render_ready_nonstrict (E2E F5)
        out = {"content": [{"type": "text", "text": text}],
               "isError": not result.get("ok", False) and not result.get("blocked", False)}
        if self.protocol >= "2025-06-18":
            out["structuredContent"] = json.loads(text)
        return _result(id_, out)


def serve(stdin: BinaryIO, stdout: BinaryIO) -> int:
    """Read newline-delimited JSON-RPC from ``stdin`` until EOF; write responses to ``stdout``."""
    server = Server()
    send_lock = threading.Lock()
    workers: list[threading.Thread] = []

    def send(obj: dict) -> None:
        data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
        with send_lock:
            try:
                stdout.write(data)
                stdout.flush()
            except (OSError, ValueError):   # the client is gone; the work itself is cancelled at shutdown
                pass

    for raw in iter(stdin.readline, b""):
        line = raw.strip()
        if line.startswith(b"\xef\xbb\xbf"):
            line = line[3:]
        if not line:
            continue
        try:
            msg = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as e:
            send(_error(None, PARSE_ERROR, f"invalid JSON: {e}"))
            continue
        if server.is_long_call(msg):
            def work(m=msg) -> None:
                server.inflight[m["id"]] = threading.get_ident()
                try:
                    r = server.handle(m)
                finally:
                    server.inflight.pop(m["id"], None)
                if r is not None:
                    send(r)
            t = threading.Thread(target=work, name=f"starforge-mcp-call-{msg.get('id')}", daemon=True)
            workers.append(t)
            t.start()
            continue
        resp = server.handle(msg)
        if resp is not None:
            send(resp)
    log("stdin closed")
    shutdown(workers)
    return 0


def shutdown(workers: list | None = None, drain_s: float | None = None) -> list[str]:
    """Client gone: let in-flight calls finish for ``drain_s`` seconds, then cancel every job this process
    still runs (unless STARFORGE_MCP_KEEP_JOBS=1, which waits for background jobs) and exit cleanly."""
    from starforge import jobs
    workers = [t for t in workers or [] if t.is_alive()]
    drain = DRAIN_S if drain_s is None else drain_s
    t0 = time.monotonic()
    for t in workers:
        t.join(max(0.0, drain - (time.monotonic() - t0)))
    if os.environ.get("STARFORGE_MCP_KEEP_JOBS") == "1":
        while jobs.active():
            time.sleep(0.5)
    cancelled = jobs.shutdown(timeout=15.0) if jobs.active() else []
    if cancelled:
        log(f"client gone: cancelled running jobs {cancelled} (their subprocesses were terminated)")
    for t in workers:
        t.join(5.0)
    log("exiting")
    return cancelled


def main() -> int:
    import os
    sys.stdout.flush()
    try:  # keep a private handle on the real stdout, then point fd 1 at stderr so neither stray prints
        proto_fd = os.dup(1)  # nor child processes (ffmpeg, rhubarb) can corrupt the protocol stream
        os.dup2(2, 1)
        out = os.fdopen(proto_fd, "wb", buffering=0)
    except OSError:  # pragma: no cover - no real file descriptors (embedded hosts)
        out = sys.stdout.buffer
    sys.stdout = sys.stderr
    inp = sys.stdin.buffer
    try:  # the same for stdin: read the protocol from a private (non-inheritable) duplicate and point fd 0 at
        # NUL. On Windows a subprocess started without stdin= (tasklist, taskkill, ffmpeg...) duplicates the
        # process stdin handle, which blocks while the reader thread has a synchronous read pending on that
        # pipe - with tool calls on worker threads that would hang the server.
        proto_in = os.dup(0)
        nul = os.open(os.devnull, os.O_RDONLY)
        os.dup2(nul, 0)
        os.close(nul)
        inp = os.fdopen(proto_in, "rb")
        sys.stdin = open(os.devnull, "r", encoding="utf-8")
    except OSError:  # pragma: no cover
        pass
    log(f"starting (pid {os.getpid()}, python {sys.version.split()[0]}); protocol {PROTOCOL_VERSION}")
    import atexit

    from starforge import jobs
    atexit.register(lambda: jobs.active() and jobs.shutdown(timeout=10.0))
    try:
        return serve(inp, out)
    except KeyboardInterrupt:
        shutdown([], drain_s=0.0)
        return 0


if __name__ == "__main__":
    sys.exit(main())
