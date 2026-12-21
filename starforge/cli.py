"""``python -m starforge <command>``: the CLI front door to :mod:`starforge.api`.

    python -m starforge call TOOL [ARGS.json|JSON|-] --json        (every tool, by name, as over MCP)
    python -m starforge describe [--show ID] [--section NAME] [--full] --json
    python -m starforge list KIND [--show ID] [--query TEXT] --json
    python -m starforge schema NAME --json | python -m starforge schema --export [--out DIR]
    python -m starforge get SCENE.json --json
    python -m starforge validate SCENE.json [--level schema|refs|plan|preview|final] [--fix] [--write --agent-id ID] --json
    python -m starforge patch SCENE.json PATCH.json|- --if-rev N [--agent-id ID] [--force] [--dry-run] --json
    python -m starforge scaffold SHOW [--cast a,b] [--out PATH] [--id ID] [--title T] [--agent-id ID] --json
    python -m starforge import SRC.json [--out PATH] [--kind auto|v3_timeline|v3_script|replay_program] [--id ID]
                      [--show ID] [--agent-id ID] [--summary] --json
    python -m starforge trim SCENE.json --out PATH [--from ID] [--to ID] [--lines a,b] [--tail S] --json
    python -m starforge lipsync WAV [--text T | --text-file F] [--fps 24] [--line-id L1] [--refresh] --json
    python -m starforge plan_performance SCENE.json [--seed N] [--density X|low|normal|high] [--include a,b]
                      [--words F] [--visemes F] [--rules F|JSON] [--backend R] [--keep-auto] [--apply] [--summary]
                      [--write --agent-id ID] --json
    python -m starforge assemble RUNDOWN.json [OUT.mp4] [--validate-only] [--workers N] --json
    python -m starforge qa [SCENE.json] [--assembled F] [--mix F] [--gates a,b] [--visemes L1=F ...|F.json]
                      [--threshold GATE.KEY=N ...] --json        (exit 0 pass/warn, 2 a gate failed)
    python -m starforge plan_shots SCENE.json [--profile preview|final] [--stages words,visemes,performance|none]
                      [--force tts:L3,...] [--tts auto|reuse|synthesize] [--no-strict] [--seed N] [--full]
                      [--backend legacy|stage] --json
    python -m starforge render_preview (SCENE.json | --job PLAN_JOB) (--stills 1.5,4 | --frames A-B) [--no-strict]
                      [--gpu-wait S] [--backend legacy|stage] --json
    python -m starforge render_final (SCENE.json | --job PLAN_JOB) [--frames A-B] [--chunk N] [--no-strict]
                      [--backend legacy|stage] --json
    python -m starforge inspect_render (RENDER_JOB | --dir RENDER_DIR) [--mode contact_sheet|frame] [--at T]
                      [--max-frames N] --json
    python -m starforge job_status JOB --json | list_jobs [--kind K] [--status S] [--scene ID] [--limit N] --json
    python -m starforge cancel_job JOB --json
    python -m starforge doctor --json
    python -m starforge mcp            (MCP server over stdio; see docs/mcp.md)
    python -m starforge <planned tool> (register_asset, synthesize_lines -> exit 4)

The CLI always waits for jobs (a background job would die with the process); use the MCP server
(wait=false) to run jobs in the background.

With ``--json`` the tool result dict is printed as JSON; otherwise a short human summary.
Exit codes: 0 ok, 2 invalid input / validation errors, 3 runtime error or output exists,
4 not implemented, 5 revision conflict (patch --if-rev).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from . import api


def _print(result: dict, as_json: bool, human=None) -> int:
    if as_json:
        sys.stdout.write(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    else:
        if result.get("ok"):
            sys.stdout.write((human(result) if human else json.dumps(result, indent=1, ensure_ascii=False)) + "\n")
        else:
            sys.stdout.write(f"{result.get('code')}: {result.get('message')}\n")
        for i in result.get("issues", []) if not result.get("ok") else []:
            extra = f" (did you mean {', '.join(i['did_you_mean'])}?)" if i.get("did_you_mean") else ""
            sys.stdout.write(f"  {i['severity']:7} {i['code']:28} {i['path'] or '/'}: {i['message']}{extra}\n")
    sys.stdout.flush()
    return api.exit_code(result)


def _issues_text(result: dict) -> str:
    c = result.get("counts", {})
    head = f"{result.get('path') or 'scene'}: {c.get('error', 0)} error(s), {c.get('warning', 0)} warning(s), " \
           f"{c.get('info', 0)} info"
    lines = [head]
    for i in result.get("issues", []):
        extra = f" (did you mean {', '.join(i['did_you_mean'])}?)" if i.get("did_you_mean") else ""
        lines.append(f"  {i['severity']:7} {i['code']:28} {i['path'] or '/'}: {i['message']}{extra}")
    return "\n".join(lines)


def _read_patch(arg: str, name: str = "patch"):
    try:
        text = sys.stdin.read() if arg == "-" else (Path(arg).read_text(encoding="utf-8") if Path(arg).is_file() else arg)
        return json.loads(text), None
    except (OSError, ValueError) as e:
        return None, {"ok": False, "code": "E_JSON", "error_kind": "invalid", "message": f"{name} is not JSON: {e}",
                      "issues": [{"code": "E_JSON", "severity": "error", "path": f"/{name}",
                                  "message": f"{name} is not JSON: {e}", "auto_fixable": False}]}


class ArgumentError(Exception):
    """An argument-parsing failure, carried out of argparse so --json can report it as an Issue."""

    def __init__(self, result: dict):
        super().__init__(result.get("message"))
        self.result = result


class _Parser(argparse.ArgumentParser):
    """argparse that raises :class:`ArgumentError` (with a machine-readable result) instead of exiting."""

    def error(self, message: str):  # noqa: D401 - argparse hook
        raise ArgumentError(_arg_failure(message, self))


def _arg_failure(message: str, parser: argparse.ArgumentParser) -> dict:
    from starforge.validate.issues import suggest
    path, got, dym = "", None, None
    m = re.search(r"argument (?:\{[^}]*\}|(\S+?)):? invalid choice: '([^']*)' \(choose from (.*)\)", message)
    if m:
        name = (m.group(1) or "cmd").lstrip("-").replace("-", "_")
        got = m.group(2)
        choices = re.findall(r"'([^']*)'", m.group(3))
        dym = suggest(got, choices, cutoff=0.5) or None
        path = f"/{name}"
    elif "the following arguments are required:" in message:
        names = [n.strip().lstrip("-").replace("-", "_") for n in message.split(":", 1)[1].split(",")]
        path = f"/{names[0]}" if names and names[0] else ""
    elif "unrecognized arguments:" in message:
        got = message.split(":", 1)[1].strip()
        path = "/" + got.split()[0].lstrip("-").replace("-", "_") if got else ""
        opts = [o for a in parser._actions for o in a.option_strings]
        dym = suggest(got.split()[0], opts, cutoff=0.5) or None if got else None
    else:
        a = re.search(r"argument (\S+?):", message)
        if a:
            path = "/" + a.group(1).split("/")[-1].lstrip("-").replace("-", "_")
    issue = {"code": "E_BAD_ARGUMENT", "severity": "error", "path": path, "message": message, "auto_fixable": False}
    if got is not None:
        issue["got"] = got
    if dym:
        issue["did_you_mean"] = dym
    return {"ok": False, "code": "E_BAD_ARGUMENT", "error_kind": "invalid", "message": message,
            "usage": parser.format_usage().strip(), "issues": [issue]}


def build_parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="python -m starforge", description=__doc__,
                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=_Parser)

    def cmd(name, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--json", action="store_true", help="print the result as JSON")
        return p

    p = cmd("corridorkey", "Key a clip or frame sequence with CorridorKey 2.0")
    p.add_argument("source")
    p.add_argument("--out", required=True, help="new output directory")
    p.add_argument("--format", choices=("video", "exr"), default="video")
    p.add_argument("--low-vram", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    hints = p.add_mutually_exclusive_group()
    hints.add_argument("--hint-first-frame")
    hints.add_argument("--hint-video")

    p = cmd("call", "call any tool by name with its JSON arguments, as the MCP server does")
    p.add_argument("tool")
    p.add_argument("arguments", nargs="?", default="{}", help="arguments file, inline JSON, or - for stdin")

    p = cmd("describe", "capability document (starforge.capabilities/1)")
    p.add_argument("--show")
    p.add_argument("--section")
    p.add_argument("--full", action="store_true", help="include bone lists and raw avatar metadata")
    p = cmd("list", "list one asset kind")
    p.add_argument("kind")
    p.add_argument("--show")
    p.add_argument("--query")
    p = cmd("schema", "print a JSON Schema by name, or export the spec schemas")
    p.add_argument("name", nargs="?")
    p.add_argument("--export", action="store_true", help="write the spec-owned schemas (python -m starforge.spec schema)")
    p.add_argument("--out", help="directory for --export (default starforge/schemas)")
    p = cmd("get", "read a scene file (document, rev, last editor)")
    p.add_argument("scene")
    p = cmd("validate", "validate a scene file")
    p.add_argument("scene")
    p.add_argument("--level", default="plan", choices=["schema", "refs", "plan", "preview", "final"])
    p.add_argument("--fix", action="store_true", help="apply auto-fixable fixes in memory and report")
    p.add_argument("--write", action="store_true", help="with --fix: save the fixes through patch_scene")
    p.add_argument("--agent-id")
    p = cmd("patch", "apply an RFC 6902 patch to a scene file (if_rev concurrency)")
    p.add_argument("scene")
    p.add_argument("patch", help="patch file, inline JSON, or - for stdin")
    p.add_argument("--if-rev", type=int, required=True)
    p.add_argument("--agent-id")
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--level", default="plan", choices=["schema", "refs", "plan", "preview", "final"])
    p = cmd("scaffold", "create a minimal valid scene for a show")
    p.add_argument("show")
    p.add_argument("--cast", help="comma-separated presenter ids")
    p.add_argument("--out")
    p.add_argument("--id", dest="scene_id")
    p.add_argument("--title")
    p.add_argument("--agent-id")
    p = cmd("import", "import a build timeline.json / script_v3.json / replay program.json as a scene")
    p.add_argument("src")
    p.add_argument("--out")
    p.add_argument("--kind", default="auto")
    p.add_argument("--id", dest="scene_id")
    p.add_argument("--show")
    p.add_argument("--agent-id")
    p.add_argument("--summary", action="store_true", help="leave the scene document out of the result")
    p = cmd("trim", "write a new scene holding a run of a scene's lines (trim_scene)")
    p.add_argument("scene")
    p.add_argument("--out", required=True)
    p.add_argument("--from", dest="from_line")
    p.add_argument("--to", dest="to_line")
    p.add_argument("--lines", help="comma-separated line ids")
    p.add_argument("--tail", type=float, default=1.0)
    p.add_argument("--agent-id")
    p = cmd("lipsync", "visemes for one line WAV (starforge.visemes/1)")
    p.add_argument("wav", nargs="?")
    p.add_argument("--text")
    p.add_argument("--text-file")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--line-id")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--doctor", action="store_true", help="report the lip-sync backend and exit")
    p = cmd("plan_performance", "propose auto gestures, nods, gaze and blinks for a scene from its speech timing")
    p.add_argument("scene")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--density", default="1.0", help="number in (0, 3] or low|normal|high")
    p.add_argument("--include", help="comma-separated kinds: beats,head_tilts,nods,listener_gaze,speaker_gaze,blinks")
    p.add_argument("--words", help="JSON file {line_id: [{word,start,end}]} (line-relative seconds)")
    p.add_argument("--visemes", help="JSON file: {line_id: visemes doc or path} or a list of visemes docs/paths")
    p.add_argument("--rules", help="rules overrides: JSON file or inline JSON (shape: schema performance_rules)")
    p.add_argument("--backend", help="renderer id: propose only gestures it renders (describe gestures backends)")
    p.add_argument("--keep-auto", action="store_true", help="keep earlier auto entries instead of replacing them")
    p.add_argument("--apply", action="store_true", help="include the patched scene (in memory) in the result")
    p.add_argument("--summary", action="store_true", help="stats and issues only")
    p.add_argument("--write", action="store_true", help="save the plan into the scene file through patch_scene")
    p.add_argument("--agent-id")
    p = cmd("assemble", "assemble a rundown into an mp4 (starforge.edit)")
    p.add_argument("rundown")
    p.add_argument("out", nargs="?")
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--workers", type=int)
    p = cmd("qa", "run data-level quality gates on a scene and/or its audio (starforge.qa/1)")
    p.add_argument("scene", nargs="?")
    p.add_argument("--assembled", help="assembled media file (e.g. assemble output mp4)")
    p.add_argument("--mix", help="mix WAV")
    p.add_argument("--gates", help="comma-separated gate ids or families (default: all implemented)")
    p.add_argument("--visemes", action="append", help="LINE_ID=visemes.json (repeatable) or a JSON file "
                   "{line_id: path}")
    p.add_argument("--threshold", action="append", help="GATE_ID.KEY=NUMBER override (repeatable)")
    p = cmd("plan_shots", "scene -> render doc through cached stages (a plan job)")
    p.add_argument("scene")
    p.add_argument("--profile", default="preview", choices=["preview", "final"])
    p.add_argument("--stages", help="comma-separated optional stages: words,visemes,performance (or 'none')")
    p.add_argument("--force", help="comma-separated stages to recompute ('all', 'tts:L3', ...)")
    p.add_argument("--tts", choices=["auto", "reuse", "synthesize"])
    p.add_argument("--no-strict", action="store_true", help="non-strict renderer preflight")
    p.add_argument("--seed", type=int)
    p.add_argument("--full", action="store_true", help="inline the render doc and resolved scene")
    p.add_argument("--backend", choices=["legacy", "stage"],
                   help="render backend the doc is compiled for (default: the show config's stage.renderer, else "
                        "legacy)")
    p.add_argument("--agent-id")
    for name, help_ in (("render_preview", "preview stills or frames through the studio renderer (a job)"),
                        ("render_final", "final chunked render (a job; refuses unapproved avatars; never publishes)")):
        p = cmd(name, help_)
        p.add_argument("scene", nargs="?")
        p.add_argument("--job", help="a finished plan_shots job id instead of a scene")
        if name == "render_preview":
            p.add_argument("--stills", help="comma-separated seconds")
        p.add_argument("--frames", help="A-B inclusive global frame range")
        if name == "render_final":
            p.add_argument("--chunk", type=int, help="frames per Blender run")
        p.add_argument("--no-strict", action="store_true")
        p.add_argument("--gpu-wait", type=float)
        p.add_argument("--backend", choices=["legacy", "stage"],
                       help="renderer backend (default: the show config's stage.renderer, else legacy)")
        p.add_argument("--agent-id")
    p = cmd("inspect_render", "labelled contact sheet / frame metadata of a render")
    p.add_argument("job", nargs="?")
    p.add_argument("--dir", dest="render_dir")
    p.add_argument("--mode", default="contact_sheet", choices=["contact_sheet", "frame", "vlm"])
    p.add_argument("--at", type=float)
    p.add_argument("--max-frames", type=int, default=48)
    p = cmd("storyboard", "storyboard a scene: shot table, clay panels, pages + PDF, animatic (a job)")
    p.add_argument("scene", nargs="?")
    p.add_argument("--job", help="a finished plan_shots job id instead of a scene")
    p.add_argument("--out", help="new output folder under output/")
    p.add_argument("--panels", default="render", choices=["render", "schematic"])
    p.add_argument("--look", default="clay", choices=["clay", "texture"])
    p.add_argument("--no-pages", action="store_true", help="skip page PNGs and the PDF")
    p.add_argument("--no-animatic", action="store_true", help="skip the animatic MP4")
    p.add_argument("--notes", help="storyboard_notes/1 file (or inline JSON) to apply first")
    p.add_argument("--gpu-wait", type=float)
    p.add_argument("--full", action="store_true", help="return the whole storyboard.json as 'shots'")
    p.add_argument("--agent-id")
    p = cmd("job_status", "state and result of a job")
    p.add_argument("job")
    p = cmd("list_jobs", "recent jobs, newest first")
    p.add_argument("--kind")
    p.add_argument("--status")
    p.add_argument("--scene", dest="scene_id")
    p.add_argument("--limit", type=int, default=20)
    p = cmd("cancel_job", "cancel a queued or running job")
    p.add_argument("job")
    cmd("doctor", "report interpreter, packages, binaries and network needs")
    sub.add_parser("mcp", help="run the MCP server on stdio (JSON-RPC 2.0, newline-delimited)")
    for name, desc in api.PLANNED.items():
        p = cmd(name, f"[planned] {desc}")
        p.add_argument("rest", nargs=argparse.REMAINDER)
    return ap


def main(argv: list[str] | None = None) -> int:
    """Run one command. A crash never escapes as a traceback with exit 1: it becomes E_INTERNAL (exit 3)."""
    raw = list(sys.argv[1:] if argv is None else argv)
    try:
        return _main(raw)
    except (SystemExit, KeyboardInterrupt, BrokenPipeError):
        raise
    except Exception as e:
        import traceback
        tb = traceback.extract_tb(e.__traceback__)[-1]
        r = api._fail("E_INTERNAL", f"python -m starforge crashed: {type(e).__name__}: {e} "
                      f"({Path(tb.filename).name}:{tb.lineno})", kind="runtime")
        return _print(r, "--json" in raw)


def _main(raw: list[str]) -> int:
    try:
        args = build_parser().parse_args(raw)
    except ArgumentError as e:
        if "--json" in raw:
            return _print(e.result, True)
        sys.stderr.write(e.result["usage"] + "\n" + f"python -m starforge: error: {e.result['message']}\n")
        if e.result["issues"][0].get("did_you_mean"):
            sys.stderr.write(f"did you mean: {', '.join(e.result['issues'][0]['did_you_mean'])}?\n")
        return 2
    if args.cmd != "mcp":
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(encoding="utf-8")
            except (AttributeError, ValueError):
                pass
    j = getattr(args, "json", False)
    if args.cmd == "corridorkey":
        from .corridorkey import key
        return _print(key(args.source, args.out, output_format=args.format,
                          low_vram=args.low_vram, dry_run=args.dry_run,
                          hint_first_frame=args.hint_first_frame, hint_video=args.hint_video), j)
    if args.cmd == "call":
        given, err = _read_patch(args.arguments, "arguments")
        return _print(err or api.call_tool(args.tool, given), j)
    if args.cmd == "mcp":
        from . import mcp_server
        return mcp_server.main()
    if args.cmd in api.PLANNED:
        return _print(getattr(api, args.cmd)(), j)
    if args.cmd == "describe":
        r = api.describe(show=args.show, section=args.section, detail="full" if args.full else "summary")
        return _print(r, j)
    if args.cmd == "list":
        r = api.list_assets(args.kind, show=args.show, query=args.query)
        return _print(r, j, lambda r: "\n".join(f"{x.get('id')}: {x.get('desc') or x.get('description') or ''}"
                                                for x in r["items"]))
    if args.cmd == "schema":
        if args.export:
            from starforge.spec import SCHEMA_DIR, export_schemas
            paths = export_schemas(args.out or SCHEMA_DIR)
            return _print({"ok": True, "written": [api._rel(p) for p in paths]}, j)
        if not args.name:
            return _print({"ok": True, "schemas": api.schema_names()}, j, lambda r: "\n".join(r["schemas"]))
        return _print(api.get_schema(args.name), j)
    if args.cmd == "get":
        r = api.get_scene(args.scene)
        return _print(r, j, lambda r: f"{r['path']} rev {r['rev']} (last editor {r['last_editor']})\n"
                      + json.dumps(r["scene"], indent=1, ensure_ascii=False))
    if args.cmd == "validate":
        r = api.validate_scene(path=args.scene, fix=args.fix, level=args.level)
        if args.fix and args.write and r.get("fix_patch") and isinstance(r.get("patched"), dict):
            if r.get("counts", {}).get("error", 0):
                # never save a half-fixed scene: the remaining errors need a decision
                r["write"] = {"ok": False, "written": False, "code": "E_SCENE_INVALID",
                              "message": f"not written: {r['counts']['error']} error(s) remain after the auto-fixes"}
            else:
                w = api.patch_scene(args.scene, r["fix_patch"], if_rev=r.get("rev", 0), agent_id=args.agent_id,
                                    level=args.level)
                r["write"] = w
                if not w.get("ok"):
                    return _print(w, j)
        return _print(r, j, _issues_text)
    if args.cmd == "patch":
        patch, err = _read_patch(args.patch)
        if err:
            return _print(err, j)
        r = api.patch_scene(args.scene, patch, if_rev=args.if_rev, agent_id=args.agent_id, force=args.force,
                            level=args.level, dry_run=args.dry_run)
        return _print(r, j, lambda r: f"{r['path']}: rev {r['previous_rev']} -> {r['rev']}"
                                      + (f" (backup {r['backup']})" if r.get("backup") else " (dry run)")
                                      + "\n" + _issues_text(r))
    if args.cmd == "scaffold":
        cast = [c.strip() for c in args.cast.split(",") if c.strip()] if args.cast else None
        r = api.scaffold_scene(args.show, cast=cast, out=args.out, scene_id=args.scene_id, title=args.title,
                               agent_id=args.agent_id)
        return _print(r, j, lambda r: (f"wrote {r['path']}\n" if r.get("path") else "")
                      + json.dumps(r["scene"], indent=1, ensure_ascii=False))
    if args.cmd == "import":
        r = api.import_scene(args.src, args.out, kind=args.kind, scene_id=args.scene_id, show=args.show,
                             agent_id=args.agent_id, detail="summary" if args.summary else "full")
        return _print(r, j, lambda r: f"{r['kind']} -> {r.get('path') or 'scene (not written)'}: {r['lines']} "
                      f"line(s), timing {r['timing']}, {r['counts']}")
    if args.cmd == "trim":
        r = api.trim_scene(args.scene, args.out, from_line=args.from_line, to_line=args.to_line, lines=args.lines,
                           tail=args.tail, agent_id=args.agent_id)
        return _print(r, j, lambda r: f"wrote {r['path']}: {len(r['kept_lines'])} line(s), duration {r['duration']}, "
                      f"dropped {r['dropped']}, {r['counts']}")
    if args.cmd == "lipsync":
        if args.doctor:
            from starforge.lipsync import doctor as lip_doctor
            d = lip_doctor()
            return _print({"ok": bool(d.get("available")), **d, **({} if d.get("available") else {
                "code": "E_LIPSYNC_BACKEND_MISSING", "error_kind": "runtime", "message": "rhubarb not available"})}, j)
        if not args.wav:
            return _print(api._fail("E_BAD_ARGUMENT", "a WAV path is required", path="/wav"), j)
        text = args.text
        if args.text_file:
            try:
                text = Path(args.text_file).read_text(encoding="utf-8")
            except OSError as e:
                return _print(api._fail("E_FILE_NOT_FOUND", f"cannot read --text-file: {e}", path="/text_file"), j)
        r = api.lipsync(args.wav, text, fps=args.fps, line_id=args.line_id, refresh=args.refresh)
        return _print(r, j, lambda r: r["path"])
    if args.cmd == "plan_performance":
        rules = None
        if args.rules:
            rules, err = _read_patch(args.rules)
            if err:
                err["issues"][0]["path"] = err["path"] = "/rules"
                return _print(err, j)
        r = api.plan_performance(path=args.scene, seed=args.seed, density=args.density,
                                 include=[k.strip() for k in args.include.split(",") if k.strip()] if args.include
                                 else None, words=args.words, visemes=args.visemes, rules=rules,
                                 replace_auto=not args.keep_auto, apply=args.apply, backend=args.backend,
                                 detail="summary" if args.summary and not args.write else "full")
        if args.write and r.get("ok") and r.get("patch"):
            w = api.patch_scene(args.scene, r["patch"], if_rev=r.get("rev", 0), agent_id=args.agent_id)
            r["write"] = {k: w.get(k) for k in ("ok", "code", "message", "rev", "previous_rev", "backup", "written")
                          if k in w}
            if args.summary:
                for k in ("proposed", "patch", "scene"):
                    r.pop(k, None)
            if not w.get("ok"):
                return _print(w, j)
        return _print(r, j, lambda r: "\n".join(
            [f"{r.get('path') or 'scene'}: {r['stats']['proposed']} proposed {r['stats']['by_kind']}"]
            + [f"  {s}: {v['gestures_per_6s']} gestures / 6 s, max gap {v['max_speech_gap_s']} s"
               for s, v in r["stats"]["speakers"].items()]
            + ([f"  wrote rev {r['write'].get('rev')}"] if r.get("write") else [])
            + [f"  {i['severity']:7} {i['code']:28} {i['path'] or '/'}: {i['message']}" for i in r["issues"]]))
    if args.cmd == "assemble":
        r = api.assemble_episode(args.rundown, args.out, validate_only=args.validate_only, workers=args.workers)
        return _print(r, j)
    if args.cmd == "qa":
        return _qa(args, j)
    if args.cmd == "doctor":
        return _print(api.doctor(), j)
    if args.cmd == "storyboard":
        kw = {"job_id": args.job, "out": args.out, "panels": args.panels, "look": args.look,
              "pages": not args.no_pages, "animatic": not args.no_animatic, "notes": args.notes,
              "agent_id": args.agent_id, "detail": "full" if args.full else "summary"}
        if args.gpu_wait is not None:
            kw["gpu_wait"] = args.gpu_wait
        r = api.storyboard(path=args.scene, **kw)
        return _print(r, j, _storyboard_text)
    if args.cmd in api.JOB_TOOLS:
        return _jobs_cmd(args, j)
    return 2  # pragma: no cover - argparse rejects unknown commands


def _storyboard_text(r: dict) -> str:
    out = [f"{r.get('job_id')}: {r.get('status')}"]
    for k in ("storyboard", "pdf", "animatic", "review"):
        if r.get(k):
            out.append(f"  {k}: {r[k]}")
    for s in r.get("shots") or []:
        if isinstance(s, dict) and "move_label" in s:
            out.append(f"  {s['id']} {s.get('tc_in')} {s['duration']:6.2f}s {s['shot_type']:12} "
                       f"{','.join(s['subjects']):24} {s['move_label']}")
    for i in r.get("issues") or []:
        out.append(f"  {i.get('severity', ''):7} {i.get('code', '')}: {i.get('message', '')}")
    return chr(10).join(out)


def _csv(v: str | None) -> list[str] | None:
    return [x.strip() for x in v.split(",") if x.strip()] if v else None


def _job_text(r: dict) -> str:
    head = f"{r.get('job_id')}: {r.get('status')}"
    for s in r.get("stages") or []:
        extra = f" ({s['hits']} hit / {s['misses']} miss)" if "hits" in s else ""
        head += f"\n  {s.get('name', '?'):12} {s.get('cache', '-'):8} {s.get('seconds', 0):7.2f}s{extra}"
    for k in ("render_doc", "contact_sheet", "output_dir"):
        if r.get(k):
            head += f"\n  {k}: {r[k]}"
    return head


def _jobs_cmd(args, j: bool) -> int:
    if args.cmd == "plan_shots":
        stages = [] if (args.stages or "").strip().lower() == "none" else _csv(args.stages)
        r = api.plan_shots(path=args.scene, profile=args.profile, stages=stages, force=_csv(args.force),
                           tts=args.tts, strict=not args.no_strict, seed=args.seed,
                           detail="full" if args.full else "summary", agent_id=args.agent_id,
                           backend=args.backend)
        return _print(r, j, _job_text)
    if args.cmd in ("render_preview", "render_final"):
        frames = None
        if args.frames:
            m = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", args.frames)
            if not m:
                return _print(api._fail("E_BAD_ARGUMENT", f"--frames {args.frames!r} must be A-B", path="/frames",
                                        got=args.frames), j)
            frames = [int(m.group(1)), int(m.group(2))]
        kw = {"job_id": args.job, "frames": frames, "strict": not args.no_strict, "agent_id": args.agent_id}
        if args.gpu_wait is not None:
            kw["gpu_wait"] = args.gpu_wait
        if args.backend is not None:
            kw["backend"] = args.backend
        if args.cmd == "render_preview":
            stills = None
            if args.stills:
                try:
                    stills = [float(x) for x in _csv(args.stills)]
                except ValueError:
                    return _print(api._fail("E_BAD_ARGUMENT", f"--stills {args.stills!r} must be comma-separated "
                                            "seconds", path="/stills", got=args.stills), j)
            r = api.render_preview(path=args.scene, stills=stills, **kw)
        else:
            r = api.render_final(path=args.scene, chunk_frames=args.chunk, **kw)
        return _print(r, j, _job_text)
    if args.cmd == "inspect_render":
        r = api.inspect_render(args.job, render_dir=args.render_dir, mode=args.mode, at=args.at,
                               max_frames=args.max_frames)
        return _print(r, j, lambda r: r.get("contact_sheet") or json.dumps(r.get("frame"), indent=1))
    if args.cmd == "job_status":
        return _print(api.job_status(args.job), j, _job_text)
    if args.cmd == "list_jobs":
        r = api.list_jobs(kind=args.kind, status=args.status, scene_id=args.scene_id, limit=args.limit)
        return _print(r, j, lambda r: "\n".join(f"{x['id']}  {x['status']:9} {x.get('scene_id')}" for x in r["jobs"]))
    r = api.cancel_job(args.job)
    return _print(r, j, lambda r: f"{r['job_id']}: {r['status']}")


def _qa(args, j: bool) -> int:
    visemes, thresholds = None, None
    for v in args.visemes or []:
        if "=" in v:
            lid, path = v.split("=", 1)
            visemes = {**(visemes or {}), lid.strip(): path.strip()}
            continue
        try:
            doc = json.loads(Path(v).read_text(encoding="utf-8")) if Path(v).is_file() else json.loads(v)
        except (OSError, ValueError) as e:
            return _print(api._fail("E_BAD_ARGUMENT", f"--visemes {v!r} is neither LINE_ID=PATH nor a JSON "
                                    f"object file: {e}", path="/visemes", got=v), j)
        visemes = {**(visemes or {}), **doc} if isinstance(doc, dict) else doc
    for th in args.threshold or []:
        m = re.match(r"^\s*([a-z0-9_]+\.[a-z0-9_]+)\.([a-z0-9_]+)\s*=\s*(-?[0-9.]+(?:e-?[0-9]+)?)\s*$", th)
        if not m:
            return _print(api._fail("E_BAD_ARGUMENT", f"--threshold {th!r} must look like GATE_ID.KEY=NUMBER, e.g. "
                                    "timing.dead_air.max_gap_s=2.5", path="/thresholds", got=th), j)
        thresholds = thresholds or {}
        thresholds.setdefault(m.group(1), {})[m.group(2)] = float(m.group(3))
    gates = [g.strip() for g in args.gates.split(",") if g.strip()] if args.gates else None
    r = api.run_qa(args.scene, assembled=args.assembled, mix=args.mix, gates=gates, visemes=visemes,
                   thresholds=thresholds)
    if not j and "gates" in r:
        from starforge.qa.report import summary_text
        sys.stdout.write(summary_text(r) + chr(10))
        sys.stdout.flush()
        return api.exit_code(r)
    return _print(r, j)


if __name__ == "__main__":
    sys.exit(main())
