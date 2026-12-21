"""``python -m starforge.spec schema [--out DIR]`` writes the spec JSON Schemas;
``python -m starforge.spec check <scene.json>`` prints Issues as JSON (exit 0 ok, 2 invalid)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import SCHEMA_DIR, check, export_schemas


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m starforge.spec")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("schema", help="export scene/issue/visemes/avatar JSON Schemas")
    s.add_argument("--out", default=str(SCHEMA_DIR))
    c = sub.add_parser("check", help="schema + consistency issues for a scene file")
    c.add_argument("scene")
    args = ap.parse_args(argv)
    if args.cmd == "schema":
        paths = export_schemas(args.out)
        print(json.dumps({"ok": True, "written": [str(p) for p in paths]}, indent=1))
        return 0
    try:
        doc = json.loads(Path(args.scene).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(json.dumps({"ok": False, "issues": [{"code": "E_JSON", "severity": "error", "path": "",
                                                   "message": str(e), "auto_fixable": False}]}, indent=1))
        return 2
    issues = check(doc)
    ok = not any(i["severity"] == "error" for i in issues)
    print(json.dumps({"ok": ok, "issues": issues}, indent=1, ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
