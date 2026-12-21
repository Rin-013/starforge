"""``python -m starforge.registry describe|list ...`` - JSON on stdout.

Exit codes: 0 ok, 2 invalid arguments (the JSON then holds ``{"ok": false, "issues": [...]}``).
"""
from __future__ import annotations

import argparse
import json
import sys

from .capabilities import ASSET_KINDS, SECTIONS, RegistryError, describe, list_assets


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m starforge.registry", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("describe", help="print starforge.capabilities/1")
    d.add_argument("--show")
    d.add_argument("--section", help=f"one of {', '.join(SECTIONS)}")
    d.add_argument("--studio-vocab", help="renderer vocabulary (starforge.vocab/1) to use instead of the default")
    d.add_argument("--no-cache", action="store_true", help="do not read or write the avatar cache")
    li = sub.add_parser("list", help="list one asset kind")
    li.add_argument("kind", help=f"one of {', '.join(ASSET_KINDS)}")
    li.add_argument("--show")
    li.add_argument("--query")
    for p in (d, li):
        p.add_argument("--compact", action="store_true", help="no indentation")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "describe":
            kw = {"show": args.show, "section": args.section, "studio_vocab": args.studio_vocab}
            if args.no_cache:
                kw["cache_dir"] = None
            out = describe(**kw)
        else:
            out = {"ok": True, "kind": args.kind, "items": list_assets(args.kind, show=args.show, query=args.query)}
    except RegistryError as exc:
        json.dump({"ok": False, "issues": exc.issues}, sys.stdout, indent=None if args.compact else 2)
        sys.stdout.write("\n")
        return 2
    json.dump(out, sys.stdout, indent=None if args.compact else 2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
