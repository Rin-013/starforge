#!/usr/bin/env python3
"""Explicit local acquisition of Starforge character resources. Powered by Poly Haven."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
DEFAULT_CACHE = Path.home() / ".cache" / "starforge" / "character_creation"
AGENT = "Starforge-CharacterCreation/1.0 (https://github.com/Rin-013/starforge)"
MAX_BYTES = 80 * 1024 * 1024


def request(url):
    if urlparse(url).scheme != "https":
        raise ValueError("HTTPS required")
    response = urlopen(Request(url, headers={"User-Agent": AGENT}), timeout=60)
    if urlparse(response.geturl()).scheme != "https":
        response.close()
        raise ValueError("HTTPS redirect required")
    return response


def save_texture(url, dest, expected_md5=None, expected_size=None):
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite {dest}")
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    size = 0
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            with request(url) as response:
                while block := response.read(1024 * 1024):
                    size += len(block)
                    if size > MAX_BYTES:
                        raise ValueError("Texture exceeds local size limit")
                    sha.update(block)
                    md5.update(block)
                    tmp.write(block)
            tmp.flush()
            if expected_md5 and md5.hexdigest().lower() != expected_md5.lower():
                raise ValueError("Upstream MD5 mismatch")
            if expected_size is not None and size != expected_size:
                raise ValueError("Upstream file size mismatch")
        except BaseException:
            tmp.close()
            tmp_path.unlink(missing_ok=True)
            raise
    tmp_path.rename(dest)
    return {"file": dest.name, "url": url, "sha256": sha.hexdigest(), "bytes": size}


def fetch_polyhaven(entry, dest):
    asset_id = entry["asset_id"]
    if not re.fullmatch(r"[a-z0-9_]+", asset_id):
        raise ValueError("Unexpected asset ID")
    with request("https://api.polyhaven.com/files/" + asset_id) as response:
        files = json.load(response)
    downloaded = []
    # Select only useful individual maps, not blend files or dependency archives.
    for key in ("diff", "rough", "nor_gl", "disp", "ao", "metal"):
        formats = files.get(key, {}).get("1k", {})
        info = formats.get("png") or formats.get("jpg")
        if not info or not info.get("url"):
            continue
        url = info["url"]
        filename = Path(urlparse(url).path).name
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.(?:png|jpg)", filename):
            raise ValueError("Unexpected texture filename")
        downloaded.append(save_texture(url, dest / filename, info.get("md5"), info.get("size")))
    if not downloaded:
        raise RuntimeError("No supported maps found; use the source page manually")
    return {"files": downloaded, "credit": "Powered by Poly Haven"}


def fetch_git(entry, dest):
    url = entry["url"]
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.netloc != "github.com" or not re.fullmatch(r"/[\w.-]+/[\w.-]+", parsed.path):
        raise ValueError("Expected a public GitHub repository URL")
    target = dest / "source"
    # Never run installation scripts, submodule checkout, or project code.
    subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "clone", "--depth", "1", "--", url, str(target)], check=True)
    commit = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
    return {"git_commit": commit, "path": "source"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    sub = parser.add_subparsers(dest="action", required=True)
    listing = sub.add_parser("list")
    listing.add_argument("--category")
    fetching = sub.add_parser("fetch")
    fetching.add_argument("ids", nargs="+")
    args = parser.parse_args()
    catalog = json.loads((HERE / "catalog.json").read_text(encoding="utf-8"))
    entries = {e["id"]: e for e in catalog["entries"]}
    if args.action == "list":
        for e in entries.values():
            if not args.category or e["category"] == args.category:
                print(f"{e['id']:24} {e['category']:12} {e['method']:10} {e['name']} | {e['license']} | {e['url']}")
        return 0
    cache = args.cache.expanduser().resolve()
    repo = HERE.parent.resolve()
    if cache == repo or repo in cache.parents:
        parser.error("Cache must be outside the public Starforge repository")
    unknown = set(args.ids) - entries.keys()
    if unknown:
        parser.error("Unknown IDs: " + ", ".join(sorted(unknown)))
    failed = False
    for id_ in dict.fromkeys(args.ids):
        e = entries[id_]
        if e["method"] == "manual" or e["policy"] in {"review", "reference"}:
            print(f"MANUAL {id_}: {e['url']} | {e['license']} | {e['notes']}")
            continue
        if not re.fullmatch(r"[a-z0-9-]+", id_):
            parser.error("Invalid catalog ID")
        dest = cache / id_
        try:
            dest.mkdir(parents=True, exist_ok=False)
            if e["method"] == "git":
                details = fetch_git(e, dest)
            elif e["method"] == "polyhaven":
                details = fetch_polyhaven(e, dest)
            else:
                raise ValueError("Unsupported acquisition method")
            provenance = {"catalog_entry": e, "review_status": "downloaded-not-approved", **details}
            (dest / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
            print(f"FETCHED {id_}: {dest} (review before use)")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            failed = True
            print(f"FAILED {id_}: {exc}; inspect any partial folder before retrying")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
