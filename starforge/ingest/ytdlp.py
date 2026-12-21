"""Acquire a source clip with yt-dlp, trim it with FFmpeg, and write its rights record.

    python -m starforge.ingest.ytdlp --show-dir shows/<show>/clips --id wall-incident-001 \
        --url "https://www.youtube.com/watch?v=..." --start 61.5 --end 95 \
        --cookies-from-browser chrome        # needed when YouTube asks to "confirm you're not a bot"

--show-dir is required: the engine has no default show, so each clip lands in the clip folder of the
show that asked for it (project-relative or absolute).

Layout (git-ignored media, versionable records):
    <show-dir>/incoming/<clip_id>/source.<ext>     full download (kept, never overwritten)
    <show-dir>/incoming/<clip_id>/clip.mp4         trimmed working clip (re-encoded, frame-accurate)
    <show-dir>/rights/<clip_id>.json               provenance + licence + hashes + review status

Whether a clip may be used is the project's decision; the rights record is where it is written down. Cookies stay in the browser: we never copy or store them.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path

from starforge.project import ROOT
ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,63}$")


def rights_record(info: dict, *, clip_id: str, section: tuple[float, float] | None, files: dict,
                  notes: str = "") -> dict:
    """Build the rights/provenance record from yt-dlp's info dict (no network access)."""
    lic = info.get("license") or ""
    return {
        "schema_version": 1,
        "clip_id": clip_id,
        "source": {
            "platform": info.get("extractor_key") or info.get("extractor"),
            "url": info.get("webpage_url") or info.get("original_url"),
            "video_id": info.get("id"),
            "title": info.get("title"),
            "uploader": info.get("uploader") or info.get("channel"),
            "uploader_url": info.get("uploader_url") or info.get("channel_url"),
            "upload_date": info.get("upload_date"),
            "duration": info.get("duration"),
            "license": lic or "standard (not Creative Commons)",
            "creative_commons": "creative commons" in lic.lower(),
        },
        "section": {"start": section[0], "end": section[1]} if section else None,
        "files": files,
        "game": None, "patch": None,
        "acquired_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "acquired_with": "yt-dlp + ffmpeg",
        "usage_basis": "commentary or analysis; creator credited",
        "credit_line": f"Gameplay: {info.get('uploader') or info.get('channel') or 'unknown'} ({info.get('webpage_url') or ''})",
        "restrictions": [],
        "review_status": "unreviewed",
        "notes": notes,
    }


def _sha256(path: Path) -> str:
    from starforge.replay.clip import sha256_file
    return sha256_file(path)


def ingest(url: str, clip_id: str, *, show_dir: str | Path, start: float | None = None, end: float | None = None,
           cookies_from_browser: str | None = None, cookies_file: str | None = None, max_height: int = 1080,
           notes: str = "") -> dict:
    if not ID_RE.match(clip_id):
        raise ValueError("clip_id must be lowercase letters/digits/._- (3-64 chars)")
    show_dir = Path(show_dir) if Path(show_dir).is_absolute() else ROOT / show_dir
    work = show_dir / "incoming" / clip_id
    rights_path = show_dir / "rights" / f"{clip_id}.json"
    if work.exists() or rights_path.exists():
        raise FileExistsError(f"clip id {clip_id!r} already exists; pick a new id (nothing is overwritten)")
    work.mkdir(parents=True)
    rights_path.parent.mkdir(parents=True, exist_ok=True)
    import yt_dlp
    opts = {
        "outtmpl": str(work / "source.%(ext)s"),
        "format": f"bv*[height<={max_height}]+ba/b[height<={max_height}]/b",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "writeinfojson": True,
        "quiet": True,
        "no_warnings": True,
        "js_runtimes": {"node": {}},
    }
    if cookies_from_browser:
        opts["cookiesfrombrowser"] = (cookies_from_browser,)
    if cookies_file:
        opts["cookiefile"] = cookies_file
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        src = Path(ydl.prepare_filename(info)).with_suffix(".mp4")
    if not src.is_file():
        cands = sorted(work.glob("source.*"))
        cands = [c for c in cands if c.suffix not in (".json", ".part")]
        if not cands:
            raise RuntimeError("yt-dlp finished but no media file was written")
        src = cands[0]
    files = {"source": {"path": str(src.relative_to(ROOT)), "sha256": _sha256(src)}}
    clip = src
    if start is not None or end is not None:
        clip = work / "clip.mp4"
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n"]
        if start is not None:
            cmd += ["-ss", f"{start:.3f}"]
        cmd += ["-i", str(src)]
        if end is not None:
            cmd += ["-t", f"{(end - (start or 0)):.3f}"]
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(clip)]
        subprocess.run(cmd, check=True)
        files["clip"] = {"path": str(clip.relative_to(ROOT)), "sha256": _sha256(clip)}
    rec = rights_record(info, clip_id=clip_id, section=(start, end) if (start is not None or end is not None) else None,
                        files=files, notes=notes)
    rights_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--id", required=True, dest="clip_id")
    ap.add_argument("--show-dir", required=True,
                    help="the show's clip folder, e.g. shows/<show>/clips (required: there is no default show)")
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    ap.add_argument("--cookies-from-browser")
    ap.add_argument("--cookies-file")
    ap.add_argument("--notes", default="")
    a = ap.parse_args(argv)
    rec = ingest(a.url, a.clip_id, show_dir=a.show_dir, start=a.start, end=a.end,
                 cookies_from_browser=a.cookies_from_browser, cookies_file=a.cookies_file, notes=a.notes)
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
