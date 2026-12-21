"""Replay frame feeds on stage screens (pure: stdlib + numpy; no bpy).

A render doc's ``overlays.replay`` entries that point at an exported frame bundle (``starforge.replay_frames/1``,
written by ``starforge.replay.export``) play frame by frame on a named set screen::

    {"start": 75, "end": 87.5, "fps": 30, "screen": "replay",
     "frames_dir": "output/.../screen-feed/frames", "index": "output/.../screen-feed/index.json"}

Paths are project-relative. At stage time ``t`` the screen shows bundle frame ``floor((t - start) * fps)``
clamped to the last frame; ``end`` is exclusive. Outside every window the screen shows the set default.

:func:`load_feeds` validates the entries and their bundles and returns ``(feeds, issues)`` with Issue-shaped
problems; :func:`frame_at` / :func:`active_frame` pick the frame for a time; :func:`verify_frames` checks the
PNG hashes of the frames a render actually shows (a mismatch is a warning). :func:`feed_light` turns a
frame's mean colour into the screen's light (bounce) colour and level and :func:`screen_emission` its
emission strength: the screen is a light source on the presenters near it (CONTRACT pass order: the lighting
pass keys both, after the camera).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "starforge.replay_frames/1"
SOURCE = "starforge.stage.replay_feed"
FRAME_PATTERN = "%06d.png"
EPS = 1e-6

# How a replay reads on an LED wall (overlay entries may override ``brightness`` and ``bounce``):
# * emission: the screen's emission strength while a replay plays. The set's default content is a dark brand
#   loop at ~1; footage needs ~2.4 so mid-tones read on camera under the show exposure while whites stay
#   under the AgX shoulder (no clipping, no bloom halo).
# * bounce: the screen as a light source. The rig's bounce light for that screen takes the frame's mean
#   colour (partly desaturated) and scales its energy with the frame's mean luminance relative to
#   ``bounce_ref_luma``, times ``bounce_gain``, within ``bounce_range``; ``smooth_frames`` averages the
#   neighbouring frames so cuts inside the replay do not strobe the presenters.
REPLAY_LOOK = {"emission": 2.7, "bounce_gain": 6.0, "bounce_ref_luma": 0.12, "bounce_range": [0.4, 3.0],
               "bounce_desaturate": 0.35, "smooth_frames": 2}


def _issue(code: str, path: str, message: str, got: Any = None, severity: str | None = None) -> dict:
    i = {"code": code, "severity": severity or ("warning" if code.startswith("W_") else "error"), "path": path,
         "message": message, "auto_fixable": False, "source": SOURCE}
    if got is not None:
        i["got"] = got
    return i


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _project_file(root: Path, rel: Any) -> Path | None:
    """A project-relative path inside ``root`` (None for absolute, network or escaping paths)."""
    if not isinstance(rel, str) or not rel or rel.replace("\\", "/").startswith(("/", "//")) or ":" in rel:
        return None
    p = (root / rel).resolve()
    try:
        p.relative_to(root.resolve())
    except ValueError:
        return None
    return p


def is_frame_feed(entry: Any) -> bool:
    """An ``overlays.replay`` entry that plays a frame bundle (others are still images / programs)."""
    return isinstance(entry, Mapping) and ("frames_dir" in entry or "index" in entry)


def load_feeds(doc: Mapping, *, root, screens: Iterable[str] | None = None) -> tuple[list[dict], list[dict]]:
    """Validate the doc's frame-bundle replay overlays. Returns ``(feeds, issues)``; an entry with an error
    is left out of ``feeds``. ``screens``: the set's screen names (an unknown screen is an error).

    Each feed: ``{entry, screen, start, end, fps, frame_count, duration, width, height, index_path,
    frames_dir, files, sha256}`` (absolute ``Path``s)."""
    root = Path(root)
    root_r = root.resolve()
    known = set(screens) if screens is not None else None
    feeds, issues = [], []
    entries = ((doc.get("overlays") or {}).get("replay") or []) if isinstance(doc.get("overlays"), Mapping) else []
    for i, e in enumerate(entries):
        if not is_frame_feed(e):
            continue
        ptr = f"/overlays/replay/{i}"
        bad = []
        start, end, fps = e.get("start"), e.get("end"), e.get("fps")
        if not _num(start) or start < 0:
            bad.append(_issue("E_REPLAY_OVERLAY", ptr + "/start", "Replay start must be a finite time >= 0 s.", start))
        if not _num(end) or (_num(start) and end <= start):
            bad.append(_issue("E_REPLAY_OVERLAY", ptr + "/end", "Replay end must be a finite time after start "
                              "(end is exclusive).", end))
        if type(fps) is not int or not 1 <= fps <= 240:
            bad.append(_issue("E_REPLAY_OVERLAY", ptr + "/fps", "Replay fps must be an integer in 1..240.", fps))
        screen = e.get("screen", "replay")
        if not isinstance(screen, str) or not screen:
            bad.append(_issue("E_REPLAY_OVERLAY", ptr + "/screen", "Replay screen must name a set screen.", screen))
        elif known is not None and screen not in known:
            bad.append(_issue("E_REPLAY_SCREEN", ptr + "/screen", "The set has no screen of this name "
                              f"(screens: {', '.join(sorted(known)) or 'none'}).", screen))
        for k in ("brightness", "bounce"):
            if k in e and (not _num(e[k]) or e[k] < 0):
                bad.append(_issue("E_REPLAY_OVERLAY", f"{ptr}/{k}", f"Replay {k} must be a number >= 0.", e[k]))
        index = _project_file(root, e.get("index"))
        if index is None or not index.is_file():
            bad.append(_issue("E_REPLAY_INDEX", ptr + "/index", "Replay index must be an existing project-relative "
                              "index.json of a frame bundle.", e.get("index")))
        if bad:
            issues.extend(bad)
            continue
        try:
            idx = json.loads(index.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            issues.append(_issue("E_REPLAY_SCHEMA", ptr + "/index", f"Replay index is not readable JSON: {exc}",
                                 e.get("index")))
            continue
        problems = _check_index(idx)
        if problems:
            issues.append(_issue("E_REPLAY_SCHEMA", ptr + "/index", "Replay index is not a completed "
                                 f"{SCHEMA} bundle: " + "; ".join(problems), e.get("index")))
            continue
        if idx["fps"] != fps:
            issues.append(_issue("E_REPLAY_SCHEMA", ptr + "/fps", f"Overlay fps {fps} does not match the bundle's "
                                 f"{idx['fps']} (frames would play at the wrong speed).", fps))
            continue
        bundle = index.parent
        frames_dir = bundle / idx["frames_dir"]
        fd = _project_file(root, e.get("frames_dir")) if "frames_dir" in e else frames_dir
        if fd is None or fd != frames_dir.resolve():
            issues.append(_issue("E_REPLAY_SCHEMA", ptr + "/frames_dir", "frames_dir must be the bundle's own "
                                 "frames directory (next to its index.json).", e.get("frames_dir")))
            continue
        files, shas, missing = [], [], []
        for k, rec in enumerate(idx["frames"]):
            p = bundle / rec["file"]
            files.append(p)
            shas.append(rec.get("sha256"))
            # a frame that is a link to a file outside the project counts as missing (frames stay in-project)
            if not p.is_file() or not p.resolve().is_relative_to(root_r):
                missing.append(rec["file"])
        if missing:
            issues.append(_issue("E_REPLAY_FRAMES_MISSING", ptr + "/frames_dir",
                                 f"{len(missing)} of {len(files)} replay frames are missing.", missing[:5]))
            continue
        duration = idx["frame_count"] / idx["fps"]
        if end - start > duration + 1.0 / fps + EPS:
            issues.append(_issue("W_REPLAY_TIMING", ptr + "/end", f"The overlay window ({end - start:.3f} s) is "
                                 f"longer than the bundle ({duration:.3f} s); the last frame holds.", end))
        feeds.append({"entry": i, "screen": screen, "start": float(start), "end": float(end), "fps": fps,
                      "frame_count": idx["frame_count"], "duration": duration, "width": idx.get("width"),
                      "height": idx.get("height"), "index_path": index, "frames_dir": frames_dir,
                      "files": files, "sha256": shas,
                      "brightness": float(e["brightness"]) if "brightness" in e else None,
                      "bounce": float(e["bounce"]) if "bounce" in e else None})
    by_screen: dict = {}
    for f in feeds:
        for g in by_screen.get(f["screen"], []):
            if f["start"] < g["end"] and g["start"] < f["end"]:
                issues.append(_issue("W_REPLAY_OVERLAP", f"/overlays/replay/{f['entry']}/start", "Replay windows "
                                     f"overlap on screen {f['screen']!r}; the later-starting one shows.",
                                     [g["entry"], f["entry"]]))
        by_screen.setdefault(f["screen"], []).append(f)
    return feeds, issues


def _check_index(idx: Any) -> list[str]:
    if not isinstance(idx, Mapping):
        return ["not an object"]
    out = []
    if idx.get("schema") != SCHEMA:
        out.append(f"schema {idx.get('schema')!r}")
    if idx.get("ok") is not True:
        out.append("ok is not true")
    if idx.get("timebase") != "program_seconds":
        out.append("timebase is not program_seconds")
    if idx.get("frames_dir") != "frames" or idx.get("first_index") != 0 or idx.get("frame_pattern") != FRAME_PATTERN:
        out.append("frames_dir/first_index/frame_pattern are not 'frames'/0/'%06d.png'")
    fps, count, frames = idx.get("fps"), idx.get("frame_count"), idx.get("frames")
    if type(fps) is not int or not 1 <= fps <= 240:
        out.append("fps is not an integer in 1..240")
    if type(count) is not int or count <= 0 or not isinstance(frames, list) or len(frames) != count:
        out.append("frame_count does not match frames[]")
        return out
    for k, rec in enumerate(frames):
        if not isinstance(rec, Mapping) or rec.get("frame") != k or rec.get("file") != f"frames/{k:06d}.png":
            out.append(f"frames[{k}] is not frame {k} at frames/{k:06d}.png")
            break
        if type(fps) is int and (not _num(rec.get("time")) or abs(rec["time"] - k / fps) > 1e-6):
            out.append(f"frames[{k}].time does not match fps")
            break
    return out


def frame_at(feed: Mapping, t: float) -> int | None:
    """Bundle frame index shown at stage time ``t`` (None outside ``[start, end)``)."""
    t = float(t)
    if t < feed["start"] - EPS or t >= feed["end"] - EPS:
        return None
    k = int(math.floor((t - feed["start"]) * feed["fps"] + EPS))
    return max(0, min(k, int(feed["frame_count"]) - 1))


def active_frame(feeds: Sequence[Mapping], screen: str, t: float) -> tuple[Mapping, int] | None:
    """``(feed, frame index)`` playing on ``screen`` at ``t`` (the later-starting feed wins an overlap)."""
    best = None
    for f in feeds:
        if f["screen"] != screen:
            continue
        k = frame_at(f, t)
        if k is not None and (best is None or f["start"] >= best[0]["start"]):
            best = (f, k)
    return best


def frame_path(feed: Mapping, k: int) -> Path:
    return feed["files"][k]


def verify_frames(feed: Mapping, frames: Iterable[int]) -> list[dict]:
    """sha256 of the given bundle frames against the index: a warning per mismatching frame (rendering goes
    on: the picture may still be right, but it is not the exported one)."""
    out = []
    for k in sorted(set(int(k) for k in frames)):
        want = feed["sha256"][k]
        if not want:
            continue
        got = hashlib.sha256(Path(feed["files"][k]).read_bytes()).hexdigest()
        if got != want:
            out.append(_issue("W_REPLAY_FRAME_HASH", f"/overlays/replay/{feed['entry']}/frames_dir", "Replay frame "
                              f"{k} does not match its index sha256 (the bundle changed after export).",
                              {"frame": k, "file": Path(feed["files"][k]).name}))
    return out


def shown_frames(feeds: Sequence[Mapping], screen_frames: Iterable[tuple[str, float]]) -> dict:
    """``{feed entry: set(frame indices)}`` for ``(screen, t)`` samples (what a render actually shows)."""
    out: dict = {}
    for screen, t in screen_frames:
        hit = active_frame(feeds, screen, t)
        if hit is not None:
            out.setdefault(hit[0]["entry"], set()).add(hit[1])
    return out


def screen_emission(feed: Mapping, base: float, look: Mapping | None = None) -> float:
    """Emission strength of a screen while ``feed`` plays (the overlay's ``brightness`` wins)."""
    L = {**REPLAY_LOOK, **(look or {})}
    if feed.get("brightness") is not None:
        return float(feed["brightness"])
    return max(float(base), float(L["emission"]))


def luma(rgb: Sequence[float]) -> float:
    return 0.2126 * float(rgb[0]) + 0.7152 * float(rgb[1]) + 0.0722 * float(rgb[2])


def feed_light(mean_rgb: Sequence[float], feed: Mapping | None = None, look: Mapping | None = None) -> dict:
    """The screen's light while a frame of linear mean colour ``mean_rgb`` plays: ``{"color": [r,g,b] (peak 1),
    "gain": energy multiplier on the rig's bounce light for that screen, "luma": mean luminance}``."""
    L = {**REPLAY_LOOK, **(look or {})}
    rgb = [max(0.0, float(c)) for c in mean_rgb[:3]]
    y = luma(rgb)
    peak = max(rgb) if max(rgb) > 1e-6 else 1.0
    col = [c / peak for c in rgb]
    d = float(L["bounce_desaturate"])
    col = [c + (1.0 - c) * d for c in col]
    gain = float(feed.get("bounce")) if feed and feed.get("bounce") is not None else float(L["bounce_gain"])
    lo, hi = (float(v) for v in L["bounce_range"])
    g = gain * min(hi, max(lo, y / float(L["bounce_ref_luma"])))
    return {"color": [round(c, 4) for c in col], "gain": round(g, 4), "luma": round(y, 5)}


def smooth_means(means: Mapping[int, Sequence[float]], k: int, radius: int) -> list[float]:
    """Mean of the colours of frames ``k-radius..k+radius`` that are in ``means``."""
    rows = [means[j] for j in range(k - radius, k + radius + 1) if j in means] or [means[k]]
    return [sum(r[i] for r in rows) / len(rows) for i in range(3)]


def srgb_to_linear(v: float) -> float:
    v = min(1.0, max(0.0, float(v)))
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def mean_linear_rgb(pixels, *, stride: int = 4) -> list[float]:
    """Mean linear RGB of display-referred (sRGB, 0..1) ``pixels`` (numpy ``H x W x C``), subsampled."""
    import numpy as np
    px = np.asarray(pixels, dtype=np.float32)[::stride, ::stride, :3]
    px = np.clip(px, 0.0, 1.0)
    lin = np.where(px <= 0.04045, px / 12.92, ((px + 0.055) / 1.055) ** 2.4)
    return [float(v) for v in lin.reshape(-1, 3).mean(axis=0)]


__all__ = ["SCHEMA", "REPLAY_LOOK", "load_feeds", "frame_at", "active_frame", "frame_path", "verify_frames",
           "shown_frames", "screen_emission", "feed_light", "smooth_means", "is_frame_feed", "mean_linear_rgb",
           "srgb_to_linear", "luma"]
