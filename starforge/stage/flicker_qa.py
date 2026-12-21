# SPDX-License-Identifier: Apache-2.0
"""Read-only temporal lighting flicker & mixed-cut-frame QA gate for Starforge Stage v2.

What it does:
  1. Reads explicit cut frames and `subjects_2d` boxes from `cameras.json` (single or chunked).
  2. Analyzes rendered Blender PNG frames directly (skipping non-Blender/fullscreen ranges).
  3. Checks every cut frame `c` for motion-blur double-exposure (`|Y_c - Y_{c+1}| > max_cut_next_diff`).
  4. Masks out moving heads/bodies/hands using `subjects_2d`, then computes static-set
     temporal oscillation (p95 and p99 on both 0..1 normalized and 0..255 scales).
  5. Exits non-zero under `--gate` when mixed cut frames > 0 or static-set p95 > limit.

Zero side effects on shared stage/render modules.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image


def _to_luma(rgb: np.ndarray) -> np.ndarray:
    arr = rgb.astype(np.float32)
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def build_static_mask(
    height: int,
    width: int,
    subjects_2d: Sequence[Mapping[str, Any]] | None,
    *,
    pad_x: float = 0.06,
    pad_top: float = 0.04,
    pad_bottom: float = 0.35,
) -> np.ndarray:
    """Return boolean mask (H, W): True = static set pixel, False = masked presenter head/body/hands."""
    mask = np.ones((height, width), dtype=bool)
    if not subjects_2d:
        return mask
    for subj in subjects_2d:
        box = subj.get("box")
        if not box or len(box) < 4:
            continue
        x0 = max(0, int(round((float(box[0]) - pad_x) * width)))
        y0 = max(0, int(round((float(box[1]) - pad_top) * height)))
        x1 = min(width, int(round((float(box[2]) + pad_x) * width)))
        y1 = min(height, int(round((float(box[3]) + pad_bottom) * height)))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = False
    return mask


def load_cameras_meta(camera_paths: Sequence[Path]) -> tuple[dict[int, dict[str, Any]], set[int]]:
    """Load one or more cameras.json files into ({frame_idx: entry}, cut_frame_set)."""
    by_frame: dict[int, dict[str, Any]] = {}
    cuts: set[int] = set()
    for p in camera_paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        entries = data if isinstance(data, list) else data.get("frames", [])
        for ent in entries:
            f = int(ent["frame"])
            by_frame[f] = ent
            if ent.get("cut") and f > 0:
                cuts.add(f)
    return by_frame, cuts


def _parse_skip_ranges(raw_ranges: Sequence[str] | None) -> set[int]:
    skipped: set[int] = set()
    for item in raw_ranges or ():
        if ":" in item:
            a, b = item.split(":", 1)
            for f in range(int(a), int(b) + 1):
                skipped.add(f)
        else:
            skipped.add(int(item))
    return skipped


def analyze_luma_frames_gated(
    frames_by_idx: Mapping[int, np.ndarray],
    *,
    fps: float = 30.0,
    cut_frames: set[int] | None = None,
    subjects_by_frame: Mapping[int, Sequence[Mapping[str, Any]]] | None = None,
    skip_frames: set[int] | None = None,
    max_cut_next_diff: float = 3.0,
    max_static_p95_norm: float = 0.06,
    p99_flag_thresh_luma: float = 8.0,
    top_k: int = 10,
) -> dict[str, Any]:
    """Run mixed-cut-frame and masked static-set flicker QA on indexed luma frames (0..255)."""
    cuts = set(cut_frames or ())
    skipped = set(skip_frames or ())
    idxs = sorted(f for f in frames_by_idx.keys() if f not in skipped)
    if not idxs:
        return {
            "frames_analyzed": 0,
            "cuts_checked": 0,
            "mixed_cut_frames": [],
            "static_p95_norm": 0.0,
            "static_p95_luma": 0.0,
            "flagged_p99_frames": 0,
            "pass": True,
        }

    # 1. Mixed-cut-frame check (motion blur straddling a hard cut mixes c-1 and c+1 into frame c)
    cut_checks: list[dict[str, Any]] = []
    mixed_cuts: list[dict[str, Any]] = []
    for c in sorted(cuts):
        if c in skipped:
            continue
        if (c - 1) in frames_by_idx and c in frames_by_idx and (c + 1) in frames_by_idx:
            y_prev = frames_by_idx[c - 1]
            y_cut = frames_by_idx[c]
            y_next = frames_by_idx[c + 1]
            prev_to_cut = float(np.abs(y_cut - y_prev).mean())
            cut_to_next = float(np.abs(y_next - y_cut).mean())
            rec = {
                "frame": c,
                "time_s": round(c / fps, 3),
                "prev_to_cut_luma": round(prev_to_cut, 3),
                "cut_to_next_luma": round(cut_to_next, 3),
                "mixed": cut_to_next > max_cut_next_diff,
            }
            cut_checks.append(rec)
            if rec["mixed"]:
                mixed_cuts.append(rec)

    # 2. Masked static-set temporal oscillation across non-cut consecutive triples (f-1, f, f+1)
    osc_p95_list: list[float] = []
    osc_p99_records: list[dict[str, Any]] = []
    noncut_triples = 0

    for f in idxs:
        if (f - 1) not in frames_by_idx or (f + 1) not in frames_by_idx:
            continue
        if (f - 1) in skipped or (f + 1) in skipped:
            continue
        # Never span a cut frame (neither f nor f+1 may be a cut; also skip f-1 == cut so cut bleed is isolated)
        if f in cuts or (f + 1) in cuts or (f - 1) in cuts:
            continue
        noncut_triples += 1
        y0 = frames_by_idx[f - 1]
        y1 = frames_by_idx[f]
        y2 = frames_by_idx[f + 1]
        h, w = y1.shape
        subj = (subjects_by_frame or {}).get(f)
        smask = build_static_mask(h, w, subj)
        if not np.any(smask):
            smask = np.ones((h, w), dtype=bool)

        d0 = y1 - y0
        d1 = y2 - y1
        rev = (d0 * d1) < 0.0
        osc = np.where(rev, np.minimum(np.abs(d0), np.abs(d1)), 0.0)
        masked_osc = osc[smask]
        p95 = float(np.percentile(masked_osc, 95.0))
        p99 = float(np.percentile(masked_osc, 99.0))
        osc_p95_list.append(p95)
        osc_p99_records.append({
            "frame": f,
            "time_s": round(f / fps, 3),
            "static_p95_luma": round(p95, 3),
            "static_p95_norm": round(p95 / 255.0, 5),
            "static_p99_luma": round(p99, 3),
            "static_p99_norm": round(p99 / 255.0, 5),
        })

    overall_p95_luma = float(np.percentile(osc_p95_list, 95.0)) if osc_p95_list else 0.0
    overall_p95_norm = overall_p95_luma / 255.0
    flagged_p99 = [r for r in osc_p99_records if r["static_p99_luma"] >= p99_flag_thresh_luma]
    hotspots = sorted(osc_p99_records, key=lambda x: x["static_p99_luma"], reverse=True)[:top_k]

    gate_pass = (len(mixed_cuts) == 0) and (overall_p95_norm <= max_static_p95_norm)
    return {
        "frames_analyzed": len(idxs),
        "fps": fps,
        "cuts_declared": len(cuts),
        "cuts_checked": len(cut_checks),
        "mixed_cut_count": len(mixed_cuts),
        "mixed_cut_frames": mixed_cuts,
        "cut_checks": cut_checks,
        "noncut_triples": noncut_triples,
        "static_p95_luma": round(overall_p95_luma, 3),
        "static_p95_norm": round(overall_p95_norm, 5),
        "flagged_p99_frames": len(flagged_p99),
        "top_static_p99_hotspots": hotspots,
        "gate": {
            "max_cut_next_diff_luma": max_cut_next_diff,
            "max_static_p95_norm": max_static_p95_norm,
            "pass": gate_pass,
        },
    }


def load_render_dir(
    render_dir: Path,
    *,
    width: int = 320,
    height: int = 180,
) -> tuple[dict[int, np.ndarray], dict[int, Sequence[Mapping[str, Any]]], set[int]]:
    """Load Blender frames/*.png and cameras.json from a single output dir or chunked parent dir."""
    chunk_dirs = sorted(p for p in render_dir.glob("chunk-*") if p.is_dir())
    dirs = chunk_dirs if chunk_dirs else [render_dir]

    cam_paths = [d / "cameras.json" for d in dirs if (d / "cameras.json").is_file()]
    by_frame_meta, cuts = load_cameras_meta(cam_paths)
    subjects_by_frame = {f: ent.get("subjects_2d") or () for f, ent in by_frame_meta.items()}

    frames_by_idx: dict[int, np.ndarray] = {}
    for d in dirs:
        fdir = d / "frames"
        if not fdir.is_dir():
            continue
        for png in sorted(fdir.glob("*.png")):
            try:
                fidx = int(png.stem)
            except ValueError:
                continue
            im = Image.open(png).convert("RGB").resize((width, height), Image.BILINEAR)
            frames_by_idx[fidx] = _to_luma(np.asarray(im))
    return frames_by_idx, subjects_by_frame, cuts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only Starforge flicker & cut motion-blur QA gate")
    parser.add_argument("--render-dir", required=True, help="Render dir containing frames/ & cameras.json (or chunk-*/ subdirs)")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=180)
    parser.add_argument("--skip-ranges", nargs="*", help="Non-Blender frame ranges to skip, e.g. 120:450")
    parser.add_argument("--max-cut-next-diff", type=float, default=3.0)
    parser.add_argument("--max-static-p95-norm", type=float, default=0.06)
    parser.add_argument("--gate", action="store_true", help="Exit non-zero if flicker/cut gate fails")
    parser.add_argument("--out", help="Optional JSON report output path")
    args = parser.parse_args(argv)

    rdir = Path(args.render_dir)
    frames_by_idx, subjects_by_frame, cuts = load_render_dir(rdir, width=args.width, height=args.height)
    skipped = _parse_skip_ranges(args.skip_ranges)
    res = analyze_luma_frames_gated(
        frames_by_idx,
        fps=args.fps,
        cut_frames=cuts,
        subjects_by_frame=subjects_by_frame,
        skip_frames=skipped,
        max_cut_next_diff=args.max_cut_next_diff,
        max_static_p95_norm=args.max_static_p95_norm,
    )
    res["schema"] = "starforge.flicker_qa/2"
    res["render_dir"] = str(rdir)
    text = json.dumps(res, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
    print(text)
    return 0 if (not args.gate or res["gate"]["pass"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
