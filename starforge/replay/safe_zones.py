"""Replay label safe zones: a telestrator ``label`` must not sit under the replay chrome or the clip's own HUD.

The replay renderer draws its chrome (replay bug top-left, status tag top-right, transport bar bottom-left in
the fullscreen layouts) on top of the telestrations, so a label placed in a chrome corner is covered (a
HYPOTHETICAL tag reduced to "HY"). A source clip may also burn in its own HUD (a broadcast scorebug, player
banners, a facecam): a program declares those as ``clip.hud_regions`` ``[[x0, y0, x1, y1], ...]`` in the
clip's normalized coordinates (the same space as drawing positions).

:func:`label_zone_issues` returns one problem per label that overlaps a chrome box or a HUD region; the scene
validator reports them as ``W_REPLAY_LABEL_OVERLAP``. Geometry is computed at the 1920x1080 reference (every
element scales with the frame), with the program's default (uncropped) framing.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

REF_SIZE = (1920, 1080)
SAFE = 0.05          # Graphics.draw_frame's title-safe margin


def _overlap(a: Sequence[float], b: Sequence[float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def chrome_boxes(theme: Mapping | None, *, layout: str = "monitor", size=REF_SIZE) -> dict[str, tuple]:
    """Pixel boxes of the replay chrome a label can collide with: ``bug``, ``status`` (the widest status tag)
    and, outside the monitor layout, ``transport``."""
    from starforge.broadcast.graphics import Graphics
    W, H = size
    g = Graphics(dict(theme or {}), ui_scale=min(W / REF_SIZE[0], H / REF_SIZE[1]))
    mx, my = int(W * SAFE), int(H * SAFE)
    bug = g.replay_bug()
    tags = [g.status_tag("paused", 1.0), g.status_tag("replay", 0.25)]
    tw = max(t.shape[1] for t in tags)
    th = max(t.shape[0] for t in tags)
    out = {"bug": (mx, my, mx + bug.shape[1], my + bug.shape[0]),
           "status": (W - mx - tw, my, W - mx, my + th)}
    if layout != "monitor":
        tr = g.transport(0.0, 60.0, 0.25, "replay")
        out["transport"] = (mx, H - my - tr.shape[0], mx + tr.shape[1], H - my)
    return out


def label_zone_issues(events: Sequence[Mapping], program: Mapping, theme: Mapping | None = None, *,
                      layout: str = "monitor") -> list[dict]:
    """``[{index, id, zone, overlap_px, box, zone_box}]`` for every label overlapping the chrome or a HUD region."""
    from starforge.telestrator.draw import Viewport, label_box
    W, H = REF_SIZE
    vp = Viewport((0.0, 0.0, float(W), float(H)))
    font = (theme or {}).get("font") or "C:/Windows/Fonts/bahnschrift.ttf"
    zones = {k: tuple(float(v) for v in b) for k, b in chrome_boxes(theme, layout=layout).items()}
    clip = program.get("clip") if isinstance(program.get("clip"), Mapping) else {}
    for i, r in enumerate(clip.get("hud_regions") or []):
        if isinstance(r, (list, tuple)) and len(r) == 4 and all(isinstance(v, (int, float)) for v in r):
            x0, y0 = vp.to_px(r[0], r[1])
            x1, y1 = vp.to_px(r[2], r[3])
            zones[f"clip HUD region {i} {list(r)}"] = (x0, y0, x1, y1)
    out = []
    for k, e in enumerate(events):
        if not isinstance(e, Mapping) or e.get("type") != "label" or not isinstance(e.get("text"), str):
            continue
        pos = e.get("position")
        if not (isinstance(pos, (list, tuple)) and len(pos) == 2):
            continue
        try:
            box = label_box(e, vp, font_path=font)
        except Exception:   # an unreadable label is validate_events' problem
            continue
        for name, zb in zones.items():
            ov = _overlap(box, zb)
            if ov > 0:
                out.append({"index": k, "id": e.get("id"), "zone": name, "overlap_px": round(ov, 1),
                            "box": [round(v / (W if j % 2 == 0 else H), 4) for j, v in enumerate(box)],
                            "zone_box": [round(v / (W if j % 2 == 0 else H), 4) for j, v in enumerate(zb)]})
    return out


def show_theme(show: Any) -> dict:
    """The replay theme of a show config (branding < theme, plus its short name for the bug)."""
    from starforge.render import _show_config
    cfg = _show_config(show) if isinstance(show, str) else {}
    if not cfg:
        return {}
    return {**(cfg.get("branding") or {}), **(cfg.get("theme") or {}),
            "short_name": str(cfg.get("short_name") or "")}


__all__ = ["chrome_boxes", "label_zone_issues", "show_theme", "REF_SIZE"]
