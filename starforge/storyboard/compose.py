"""Storyboard pages (pure; Pillow + numpy): panel overlays, schematic panels, pages and the PDF.

* :func:`overlay_panel` draws the planning marks onto one panel: title-safe guides, the panel tag, the camera
  move arrow (truck / pan / crane straight arrows, push-in converging corners, pull-out diverging corners, arc
  curve), the broadcast graphics as labelled dashed boxes where the compositor will put them, and a replay
  insert badge.
* :func:`schematic_panel` draws a panel without Blender: the set's screens, a desk edge and every presenter as
  a projected figure through the planned CamSpec (``starforge.storyboard.camera.project``).
* :func:`compose_pages` lays the panels out 3 x 2 per 1920x1080 page with a caption under each panel (shot,
  timecode, shot type and subjects, move, speaker: "line excerpt", gestures, graphics, replay), after a shot
  list page; :func:`write_pdf` binds the pages into one PDF.

Fonts are Windows system fonts when present (Segoe UI, Consolas), else Pillow's built-in font.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont

PAGE = (1920, 1080)
PAPER = (246, 243, 236)
PANEL_PAPER = (238, 236, 230)
INK = (28, 28, 30)
MUTED = (110, 110, 116)
RULE = (196, 192, 184)
CAMERA = (214, 72, 15)          # camera move arrows / labels
GRAPHIC = (28, 110, 196)        # broadcast graphic boxes
REPLAY = (112, 72, 232)         # replay insert badge
CARD_DIM = (16, 27, 44, 170)    # full-frame card: studio picture dimmed toward navy (compositor FULL_FRAME_DIM)
SAFE = (150, 150, 150)
FONT_DIRS = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"]
FONTS = {"regular": ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"),
         "bold": ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"),
         "mono": ("consola.ttf", "cour.ttf", "DejaVuSansMono.ttf"),
         "monobold": ("consolab.ttf", "courbd.ttf", "DejaVuSansMono-Bold.ttf")}


@lru_cache(maxsize=64)
def font(size: int, kind: str = "regular"):
    for name in FONTS.get(kind, FONTS["regular"]):
        for d in FONT_DIRS:
            p = d / name
            if p.is_file():
                try:
                    return ImageFont.truetype(str(p), size)
                except OSError:
                    continue
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size)
    except TypeError:                 # Pillow < 10.1
        return ImageFont.load_default()


def _tw(d: ImageDraw.ImageDraw, text: str, f) -> int:
    l, _, r, _ = d.textbbox((0, 0), text, font=f)
    return r - l


def _fit(d: ImageDraw.ImageDraw, text: str, f, width: int) -> str:
    if _tw(d, text, f) <= width:
        return text
    while text and _tw(d, text + "\u2026", f) > width:
        text = text[:-1]
    return text.rstrip() + "\u2026"


def _wrap(d: ImageDraw.ImageDraw, text: str, f, width: int, max_lines: int) -> list[str]:
    words, lines, cur = str(text).split(), [], ""
    for w in words:
        nxt = (cur + " " + w).strip()
        if _tw(d, nxt, f) <= width:
            cur = nxt
            continue
        if cur:
            lines.append(cur)
        cur = w
        if len(lines) == max_lines:
            break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    used = " ".join(lines).split()
    if len(used) < len(words) and lines:
        lines[-1] = _fit(d, lines[-1] + " \u2026", f, width)
    return [_fit(d, ln, f, width) for ln in lines[:max_lines]]


def _dashed_rect(d: ImageDraw.ImageDraw, box, color, width: int = 2, dash: int = 10, gap: int = 6) -> None:
    x0, y0, x1, y1 = box
    for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        length = math.hypot(bx - ax, by - ay)
        if length < 1:
            continue
        ux, uy = (bx - ax) / length, (by - ay) / length
        s = 0.0
        while s < length:
            e = min(length, s + dash)
            d.line((ax + ux * s, ay + uy * s, ax + ux * e, ay + uy * e), fill=color, width=width)
            s = e + gap


def _arrow(d: ImageDraw.ImageDraw, p0, p1, color, width: int, head: int) -> None:
    d.line((*p0, *p1), fill=color, width=width)
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    a1, a2 = ang + math.radians(150), ang - math.radians(150)
    d.polygon([p1, (p1[0] + head * math.cos(a1), p1[1] + head * math.sin(a1)),
               (p1[0] + head * math.cos(a2), p1[1] + head * math.sin(a2))], fill=color)


def _label_box(d: ImageDraw.ImageDraw, xy, text: str, f, fg, bg, pad: int = 4, anchor: str = "lt") -> tuple:
    w = _tw(d, text, f)
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    h = b - t
    x, y = xy
    if anchor[0] == "r":
        x -= w + 2 * pad
    elif anchor[0] == "m":
        x -= (w + 2 * pad) // 2
    if anchor[1] == "b":
        y -= h + 2 * pad
    d.rectangle((x, y, x + w + 2 * pad, y + h + 2 * pad), fill=bg)
    d.text((x + pad, y + pad - t), text, font=f, fill=fg)
    return x, y, x + w + 2 * pad, y + h + 2 * pad


# ------------------------------------------------------------------------------------------ panel overlay
def draw_move(d: ImageDraw.ImageDraw, size: tuple[int, int], move: Mapping, *, role: str = "start") -> None:
    """The camera move marks for a panel (``move`` = the shot's ``move`` record)."""
    W, H = size
    arrow = move.get("arrow") or {}
    style = arrow.get("style", "none")
    lw, head = max(3, W // 160), max(14, W // 40)
    if style == "straight" and role != "end":
        dx, dy = float(arrow.get("dx", 0)), float(arrow.get("dy", 0))
        cx, cy = W * 0.5, H * 0.5
        L = (W if dx else H) * 0.22
        p0 = (cx - dx * L, cy - dy * L)
        p1 = (cx + dx * L, cy + dy * L)
        _arrow(d, p0, p1, CAMERA, lw + 2, head + 4)
    elif style in ("push", "pull") and role != "end":
        inner = (W * 0.3, H * 0.3, W * 0.7, H * 0.7)
        outer = (W * 0.1, H * 0.1, W * 0.9, H * 0.9)
        corners = [((outer[0], outer[1]), (inner[0], inner[1])), ((outer[2], outer[1]), (inner[2], inner[1])),
                   ((outer[2], outer[3]), (inner[2], inner[3])), ((outer[0], outer[3]), (inner[0], inner[3]))]
        for a, b in corners:
            _arrow(d, a if style == "push" else b, b if style == "push" else a, CAMERA, lw, head)
        if style == "push":
            _dashed_rect(d, tuple(int(v) for v in inner), CAMERA, width=max(2, lw - 1))
    elif style == "curve" and role != "end":
        sgn = 1 if float(arrow.get("dx", 1)) >= 0 else -1
        bx = (W * 0.22, H * 0.55, W * 0.78, H * 0.95)
        start, end = (200, 340) if sgn > 0 else (340, 200)
        d.arc(bx, min(start, end), max(start, end), fill=CAMERA, width=lw + 1)
        ang = math.radians(end)
        cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
        rx, ry = (bx[2] - bx[0]) / 2, (bx[3] - bx[1]) / 2
        p1 = (cx + rx * math.cos(ang), cy + ry * math.sin(ang))
        tang = (-rx * math.sin(ang) * sgn, ry * math.cos(ang) * sgn)
        n = math.hypot(*tang) or 1
        p0 = (p1[0] - tang[0] / n * 6, p1[1] - tang[1] / n * 6)
        _arrow(d, p0, p1, CAMERA, lw, head)
    f = font(max(12, W // 40), "bold")
    if move.get("moving") or move.get("kind") not in (None, "static", "float"):
        txt = f"{move.get('label', '')}" + ("  (END)" if role == "end" else "  (START)" if role == "start" else "")
        _label_box(d, (W - 8, H - 8), txt, f, (255, 255, 255), CAMERA, anchor="rb")


def overlay_panel(img: Image.Image, shot: Mapping, panel: Mapping, *, safe: bool = True,
                  schematic: bool = False, tag: bool = True) -> Image.Image:
    """A copy of ``img`` with the shot's planning overlays for ``panel`` (see module doc)."""
    im = img.convert("RGB").copy()
    W, H = im.size
    d = ImageDraw.Draw(im, "RGBA")
    if safe:
        for frac, col in ((0.05, SAFE + (110,)), (0.1, SAFE + (70,))):
            _dashed_rect(d, (int(W * frac), int(H * frac), int(W * (1 - frac)), int(H * (1 - frac))), col,
                         width=1, dash=4, gap=6)
    on = [g for g in shot.get("graphics") or [] if g["start"] <= panel["time"] + 1e-6 < g["end"]]
    if any(g.get("full_frame") for g in on):
        # a full-frame card (score card, rankings) replaces the studio picture: the compositor dims the frame
        # to the theme navy behind it, so the panel shows that, with the card's footprint
        d.rectangle((0, 0, W, H), fill=CARD_DIM)
    if any(r.get("kind") == "insert" for r in shot.get("replay") or []):
        f = font(max(14, W // 26), "bold")
        _label_box(d, (W // 2, H // 2 - max(14, W // 26)), "REPLAY FEED ON SCREEN", f, (255, 255, 255),
                   REPLAY + (215,), pad=8, anchor="mt")
    hit = {h_ for x in panel.get("graphics_over_face") or [] for h_ in x.get("heads") or []}
    if any(not g.get("full_frame") for g in on):
        # head boxes (face-safe check): dotted grey when clear, solid red when a graphic covers one
        for b in panel.get("heads") or []:
            bx = b["box"]
            r = (int(bx[0] * W), int(bx[1] * H), int(bx[2] * W), int(bx[3] * H))
            if b.get("id") in hit:
                d.rectangle(r, outline=(220, 30, 30), width=max(2, W // 260))
            else:
                _dashed_rect(d, r, (90, 90, 96, 170), width=1, dash=3, gap=4)
    if hit:
        _label_box(d, (W // 2, H - 6), "GRAPHIC OVER FACE", font(max(12, W // 40), "bold"), (255, 255, 255),
                   (220, 30, 30), anchor="mb")
    for g in on:
        x, y, w, h = g["rect"]
        box = (int(x * W), int(y * H), int((x + w) * W), int((y + h) * H))
        d.rectangle(box, fill=GRAPHIC + (150,) if g.get("full_frame") else GRAPHIC + (40,))
        _dashed_rect(d, box, GRAPHIC, width=max(2, W // 320))
        _label_box(d, (box[0] + 3, box[1] + 3), _fit(d, g.get("label") or g["type"], font(max(11, W // 52), "bold"),
                                                       max(int(W * 0.3), box[2] - box[0] - 14)),
                   font(max(11, W // 52), "bold"), (255, 255, 255), GRAPHIC, pad=3)
    draw_move(d, (W, H), shot.get("move") or {}, role=panel.get("role", "key"))
    if tag:
        _label_box(d, (6, 6), f"{panel['id']}  {panel.get('role', 'key').upper()}", font(max(12, W // 40), "monobold"),
                   (255, 255, 255), INK + (220,))
    kind = replay_badge(shot)
    if kind:
        _label_box(d, (W - 6, 6), kind, font(max(12, W // 40), "bold"), (255, 255, 255), REPLAY, anchor="rt")
    if schematic:
        _label_box(d, (6, H - 6), "SCHEMATIC (not rendered)", font(max(10, W // 56)), MUTED, (255, 255, 255, 200),
                   anchor="lb")
    return im


SINGLES = {"cu_single", "mcu_single", "med_single", "ecu_reaction", "ots"}


def replay_text(r: Mapping, short: bool = False) -> str:
    """Caption / shot-list words for one replay entry of a shot."""
    if r.get("kind") == "insert":
        return "replay insert" if short else "REPLAY INSERT"
    if r.get("kind") == "broll":
        return "b-roll" if short else "B-ROLL"
    where = {"monitor": "wall", "fullscreen": "fullscreen"}.get(str(r.get("layout") or ""), "")
    if short:
        return f"{where} replay".strip()
    name = r.get("program") if isinstance(r.get("program"), str) else ""
    return " ".join(x for x in (f"{where.upper()} REPLAY" if where else "REPLAY", name) if x)


def replay_badge(shot: Mapping) -> str | None:
    """The panel's top-right badge: a replay insert always; a wall (monitor) program only on shots that show
    the wall (not singles); a fullscreen program is cut in by the edit (caption only)."""
    rs = shot.get("replay") or []
    if any(r.get("kind") == "insert" for r in rs):
        return "REPLAY INSERT"
    if any(r.get("kind") == "program" and r.get("layout") == "monitor" for r in rs) and             str(shot.get("shot_type")) not in SINGLES:
        return "REPLAY ON WALL"
    return None


# ------------------------------------------------------------------------------------------ schematic panel
def schematic_panel(size: tuple[int, int], spec: Mapping | None, subjects: Mapping, anchors: Mapping | None,
                    *, aspect: float | None = None, highlight: Iterable[str] = ()) -> Image.Image:
    """A line drawing of the set and presenters seen through ``spec`` (no Blender)."""
    from .camera import to_frame
    W, H = size
    im = Image.new("RGB", (W, H), PANEL_PAPER)
    d = ImageDraw.Draw(im)
    if not spec:
        d.text((W // 2, H // 2), "no camera", font=font(max(14, W // 30)), fill=MUTED, anchor="mm")
        return im
    aspect = aspect or W / H
    hl = {str(h) for h in highlight}

    def px(p):
        fx, fy, z = to_frame(spec, p, aspect)
        return (fx * W, fy * H, z)

    # floor horizon: the far floor edge along the line of marks
    marks = (anchors or {}).get("marks") or {}
    if marks:
        xs = [float(m["position"][0]) for m in marks.values()]
        ys = [float(m["position"][1]) for m in marks.values()]
        y_back = min(ys) - 2.5
        pts = [px([x, y_back, 0.0]) for x in (min(xs) - 6, max(xs) + 6)]
        if all(p[2] > 0.05 for p in pts):
            d.line((pts[0][0], pts[0][1], pts[1][0], pts[1][1]), fill=RULE, width=2)
    for name, s in ((anchors or {}).get("screens") or {}).items():
        c, (w, h), n = s["center"], s["size"], s["normal"]
        rx, ry = -float(n[1]), float(n[0])           # horizontal axis of the screen plane
        nn = math.hypot(rx, ry) or 1.0
        rx, ry = rx / nn, ry / nn
        cs = [[c[0] + sx * rx * w / 2, c[1] + sx * ry * w / 2, c[2] + sy * h / 2] for sx, sy in
              ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        q = [px(p) for p in cs]
        if all(p[2] > 0.05 for p in q):
            d.polygon([(p[0], p[1]) for p in q], fill=(222, 222, 226), outline=MUTED)
            cx, cy = sum(p[0] for p in q) / 4, sum(p[1] for p in q) / 4
            if 0 <= cx <= W and 0 <= cy <= H:
                d.text((cx, cy), name.upper(), font=font(max(10, W // 60)), fill=MUTED, anchor="mm")
    # presenters, far to near
    order = sorted(((k, s) for k, s in subjects.items() if "eye" in s), key=lambda kv: -px(kv[1]["eye"])[2])
    for aid, s in order:
        eye, top, chin, hip = (px(s[k]) for k in ("eye", "head_top", "chin", "hip"))
        if min(eye[2], hip[2]) <= 0.05:
            continue
        col = CAMERA if aid in hl else INK
        r = max(3.0, abs(top[1] - chin[1]) * 0.55)
        hc = ((top[0] + chin[0]) / 2, (top[1] + chin[1]) / 2)
        foot = px([s["hip"][0], s["hip"][1], 0.0])
        sw = float(s.get("shoulder_width") or 0.5)
        sh_z = float(s["chin"][2]) - 0.08
        fx = [s["chin"][0], s["chin"][1], sh_z]
        a = math.radians(float(s.get("facing_deg") or 0.0))
        rx, ry = math.cos(a), math.sin(a)
        ls, rs = px([fx[0] - rx * sw / 2, fx[1] - ry * sw / 2, sh_z]), px([fx[0] + rx * sw / 2, fx[1] + ry * sw / 2, sh_z])
        body = [(ls[0], ls[1]), (rs[0], rs[1]), (hip[0] + (rs[0] - ls[0]) * 0.35, hip[1]),
                (hip[0] - (rs[0] - ls[0]) * 0.35, hip[1])]
        d.polygon(body, fill=(205, 205, 210) if aid not in hl else (240, 210, 195), outline=col)
        d.line((hip[0], hip[1], foot[0], foot[1]), fill=col, width=max(2, W // 200))
        d.ellipse((hc[0] - r, hc[1] - r, hc[0] + r, hc[1] + r), fill=(225, 225, 230) if aid not in hl else
                  (245, 220, 205), outline=col, width=max(2, W // 260))
        d.text((hc[0], hc[1] - r - 4), aid.upper(), font=font(max(11, W // 48), "bold"), fill=col, anchor="mb")
    # the desk last: it stands in front of the presenters
    desk = (anchors or {}).get("desk")
    if desk and marks:
        xs = [float(m["position"][0]) for m in marks.values()]
        arc = desk.get("arc") or {}
        top = float(desk["top_z"])

        def front_y(x: float) -> float:
            if arc.get("center") and arc.get("radius_front"):
                cx, cy, r = float(arc["center"][0]), float(arc["center"][1]), float(arc["radius_front"])
                return cy - math.sqrt(max(0.0, r * r - (x - cx) ** 2))
            return float(desk["front_y"])
        xs_edge = [min(xs) - 0.9 + (max(xs) - min(xs) + 1.8) * k / 24 for k in range(25)]
        tops = [px([x, front_y(x), top]) for x in xs_edge]
        lows = [px([x, front_y(x), 0.0]) for x in xs_edge]
        keep = [(a, b) for a, b in zip(tops, lows) if a[2] > 0.05 and b[2] > 0.05]
        if len(keep) > 1:
            front = [(a[0], a[1]) for a, _ in keep]
            base = [(b[0], b[1]) for _, b in keep]
            d.polygon(front + base[::-1], fill=(214, 210, 200))
            d.line(front, fill=INK, width=max(2, W // 240))
    return im


# ------------------------------------------------------------------------------------------ pages
def _caption(shot: Mapping, panel: Mapping) -> list[tuple[str, str, tuple]]:
    """``[(kind, text, colour)]`` caption lines for one panel."""
    subj = ", ".join(shot.get("subjects") or [])
    st = str(shot.get("shot_type") or "").replace("_", " ").upper()
    out = [("head", f"{panel['id']}  {panel.get('tc', shot.get('tc_in'))}  {st}" + (f"  \u2014 {subj}" if subj else ""),
            INK)]
    mv = shot.get("move") or {}
    role = panel.get("role", "key")
    cam = f"CAM {mv.get('label', '?')}" + (f" ({role})" if role in ("start", "end") else "")
    gest = ", ".join(f"{g['gesture']} ({g['actor']})" for g in (shot.get("gestures") or [])[:3])
    if len(shot.get("gestures") or []) > 3:
        gest += f" +{len(shot['gestures']) - 3}"
    out.append(("cam", cam + (f"   GESTURE {gest}" if gest else ""), CAMERA))
    ln = next((x for x in shot.get("lines") or [] if x["start"] <= panel["time"] < x["end"]), None)
    ln = ln or next(iter(shot.get("lines") or []), None)
    if ln:
        out.append(("line", f"{ln['speaker'].upper()}: \u201c{ln['excerpt']}\u201d", INK))
    extra = []
    for g in shot.get("graphics") or []:
        extra.append(f"GFX {g.get('label') or g['type']} @{g['start']:.1f}s")
    for r in shot.get("replay") or []:
        # a wall program is only worth a caption where the wall is in shot (the badge says so)
        if r.get("kind") == "program" and r.get("layout") == "monitor" and not replay_badge(shot):
            continue
        extra.append(replay_text(r))
    if extra:
        out.append(("extra", "   ".join(extra), GRAPHIC))
    return out


def _header(d: ImageDraw.ImageDraw, table: Mapping, page: int, pages: int, subtitle: str) -> None:
    W, _ = PAGE
    d.rectangle((0, 0, W, 84), fill=INK)
    d.text((40, 16), "STORYBOARD", font=font(30, "bold"), fill=(255, 255, 255))
    title = table.get("title") or table.get("scene_id") or ""
    d.text((290, 20), _fit(d, str(title), font(26), 980), font=font(26), fill=(230, 230, 230))
    meta = (f"scene {table.get('scene_id')}  rev {table.get('scene_rev')}  \u00b7  {table.get('duration', 0):.1f} s  "
            f"\u00b7  {table.get('counts', {}).get('shots', 0)} shots  \u00b7  camera: {table.get('camera_source')}")
    d.text((40, 56), _fit(d, meta, font(18), 1300), font=font(18), fill=(190, 190, 196))
    d.text((W - 40, 20), f"PAGE {page}/{pages}", font=font(24, "bold"), fill=(255, 255, 255), anchor="ra")
    d.text((W - 40, 56), subtitle, font=font(18), fill=(190, 190, 196), anchor="ra")


SHOTLIST_TOP = 154               # first row baseline area (below the column heads)
SHOTLIST_BOTTOM = PAGE[1] - 60   # above the footer note
ROW_H, MIN_ROW_H = 40, 32


def _shotlist_chunks(shots: list, rows_per_page: int | None) -> tuple[list[list], int]:
    """Balanced pages of shot rows and the row height: as many rows as fit at >= MIN_ROW_H, split evenly."""
    cap = rows_per_page or (SHOTLIST_BOTTOM - SHOTLIST_TOP) // MIN_ROW_H
    n = max(1, math.ceil(len(shots) / cap))
    per = max(1, math.ceil(len(shots) / n))
    row_h = max(MIN_ROW_H, min(ROW_H, (SHOTLIST_BOTTOM - SHOTLIST_TOP) // per))
    return [shots[i:i + per] for i in range(0, max(1, len(shots)), per)] or [[]], row_h


def shotlist_pages(table: Mapping, *, rows_per_page: int | None = None, ends: list | None = None) -> list[Image.Image]:
    """The shot list: one row per shot (number, timecode, duration, type, subjects, move, speakers, extras).
    ``ends`` (optional list) receives each page's last used y (pixels) so panels can fill the rest."""
    shots = list(table.get("shots") or [])
    chunks, row_h = _shotlist_chunks(shots, rows_per_page)
    out = []
    cols = [("#", 40), ("TC IN", 110), ("DUR", 250), ("SHOT", 340), ("SUBJECTS", 560), ("CAMERA", 860),
            ("SPEAKING", 1080), ("GESTURES", 1320), ("GFX / REPLAY", 1600)]
    for ci, chunk in enumerate(chunks):
        im = Image.new("RGB", PAGE, PAPER)
        d = ImageDraw.Draw(im)
        out.append(im)
        y = 120
        for name, x in cols:
            d.text((x, y), name, font=font(18, "bold"), fill=MUTED)
        y += 34
        d.line((40, y - 6, PAGE[0] - 40, y - 6), fill=RULE, width=2)
        for s in chunk:
            f = font(19)
            gest = ", ".join(sorted({g["gesture"] for g in s.get("gestures") or []}))
            extra = ", ".join([str(g["type"]) for g in s.get("graphics") or []]
                              + [replay_text(r, short=True) for r in s.get("replay") or []])
            vals = [s["id"], s.get("tc_in", ""), f"{s['duration']:.2f}s",
                    str(s["shot_type"]).replace("_", " "), ", ".join(s.get("subjects") or []),
                    (s.get("move") or {}).get("label", ""), ", ".join(s.get("speakers") or []), gest, extra]
            widths = [cols[k + 1][1] - cols[k][1] - 14 if k + 1 < len(cols) else PAGE[0] - 40 - cols[k][1]
                      for k in range(len(cols))]
            for (name, x), v, w in zip(cols, vals, widths):
                col = CAMERA if name == "CAMERA" and (s.get("move") or {}).get("moving") else INK
                d.text((x, y), _fit(d, str(v), f, w), font=f, fill=col)
            y += row_h
            d.line((40, y - 8, PAGE[0] - 40, y - 8), fill=(225, 221, 213), width=1)
        if ends is not None:
            ends.append(y)
        d.text((40, PAGE[1] - 44), "Shot list from the compiled plan: camera moves read from the stage camera planner "
               "(re-measured on the storyboard render when present); graphics boxes measured from the broadcast "
               "compositor.", font=font(16), fill=MUTED)
        _ = ci
    return out


def compose_pages(table: Mapping, panel_images: Mapping[str, Image.Image], *, cols: int = 3, rows: int = 2,
                  shotlist: bool = True) -> list[Image.Image]:
    """Shot list page(s) then panel pages (``cols`` x ``rows`` panels each, 1920x1080, captioned).
    ``panel_images``: ``{panel_id: overlaid panel image}``."""
    cells = [(s, p) for s in table.get("shots") or [] for p in s.get("panels") or []]
    per = cols * rows
    ends: list = []
    lists = shotlist_pages(table, ends=ends) if shotlist else []
    W, H = PAGE
    mx, top, bottom, gx, gy = 40, 104, 30, 30, 26
    cw = (W - 2 * mx - (cols - 1) * gx) // cols
    ph = int(round(cw * 9 / 16))
    ch = (H - top - bottom - (rows - 1) * gy) // rows
    # a short shot list leaves room on its (last) page: fill it with whole rows of panels, so a short scene
    # does not end on a near-empty page
    host_rows, host_y = 0, None
    if lists and ends:
        host_y = ends[-1] + 14
        host_rows = max(0, min(rows, (SHOTLIST_BOTTOM - host_y + gy) // (ch + gy)))
    hosted = min(len(cells), host_rows * cols)
    npages = math.ceil((len(cells) - hosted) / per) if len(cells) > hosted else 0
    if not lists and npages == 0:
        npages = 1
    total = len(lists) + npages
    for i, im in enumerate(lists):
        _header(ImageDraw.Draw(im), table, i + 1, total,
                "SHOT LIST + PANELS" if hosted and i == len(lists) - 1 else "SHOT LIST")
    # (page image, y of the first panel row, cells) for every page that carries panels
    slots = []
    if hosted:
        slots.append((lists[-1], host_y, cells[:hosted], False))
    for pi in range(npages):
        im = Image.new("RGB", PAGE, PAPER)
        _header(ImageDraw.Draw(im), table, len(lists) + pi + 1, total, "PANELS")
        slots.append((im, top, cells[hosted + pi * per:hosted + (pi + 1) * per], True))
    out = list(lists)
    for im, y_top, chunk, new_page in slots:
        d = ImageDraw.Draw(im)
        for k, (shot, panel) in enumerate(chunk):
            r, c = divmod(k, cols)
            x, y = mx + c * (cw + gx), y_top + r * (ch + gy)
            src = panel_images.get(panel["id"])
            if src is not None:
                im.paste(src.convert("RGB").resize((cw, ph), Image.LANCZOS), (x, y))
            else:
                d.rectangle((x, y, x + cw, y + ph), fill=PANEL_PAPER)
                d.text((x + cw // 2, y + ph // 2), "no panel", font=font(20), fill=MUTED, anchor="mm")
            d.rectangle((x - 1, y - 1, x + cw, y + ph), outline=INK, width=2)
            cy = y + ph + 8
            dur = f"{shot['duration']:.2f} s"
            for kind, text, colr in _caption(shot, panel):
                if kind == "head":
                    f = font(19, "bold")
                    d.text((x + cw, cy), dur, font=font(17, "mono"), fill=MUTED, anchor="ra")
                    d.text((x, cy), _fit(d, text, f, cw - _tw(d, dur, font(17, "mono")) - 12), font=f, fill=colr)
                    cy += 27
                elif kind == "line":
                    f = font(17)
                    for ln in _wrap(d, text, f, cw, 2):
                        d.text((x, cy), ln, font=f, fill=colr)
                        cy += 22
                else:
                    f = font(16, "bold" if kind == "cam" else "regular")
                    d.text((x, cy), _fit(d, text, f, cw), font=f, fill=colr)
                    cy += 22
        if new_page:
            out.append(im)
    return out


def write_pdf(pages: Sequence[Image.Image], path: Path, *, title: str | None = None) -> Path:
    """All pages in one PDF (Pillow), 150 dpi."""
    if not pages:
        raise ValueError("no pages")
    first, rest = pages[0].convert("RGB"), [p.convert("RGB") for p in pages[1:]]
    kw = {"save_all": True, "append_images": rest, "resolution": 150.0}
    if title:
        kw["title"] = title
    first.save(str(path), "PDF", **kw)
    return path


__all__ = ["overlay_panel", "schematic_panel", "compose_pages", "shotlist_pages", "write_pdf", "draw_move", "font",
           "replay_text", "replay_badge", "PAGE"]
