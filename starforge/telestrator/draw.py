"""Telestrator rasterizer.

Coordinates are normalized to the *source* frame (origin top-left, x right, y down). A ``Viewport``
maps them through the active crop and the letterboxed content rectangle, so the same annotation
data lands on the same object in a 16:9 episode, a 9:16 Short, or a studio monitor feed.

Strokes reveal along their arc length as ``reveal`` goes 0 -> 1, and they are drawn with a soft
glow and drop shadow so they read on busy gameplay. Widths are specified at a 1080p reference.
"""
from __future__ import annotations

import hashlib
import math
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SHIFT = 4
ONE = 1 << SHIFT


class Viewport:
    """Maps normalized source coords -> output pixels through crop + content rect."""

    def __init__(self, content_rect: tuple[float, float, float, float],
                 crop: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)):
        self.rx, self.ry, self.rw, self.rh = (float(v) for v in content_rect)
        self.cx, self.cy, self.cw, self.ch = (float(v) for v in crop)

    def to_px(self, u: float, v: float) -> tuple[float, float]:
        return (self.rx + (u - self.cx) / self.cw * self.rw,
                self.ry + (v - self.cy) / self.ch * self.rh)

    def len_x(self, du: float) -> float:
        return du / self.cw * self.rw

    def len_y(self, dv: float) -> float:
        return dv / self.ch * self.rh

    def clip_rect(self) -> tuple[int, int, int, int]:
        return int(math.floor(self.rx)), int(math.floor(self.ry)), int(math.ceil(self.rw)), int(math.ceil(self.rh))


def fit_rect(src_w: float, src_h: float, area: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Letterbox/pillarbox a src aspect into area (x, y, w, h); returns the content rect."""
    ax, ay, aw, ah = area
    s = min(aw / src_w, ah / src_h)
    w, h = src_w * s, src_h * s
    return ax + (aw - w) / 2, ay + (ah - h) / 2, w, h


# -- geometry --------------------------------------------------------------------------------
def _seed(eid: str) -> float:
    return int(hashlib.md5(eid.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _ellipse(cx, cy, rx, ry, eid) -> np.ndarray:
    ph = _seed(eid) * 2 * math.pi
    a0 = -math.pi * 0.62               # start near 10 o'clock, sweep clockwise
    span = 2 * math.pi * 1.08          # slight overshoot, like a real hand-drawn telestration
    n = 180
    th = a0 + span * np.linspace(0, 1, n)
    wob = 1 + 0.018 * np.sin(3 * th + ph) + 0.012 * np.linspace(0, 1, n)
    return np.stack([cx + rx * wob * np.cos(th), cy + ry * wob * np.sin(th)], axis=1)


def _quad(p0, p1, p2, n=64) -> np.ndarray:
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def _catmull(points: np.ndarray, per=24) -> np.ndarray:
    if len(points) == 2:
        return np.linspace(points[0], points[1], per)
    p = np.vstack([points[0], points, points[-1]])
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        t = np.linspace(0, 1, per, endpoint=False)[:, None]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(points[-1][None, :])
    return np.vstack(out)


def _chaikin(points: np.ndarray, rounds=2) -> np.ndarray:
    for _ in range(rounds):
        if len(points) < 3:
            return points
        q = 0.75 * points[:-1] + 0.25 * points[1:]
        r = 0.25 * points[:-1] + 0.75 * points[1:]
        mid = np.empty((len(q) * 2, 2))
        mid[0::2], mid[1::2] = q, r
        points = np.vstack([points[0], mid, points[-1]])
    return points


def partial(poly: np.ndarray, frac: float) -> np.ndarray:
    """Prefix of a polyline covering ``frac`` of its arc length (interpolated end point)."""
    if frac >= 1 or len(poly) < 2:
        return poly
    if frac <= 0:
        return poly[:1]
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    target = cum[-1] * frac
    k = int(np.searchsorted(cum, target, side="right"))
    k = max(1, min(k, len(poly) - 1))
    u = (target - cum[k - 1]) / max(seg[k - 1], 1e-9)
    end = poly[k - 1] + (poly[k] - poly[k - 1]) * u
    return np.vstack([poly[:k], end])


def _dashes(poly: np.ndarray, dash: float, gap: float) -> list[np.ndarray]:
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    out, pos = [], 0.0
    while pos < cum[-1]:
        a, b = pos, min(pos + dash, cum[-1])
        idx = (cum >= a) & (cum <= b)
        pa = np.array([np.interp(a, cum, poly[:, 0]), np.interp(a, cum, poly[:, 1])])
        pb = np.array([np.interp(b, cum, poly[:, 0]), np.interp(b, cum, poly[:, 1])])
        out.append(np.vstack([pa, poly[idx], pb]))
        pos += dash + gap
    return out


def _arrow_head(tip: np.ndarray, prev: np.ndarray, size: float, scale: float = 1.0) -> list[np.ndarray]:
    d = tip - prev
    n = np.linalg.norm(d)
    if n < 1e-6:
        return []
    d /= n
    out = []
    for sgn in (1, -1):
        ang = math.radians(28) * sgn
        rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        out.append(np.vstack([tip - (rot @ d) * size * scale, tip]))
    return out


def shape_strokes(d: dict, reveal: float, vp: Viewport, scale: float) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Return (stroke polylines in px, optional filled polygon) for drawing ``d`` at ``reveal``."""
    typ = d["type"]
    w = float(d.get("width", 6)) * scale
    head = max(18 * scale, 3.6 * w)
    strokes: list[np.ndarray] = []
    fill = None
    P = lambda p: np.array(vp.to_px(*p), dtype=np.float64)  # noqa: E731
    if typ == "circle":
        r = d["radius"]
        rx, ry = (r, r) if not isinstance(r, (list, tuple)) else r
        c = P(d["center"])
        poly = _ellipse(c[0], c[1], vp.len_x(rx), vp.len_y(ry), d["id"])
        strokes.append(partial(poly, reveal))
    elif typ == "arrow":
        a, b = P(d["from"]), P(d["to"])
        poly = _quad(a, P(d["via"]), b) if "via" in d else np.linspace(a, b, 48)
        body = partial(poly, min(1.0, reveal / 0.88))
        strokes.append(body)
        if reveal > 0.88 and len(poly) > 2:
            grow = min(1.0, (reveal - 0.88) / 0.12)
            strokes += _arrow_head(poly[-1], poly[-4], head, grow)
    elif typ == "trajectory":
        pts = np.array([P(p) for p in d["points"]])
        poly = _catmull(pts)
        body = partial(poly, min(1.0, reveal / 0.9))
        if d.get("dashed", True):
            strokes += _dashes(body, dash=4.2 * w, gap=2.6 * w)
        else:
            strokes.append(body)
        if d.get("head", True) and reveal > 0.9:
            strokes += _arrow_head(poly[-1], poly[-6], head, min(1.0, (reveal - 0.9) / 0.1))
    elif typ == "freehand":
        poly = _chaikin(np.array([P(p) for p in d["points"]]))
        strokes.append(partial(poly, reveal))
    elif typ == "cross":
        c = P(d["center"])
        s = float(d.get("size", 0.04))
        sx, sy = vp.len_x(s), vp.len_y(s)
        l1 = np.array([[c[0] - sx, c[1] - sy], [c[0] + sx, c[1] + sy]])
        l2 = np.array([[c[0] + sx, c[1] - sy], [c[0] - sx, c[1] + sy]])
        strokes.append(partial(np.linspace(l1[0], l1[1], 16), min(1.0, reveal * 2)))
        if reveal > 0.5:
            strokes.append(partial(np.linspace(l2[0], l2[1], 16), (reveal - 0.5) * 2))
    elif typ == "highlight":
        x, y, ww, hh = d["rect"]
        p0, p1 = P((x, y)), P((x + ww, y + hh))
        box = np.array([p0, [p1[0], p0[1]], p1, [p0[0], p1[1]], p0])
        dense = np.vstack([np.linspace(box[i], box[i + 1], 24) for i in range(4)])
        strokes.append(partial(dense, reveal))
        fill = box[:4]
    return strokes, fill


# -- raster -----------------------------------------------------------------------------------
def _hex(c: str) -> np.ndarray:
    return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], np.float32)


@lru_cache(maxsize=256)
def _label_sprite(text: str, px: int, fg: str, bg: str, accent: str, font_path: str) -> np.ndarray:
    try:
        font = ImageFont.truetype(font_path, px)
        try:
            font.set_variation_by_name("Bold Condensed")
        except Exception:
            pass
    except OSError:
        font = ImageFont.load_default()
    l, t, r, b = font.getbbox(text)
    pad_x, pad_y = int(px * 0.45), int(px * 0.28)
    w, h = r - l + 2 * pad_x + int(px * 0.18), b - t + 2 * pad_y
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    dr.rounded_rectangle((0, 0, w - 1, h - 1), radius=int(px * 0.18), fill=bg)
    dr.rectangle((0, 0, int(px * 0.18), h - 1), fill=accent)
    dr.text((pad_x + int(px * 0.18) - l, pad_y - t), text, font=font, fill=fg)
    return np.asarray(img).copy()


def label_anchor_dx(d, width: float) -> float:
    """Pixels from a label's ``position`` x to its plate's left edge: ``align`` left (default) / center / right."""
    return {"center": width / 2.0, "right": float(width)}.get(d.get("align", "left"), 0.0)


def label_box(d, vp, *, scale: float = 1.0, font_path: str = "C:/Windows/Fonts/bahnschrift.ttf"):
    """The pixel box ``(x0, y0, x1, y1)`` a ``label`` drawing occupies once fully revealed (plate included)."""
    px = int(round(float(d.get("size", 30)) * scale))
    spr = _label_sprite(d["text"], px, "#101B2C", d.get("color", "#FACC15"), "#101B2C", font_path)
    x, y = vp.to_px(*d["position"])
    x -= label_anchor_dx(d, spr.shape[1])
    y0 = y - spr.shape[0] / 2
    return (float(x), float(y0), float(x + spr.shape[1]), float(y0 + spr.shape[0]))


def blit(frame: np.ndarray, sprite: np.ndarray, x: int, y: int, opacity: float = 1.0):
    """Alpha-composite an RGBA sprite onto an RGB uint8 frame in place (clipped)."""
    H, W = frame.shape[:2]
    h, w = sprite.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0 or opacity <= 0:
        return
    s = sprite[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)
    a = (s[..., 3:4] / 255.0) * opacity
    region = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (region * (1 - a) + s[..., :3] * a + 0.5).astype(np.uint8)


def render_drawings(frame: np.ndarray, drawings, vp: Viewport, *, scale: float = 1.0,
                    theme: dict | None = None, clip_to_content: bool = True) -> None:
    """Draw visible telestrations onto ``frame`` (RGB uint8, modified in place).

    ``drawings`` is the output of ``Timeline.drawings(t)``: (event, reveal, opacity) tuples.
    """
    if not drawings:
        return
    theme = theme or {}
    H, W = frame.shape[:2]
    groups: dict[tuple[str, float], list] = {}
    labels = []
    fills = []
    for d, reveal, opacity in drawings:
        if d["type"] == "label":
            labels.append((d, reveal, opacity))
            continue
        strokes, fill = shape_strokes(d, reveal, vp, scale)
        w = max(1, int(round(float(d.get("width", 6)) * scale)))
        key = (d.get("color", "#FACC15"), round(opacity, 3))
        groups.setdefault(key, []).append((strokes, w))
        if fill is not None:
            fills.append((fill, d.get("color", "#FACC15"), 0.16 * reveal * opacity))
    sigma = max(1.5, 3.2 * scale)
    # work only inside the bounding box of everything drawn (+ glow/shadow margin): same pixels, far less work
    pts = [p for items in groups.values() for strokes, _ in items for p in strokes if len(p)] + [f for f, _, _ in fills]
    if pts:
        allp = np.vstack(pts)
        maxw = max([w for items in groups.values() for _, w in items] + [1])
        m = int(maxw + 7 * sigma * 2.2 + 8 * scale + 4)
        x0, y0 = max(0, int(allp[:, 0].min()) - m), max(0, int(allp[:, 1].min()) - m)
        x1, y1 = min(W, int(allp[:, 0].max()) + m + 1), min(H, int(allp[:, 1].max()) + m + 1)
    if pts and x1 > x0 and y1 > y0:
        off = np.array([x0, y0], np.float64)
        rh, rw = y1 - y0, x1 - x0
        clip = np.zeros((rh, rw), np.float32)
        if clip_to_content:
            cx, cy, cw, ch = vp.clip_rect()
            clip[max(0, cy - y0):max(0, cy + ch - y0), max(0, cx - x0):max(0, cx + cw - x0)] = 1
        else:
            clip[:] = 1
        out = frame[y0:y1, x0:x1].astype(np.float32)
        for poly, color, alpha in fills:
            mk = np.zeros((rh, rw), np.uint8)
            cv2.fillPoly(mk, [np.round((poly - off) * ONE).astype(np.int32)], 255, cv2.LINE_AA, SHIFT)
            a = (mk.astype(np.float32) / 255 * alpha * clip)[..., None]
            out = out * (1 - a) + _hex(color) * a
        for (color, opacity), items in groups.items():
            core = np.zeros((rh, rw), np.uint8)
            for strokes, w in items:
                for poly in strokes:
                    if len(poly) < 2:
                        continue
                    cv2.polylines(core, [np.round((poly - off) * ONE).astype(np.int32)], False, 255, w,
                                  cv2.LINE_AA, SHIFT)
            if not core.any():
                continue
            coref = core.astype(np.float32) / 255
            glow = cv2.GaussianBlur(coref, (0, 0), sigma * 2.2)
            shifted = np.zeros_like(coref)
            dy, dx = int(3 * scale), int(2 * scale)
            shifted[dy:, dx:] = coref[: rh - dy or None, : rw - dx or None]
            shadow = cv2.GaussianBlur(shifted, (0, 0), sigma)
            a_sh = (np.clip(shadow * 0.55, 0, 1) * opacity * clip)[..., None]
            out = out * (1 - a_sh)
            col = _hex(color)
            a_gl = (np.clip(glow * 0.45, 0, 1) * opacity * clip)[..., None]
            out = out * (1 - a_gl) + col * a_gl
            a_core = (coref * opacity * clip)[..., None]
            out = out * (1 - a_core) + np.minimum(255, col * 1.04 + 6) * a_core
        frame[y0:y1, x0:x1] = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    for d, reveal, opacity in labels:
        px = int(round(float(d.get("size", 30)) * scale))
        spr = _label_sprite(d["text"], px, theme.get("label_fg", "#101B2C"), d.get("color", "#FACC15"),
                            theme.get("label_accent", "#101B2C"), theme.get("font", "C:/Windows/Fonts/bahnschrift.ttf"))
        x, y = vp.to_px(*d["position"])
        x -= label_anchor_dx(d, spr.shape[1])
        slide = (1 - min(1.0, reveal)) * 14 * scale
        blit(frame, spr, int(x - slide), int(y - spr.shape[0] / 2), opacity * min(1.0, reveal * 1.4))
