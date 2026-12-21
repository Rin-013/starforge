"""Broadcast graphics package: sprites rendered once with PIL, animated by position/opacity.

Every element is laid out at a 1920x1080 reference and scaled by ``ui_scale``. Inputs are plain data
(the show's theme + event payloads); nothing here knows which show it is drawing.

Elements: replay bug, status tag (PAUSED / REPLAY 0.25x), transport bar (clock / speed), lower third,
segment title card, score card (animated bars), rankings table.

Score card payload (``score_card`` event ``data``; validated by ``starforge.replay.timeline``)::

    {"title": "...", "subtitle": "...", "dimensions": [["Label", 7], ["Other", null]],
     "scale_max": 10,                                   # per-dimension maximum (default 10)
     "bar_thresholds": [{"max": 2, "colour": "status_red"}],   # first match wins; default: 20% of scale
     "bar_colour": "gold",                              # bars above every threshold
     "total": 17, "total_max": 50, "total_label": "Overall score", "verdict": "..."}

Colours are theme keys (``gold``, ``status_red``...) or ``#RRGGBB``.

Fonts: when the theme's font file cannot be opened, PIL's built-in font is used and one warning is
logged per font path (logger ``starforge.broadcast.graphics``).

Lighting: when the theme has a ``lighting`` block, every sprite is relit by ``starforge.lighting``
(bevelled relief + metal plates from the studio rig) and metal plates get a light sweep as they enter.
    "lighting": {"preset": "broadcast_neutral", "relief": 1.0, "bevel_px": 5, "sweep": true}
"""
from __future__ import annotations

import hashlib
import logging
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from starforge.telestrator.draw import blit

DEFAULT_THEME = {
    "navy": "#101B2C", "shield": "#17283E", "gold": "#C5A56A", "white": "#F4F4F4",
    "annotation": "#FACC15", "status_red": "#C8102E", "muted": "#9AA7B8",
    "font": "C:/Windows/Fonts/bahnschrift.ttf", "font_headline": "Bold", "font_body": "SemiBold SemiCondensed",
    "short_name": "SHOW", "bug_label": "REPLAY",
}


def _ease(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return 1 - (1 - u) ** 3


def _rgba(hex_: str, a: int = 255) -> tuple[int, int, int, int]:
    return int(hex_[1:3], 16), int(hex_[3:5], 16), int(hex_[5:7], 16), a


log = logging.getLogger(__name__)
_FONT_WARNED: set[str] = set()
SCORE_SCALE_MAX = 10          # default per-dimension maximum of a score card
SCORE_LOW_FRACTION = 0.2      # default: bars at or below 20% of the scale use status_red


def _font_fallback(path: str, exc: Exception):
    if path not in _FONT_WARNED:
        _FONT_WARNED.add(path)
        log.warning("broadcast font %r could not be loaded (%s); using PIL's default bitmap font. Set theme "
                    "'font' to an installed .ttf/.otf file.", path, exc)
    return ImageFont.load_default()


@lru_cache(maxsize=64)
def _font(path: str, size: int, variation: str | None):
    try:
        f = ImageFont.truetype(path, size)
    except OSError as exc:
        return _font_fallback(path, exc)
    if variation:
        try:
            f.set_variation_by_name(variation)
        except Exception:
            pass
    return f


def _num(v) -> str:
    """10 -> '10', 10.0 -> '10', 7.5 -> '7.5'."""
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else f"{v:g}"
    return str(v)


def score_scale(data: dict) -> tuple[float, list[tuple[float, str]], str]:
    """``(scale_max, [(max_value, colour)...], bar_colour)`` for a score card payload, with defaults."""
    scale = data.get("scale_max", SCORE_SCALE_MAX)
    th = data.get("bar_thresholds")
    if th is None:
        th = [{"max": SCORE_LOW_FRACTION * scale, "colour": "status_red"}]
    pairs = [(float(t["max"]), t.get("colour", t.get("color"))) for t in th]
    return float(scale), pairs, data.get("bar_colour", data.get("bar_color", "gold"))


def fmt_clock(seconds: float) -> str:
    seconds = max(0.0, seconds)
    m = int(seconds // 60)
    return f"{m:02d}:{seconds - 60 * m:05.2f}"


class Graphics:
    def __init__(self, theme: dict | None = None, ui_scale: float = 1.0):
        self.t = {**DEFAULT_THEME, **(theme or {})}
        self.s = ui_scale
        self._cache: dict = {}
        self.lighting = self.t.get("lighting") or None
        self._lit: dict = {}
        self._lights = None

    def lit(self, spr: np.ndarray, local: float | None = None) -> np.ndarray:
        """Studio-lit version of a sprite (cached by content); ``local`` = seconds since the graphic entered."""
        cfg = self.lighting
        if not cfg or spr is None:
            return spr
        from starforge import lighting as L
        if self._lights is None:
            self._lights = L.LightSet.from_preset(cfg.get("preset", "broadcast_neutral"),
                                                  exposure=float(cfg.get("exposure", 1.0)))
        key = hashlib.blake2b(spr.tobytes(), digest_size=16, person=bytes(f"{spr.shape}", "ascii")[:16]).digest()
        hit = self._lit.get(key)
        if hit is None:
            hit = L.light_sprite(spr, lights=self._lights, bevel_px=float(cfg.get("bevel_px", 5)) * self.s,
                                 depth_px=float(cfg.get("depth_px", 2.5)) * self.s,
                                 relief=float(cfg.get("relief", 1.0)), return_mask=True)
            if len(self._lit) > 512:
                self._lit.clear()
            self._lit[key] = hit
        out, plate = hit
        if local is not None and cfg.get("sweep", True):
            delay, dur = float(cfg.get("sweep_delay", 0.25)), float(cfg.get("sweep_duration", 0.9))
            u = (local - delay) / dur
            if 0.0 <= u <= 1.0:
                out = L.apply_shine(out, plate, -0.25 + 1.5 * u, float(cfg.get("sweep_angle", 25)),
                                    float(cfg.get("sweep_width", 0.12)), float(cfg.get("sweep_strength", 0.9)))
        return out

    # -- helpers --------------------------------------------------------------------------------
    def px(self, v: float) -> int:
        return max(1, int(round(v * self.s)))

    def colour(self, c: str) -> str:
        """A theme key or a literal #RRGGBB."""
        return c if isinstance(c, str) and c.startswith("#") else self.t[c]

    def font(self, size: float, role: str = "headline"):
        var = self.t["font_headline"] if role == "headline" else self.t["font_body"] if role == "body" else role
        return _font(self.t["font"], self.px(size), var)

    def _memo(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    @staticmethod
    def _text_w(draw, text, font) -> int:
        l, _, r, _ = draw.textbbox((0, 0), text, font=font)
        return r - l

    # -- replay bug -------------------------------------------------------------------------------
    def replay_bug(self) -> np.ndarray:
        def make():
            brand, label = self.t["short_name"].upper(), self.t["bug_label"].upper()
            fb, fl = self.font(34, "headline"), self.font(34, "body")
            tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
            wb, wl = self._text_w(tmp, brand, fb), self._text_w(tmp, label, fl)
            pad, gap, bar = self.px(22), self.px(14), self.px(7)
            w, h = bar + pad + wb + gap + wl + pad, self.px(60)
            im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            d.rounded_rectangle((0, 0, w - 1, h - 1), radius=self.px(5), fill=_rgba(self.t["navy"], 238),
                                outline=_rgba(self.t["gold"], 150), width=max(1, self.px(1.5)))
            d.rectangle((0, 0, bar, h - 1), fill=_rgba(self.t["gold"]))
            cy = h / 2
            d.text((bar + pad, cy), brand, font=fb, fill=_rgba(self.t["white"]), anchor="lm")
            d.text((bar + pad + wb + gap, cy), label, font=fl, fill=_rgba(self.t["gold"]), anchor="lm")
            return np.asarray(im).copy()
        return self._memo(("bug",), make)

    # -- status tag -------------------------------------------------------------------------------
    def status_tag(self, status: str, rate: float) -> np.ndarray | None:
        if status == "paused":
            text, col = "PAUSED", self.t["status_red"]
        elif status == "replay":
            text, col = f"{_speed(rate)} REPLAY", self.t["status_red"]
        else:
            return None

        def make():
            f = self.font(32, "headline")
            tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
            icon = self.px(24)
            w = self.px(26) + icon + self.px(14) + self._text_w(tmp, text, f) + self.px(26)
            h = self.px(60)
            im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            d.rounded_rectangle((0, 0, w - 1, h - 1), radius=self.px(5), fill=_rgba(col, 240))
            x0, cy = self.px(26), h // 2
            if status == "paused":
                bw = max(2, icon // 3)
                d.rectangle((x0, cy - icon // 2, x0 + bw, cy + icon // 2), fill=_rgba(self.t["white"]))
                d.rectangle((x0 + icon - bw, cy - icon // 2, x0 + icon, cy + icon // 2), fill=_rgba(self.t["white"]))
            else:
                d.polygon([(x0, cy - icon // 2), (x0 + icon, cy), (x0, cy + icon // 2)], fill=_rgba(self.t["white"]))
            d.text((x0 + icon + self.px(14), cy), text, font=f, fill=_rgba(self.t["white"]), anchor="lm")
            return np.asarray(im).copy()
        return self._memo(("status", text), make)

    # -- transport bar ----------------------------------------------------------------------------
    def transport(self, source_time: float, duration: float, rate: float, status: str) -> np.ndarray:
        text = f"{fmt_clock(source_time)} / {fmt_clock(duration)}"
        speed = "PAUSED" if status == "paused" else f"PLAYBACK {_speed(rate)}"

        def make():
            fc, fs = self.font(30, "Bold Condensed"), self.font(26, "body")
            tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
            pad = self.px(20)
            wc = self._text_w(tmp, "00:00.00 / 00:00.00", fc)
            ws = self._text_w(tmp, "PLAYBACK 0.25×", fs)
            w, h = pad + wc + self.px(26) + ws + pad, self.px(50)
            im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            d.rounded_rectangle((0, 0, w - 1, h - 1), radius=self.px(5), fill=_rgba(self.t["navy"], 225))
            d.text((pad, h / 2), text, font=fc, fill=_rgba(self.t["white"]), anchor="lm")
            d.line((pad + wc + self.px(13), self.px(12), pad + wc + self.px(13), h - self.px(12)),
                   fill=_rgba(self.t["gold"], 180), width=max(1, self.px(2)))
            d.text((pad + wc + self.px(26), h / 2), speed, font=fs, fill=_rgba(self.t["gold"]), anchor="lm")
            return np.asarray(im).copy()
        return self._memo(("transport", text, speed), make) if len(self._cache) < 4000 else make()

    # -- lower third --------------------------------------------------------------------------------
    def lower_third(self, name: str, role: str, tag: str | None = None) -> np.ndarray:
        def make():
            fn, fr = self.font(46, "headline"), self.font(28, "body")
            tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
            tag_txt = (self.t["short_name"] if tag is None else tag).upper()
            ft = self.font(24, "headline")
            # no tag text (tag "" or an empty short name): just the gold accent bar
            wt = self._text_w(tmp, tag_txt, ft) + self.px(28) if tag_txt.strip() else self.px(12)
            body_w = max(self._text_w(tmp, name.upper(), fn), self._text_w(tmp, role.upper(), fr)) + self.px(56)
            w, h = wt + body_w, self.px(118)
            im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, wt, h - 1), fill=_rgba(self.t["gold"]))
            if tag_txt.strip():
                d.text((wt / 2, h / 2), tag_txt, font=ft, fill=_rgba(self.t["navy"]), anchor="mm")
            d.rectangle((wt, 0, w - 1, h - 1), fill=_rgba(self.t["shield"], 242))
            d.line((wt, h - self.px(3), w - 1, h - self.px(3)), fill=_rgba(self.t["gold"]), width=self.px(3))
            d.text((wt + self.px(28), self.px(40)), name.upper(), font=fn, fill=_rgba(self.t["white"]), anchor="lm")
            d.text((wt + self.px(28), self.px(86)), role.upper(), font=fr, fill=_rgba(self.t["gold"]), anchor="lm")
            return np.asarray(im).copy()
        return self._memo(("l3", name, role, tag), make)

    # -- segment title card --------------------------------------------------------------------------
    def title_card(self, title: str, subtitle: str = "") -> np.ndarray:
        def make():
            ft, fs = self.font(64, "headline"), self.font(32, "body")
            tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
            w = max(self._text_w(tmp, title.upper(), ft), self._text_w(tmp, subtitle, fs)) + self.px(110)
            h = self.px(170 if subtitle else 120)
            im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            d.rounded_rectangle((0, 0, w - 1, h - 1), radius=self.px(6), fill=_rgba(self.t["shield"], 245),
                                outline=_rgba(self.t["gold"], 170), width=max(1, self.px(2)))
            d.rectangle((0, 0, self.px(12), h - 1), fill=_rgba(self.t["gold"]))
            d.text((self.px(50), self.px(62)), title.upper(), font=ft, fill=_rgba(self.t["white"]), anchor="lm")
            if subtitle:
                d.text((self.px(50), self.px(122)), subtitle, font=fs, fill=_rgba(self.t["muted"]), anchor="lm")
            return np.asarray(im).copy()
        return self._memo(("title", title, subtitle), make)

    # -- score card ------------------------------------------------------------------------------------
    def score_card(self, data: dict, progress: float) -> np.ndarray:
        """Score card with bars that fill as ``progress`` goes 0 -> 1 (rows staggered)."""
        dims = data["dimensions"]  # list of [label, value or None]
        W, H = self.px(1480), self.px(150 + 78 * len(dims) + 130)
        scale, thresholds, bar = score_scale(data)
        base = self._memo(("score_base", data.get("title"), tuple(map(tuple, dims)), data.get("total"),
                           data.get("subtitle"), data.get("verdict"), _num(data.get("scale_max", SCORE_SCALE_MAX)),
                           data.get("total_max"), data.get("total_label")),
                          lambda: self._score_base(data, W, H))
        im = Image.fromarray(base.copy())
        d = ImageDraw.Draw(im)
        x0, x1 = self.px(440), self.px(1150)
        for i, (_label, val) in enumerate(dims):
            y = self.px(170 + 78 * i)
            u = _ease((progress - i * 0.08) / 0.6)
            if val is None or u <= 0:
                continue
            frac = max(0.0, min(1.0, float(val) / scale)) * u
            col = self.colour(next((c for lim, c in thresholds if float(val) <= lim), bar))
            if frac > 0:
                d.rounded_rectangle((x0, y - self.px(15), x0 + max(self.px(6), int((x1 - x0) * frac)), y + self.px(15)),
                                    radius=self.px(4), fill=_rgba(col))
        return np.asarray(im)

    def _score_base(self, data: dict, W: int, H: int) -> np.ndarray:
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((0, 0, W - 1, H - 1), radius=self.px(10), fill=_rgba(self.t["shield"], 248),
                            outline=_rgba(self.t["gold"], 150), width=max(1, self.px(2)))
        d.text((self.px(40), self.px(56)), data.get("title", "").upper(), font=self.font(52, "headline"),
               fill=_rgba(self.t["white"]), anchor="lm")
        if data.get("subtitle"):
            d.text((self.px(40), self.px(104)), data["subtitle"].upper(), font=self.font(24, "body"),
                   fill=_rgba(self.t["muted"]), anchor="lm")
        total = data.get("total")
        tot_txt = f"{total} / {data.get('total_max', 50)}" if total is not None else f"— / {data.get('total_max', 50)}"
        d.text((W - self.px(40), self.px(66)), tot_txt, font=self.font(92, "Bold Condensed"),
               fill=_rgba(self.t["gold"]), anchor="rm")
        d.text((W - self.px(40), self.px(124)), data.get("total_label", "OVERALL SCORE").upper(),
               font=self.font(22, "headline"), fill=_rgba(self.t["muted"]), anchor="rm")
        x0, x1 = self.px(440), self.px(1150)
        scale_txt = _num(data.get("scale_max", SCORE_SCALE_MAX))
        for i, (label, val) in enumerate(data["dimensions"]):
            y = self.px(170 + 78 * i)
            d.text((self.px(40), y), label, font=self.font(32, "body"), fill=_rgba(self.t["white"]), anchor="lm")
            d.rounded_rectangle((x0, y - self.px(15), x1, y + self.px(15)), radius=self.px(4), fill=_rgba(self.t["navy"]))
            d.text((W - self.px(60), y), "—" if val is None else f"{val}/{scale_txt}", font=self.font(32, "headline"),
                   fill=_rgba(self.t["white"]), anchor="rm")
        if data.get("verdict"):
            d.text((self.px(40), H - self.px(62)), data["verdict"], font=self.font(30, "SemiLight SemiCondensed"),
                   fill=_rgba(self.t["muted"]), anchor="lm")
        return np.asarray(im).copy()

    # -- rankings table ----------------------------------------------------------------------------------
    def rankings(self, title: str, rows: list[dict]) -> np.ndarray:
        def make():
            W, rh = self.px(1200), self.px(70)
            H = self.px(120) + rh * len(rows) + self.px(30)
            im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            d.rounded_rectangle((0, 0, W - 1, H - 1), radius=self.px(10), fill=_rgba(self.t["shield"], 248),
                                outline=_rgba(self.t["gold"], 150), width=max(1, self.px(2)))
            d.rectangle((0, 0, self.px(12), H - 1), fill=_rgba(self.t["gold"]))
            d.text((self.px(44), self.px(60)), title.upper(), font=self.font(50, "headline"), fill=_rgba(self.t["white"]), anchor="lm")
            for i, r in enumerate(rows):
                y = self.px(120) + rh * i + rh // 2
                if i % 2 == 0:
                    d.rectangle((self.px(24), y - rh // 2, W - self.px(24), y + rh // 2), fill=_rgba(self.t["navy"], 150))
                d.text((self.px(54), y), str(r.get("rank", i + 1)), font=self.font(36, "Bold Condensed"),
                       fill=_rgba(self.t["gold"]), anchor="lm")
                d.text((self.px(130), y), r.get("title", ""), font=self.font(32, "body"), fill=_rgba(self.t["white"]), anchor="lm")
                d.text((W - self.px(54), y), f"{r.get('score', '—')}/{r.get('total_max', 50)}", font=self.font(34, "headline"),
                       fill=_rgba(self.t["white"]), anchor="rm")
            return np.asarray(im).copy()
        return self._memo(("rank", title, tuple((r.get("rank"), r.get("title"), r.get("score")) for r in rows)), make)

    # -- per-frame placement ------------------------------------------------------------------------------
    DEFAULT_ANCHOR = {"lower_third": "lower_left", "title_card": "upper_left"}

    def anchor_xy(self, typ: str, anchor: str | None, w: int, h: int, W: int, H: int,
                  safe: float = 0.05) -> tuple[int, int]:
        """Top-left pixel of a ``w`` x ``h`` lower third / title card at a title-safe ``anchor``
        (``lower_left`` | ``lower_right`` | ``upper_left`` | ``upper_right``; default: the type's classic spot).
        Lower anchors sit ``70`` px (at 1080p) above the bottom safe line, upper ones ``90`` px under the top."""
        a = anchor or self.DEFAULT_ANCHOR.get(typ, "lower_left")
        mx, my = int(W * safe), int(H * safe)
        x = W - mx - w if a.endswith("right") else mx
        y = my + self.px(90) if a.startswith("upper") else H - my - h - self.px(70)
        return x, y

    def graphic_sprite(self, ev: dict, presenters: dict | None = None, local: float | None = None):
        """The (lit) sprite of a lower third or title card event, else None."""
        typ = ev.get("type")
        if typ == "lower_third":
            p = (presenters or {}).get(ev.get("presenter"), {})
            return self.lit(self.lower_third(ev.get("name") or p.get("name", ""), ev.get("role") or p.get("role", ""),
                                             ev.get("tag")), local)
        if typ == "title_card":
            return self.lit(self.title_card(ev.get("title", ""), ev.get("subtitle", "")), local)
        return None

    def draw_frame(self, frame: np.ndarray, *, playback=None, clip_duration: float = 0.0,
                   graphics=(), presenters: dict | None = None, show_bug: bool = True,
                   show_transport: bool = True, safe: float = 0.05,
                   chrome_area: tuple[float, float, float, float] | None = None) -> None:
        """Place all graphics for one output frame (in place)."""
        H, W = frame.shape[:2]
        mx, my = int(W * safe), int(H * safe)
        if playback is not None and playback.status in ("paused", "replay"):
            bug = self.lit(self.replay_bug())
            tag = self.lit(self.status_tag(playback.status, float(playback.rate)))
            tr = self.transport(float(playback.source_time), clip_duration, float(playback.rate), playback.status)                 if show_transport else None
            tr = self.lit(tr)
            if chrome_area is None:   # landscape: title-safe corners of the frame
                top, left, right, bottom = my, mx, W - mx, H - my
                tr_y = bottom - (tr.shape[0] if tr is not None else 0)
            else:                     # portrait: hug the footage band, clear of platform UI
                ax, ay, aw, ah = (int(round(v)) for v in chrome_area)
                gap = self.px(18)
                top = max(my, ay - bug.shape[0] - gap)
                left, right = ax + mx, ax + aw - mx
                tr_y = ay + ah + gap
            if show_bug:
                blit(frame, bug, left, top)
            if tag is not None:
                blit(frame, tag, right - tag.shape[1], top)
            if tr is not None:
                blit(frame, tr, left, tr_y)
        for ev, local, length in graphics:
            fade_in, fade_out = _ease(local / 0.35), _ease((length - local) / 0.3)
            a = min(fade_in, fade_out)
            typ = ev["type"]
            if typ in ("lower_third", "title_card"):
                # ev["anchor"]: the face-safe corner the compositing stage chose (default: the classic spot);
                # the graphic slides in from its own side
                spr = self.graphic_sprite(ev, presenters, local)
                x, y = self.anchor_xy(typ, ev.get("anchor"), spr.shape[1], spr.shape[0], W, H, safe)
                slide = int((1 - fade_in) * self.px(60 if typ == "lower_third" else 50))
                blit(frame, spr, x + (slide if str(ev.get("anchor") or "").endswith("right") else -slide), y, a)
            elif typ == "score_card":
                spr = self.lit(self.score_card(ev["data"], _ease(local / 1.6) if local < 1.6 else 1.0), local - 1.6)
                blit(frame, spr, (W - spr.shape[1]) // 2, (H - spr.shape[0]) // 2 + int((1 - fade_in) * self.px(40)), a)
            elif typ == "rankings":
                spr = self.lit(self.rankings(ev.get("title", "Rankings"), ev.get("rows", [])), local)
                blit(frame, spr, (W - spr.shape[1]) // 2, (H - spr.shape[0]) // 2, a)


def _speed(rate: float) -> str:
    r = float(rate)
    return {0.25: "0.25×", 0.5: "0.5×", 1.0: "1×", 2.0: "2×"}.get(r, f"{r:g}×")
