"""Synthetic test clips with machine-readable frame numbers and a marker on a known path.

Every frame carries its index as a 16-bit barcode (top strip of 16 black/white cells) plus a
large human-readable number, and a marker whose normalized position is ``marker_pos(i, n)``.
Audio is a continuous 440 Hz tone, so audio-policy tests can look for clicks.
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

BITS = 16
STRIP = 0.12  # barcode strip height as a fraction of the frame


def marker_pos(i: int, n: int) -> tuple[float, float]:
    u = i / max(1, n - 1)
    return 0.12 + 0.76 * u, 0.58 + 0.22 * math.sin(2 * math.pi * u)


def draw_frame(i: int, n: int, w: int, h: int) -> np.ndarray:
    img = np.full((h, w, 3), (58, 66, 74), np.uint8)
    for gx in range(0, w, max(8, w // 16)):
        img[:, gx:gx + 1] = (80, 88, 96)
    for gy in range(0, h, max(8, h // 9)):
        img[gy:gy + 1, :] = (80, 88, 96)
    sh = int(h * STRIP)
    cw = w / BITS
    for b in range(BITS):
        bit = (i >> (BITS - 1 - b)) & 1
        x0, x1 = int(round(b * cw)), int(round((b + 1) * cw))
        img[0:sh, x0:x1] = 255 if bit else 0
    mx, my = marker_pos(i, n)
    cv2.circle(img, (int(mx * w), int(my * h)), max(4, w // 40), (230, 60, 50), -1, cv2.LINE_AA)
    cv2.putText(img, f"{i:04d}", (int(w * 0.04), int(h * 0.92)), cv2.FONT_HERSHEY_SIMPLEX,
                h / 180, (235, 235, 235), max(1, h // 120), cv2.LINE_AA)
    return img


def read_barcode(rgb: np.ndarray, rect: tuple[int, int, int, int] | None = None) -> int:
    """Read the frame number from the barcode inside the displayed content rect (x, y, w, h)."""
    if rect is None:
        rect = (0, 0, rgb.shape[1], rgb.shape[0])
    x, y, w, h = rect
    sh = h * STRIP
    cy = int(y + sh * 0.5)
    cw = w / BITS
    val = 0
    for b in range(BITS):
        cx = int(x + (b + 0.5) * cw)
        lum = rgb[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2].mean()
        val = (val << 1) | (1 if lum > 128 else 0)
    return val


# ----------------------------------------------------------------------------------------------
# Synthetic "match" fixture: top-down pitch, two teams, a wall, and a shot straight into it.
# All positions are analytic (normalized), so annotation placement can be verified exactly.
# ----------------------------------------------------------------------------------------------
WALL = (0.415, 0.36, 0.022, 0.28)          # x, y, w, h (normalized)
OPEN_MATE = (0.29, 0.82)


def _lerp(a, b, u):
    return a + (b - a) * u


def _smooth(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3 - 2 * u)


def pitch_positions(t: float) -> dict:
    """Normalized positions at source time t (seconds). Key events:
    1.2-1.8 pass to the shooter; 2.0-3.0 dribble; 3.15 shot; 3.48 ball hits the wall;
    3.95 rebound hits the shooter; then the ball rolls away."""
    sway = lambda k: (0.004 * math.sin(1.7 * t + k), 0.004 * math.cos(1.3 * t + 2 * k))  # noqa: E731
    shooter = (_lerp(0.235, 0.355, _smooth((t - 2.0) / 1.0)), _lerp(0.60, 0.52, _smooth((t - 2.0) / 1.0)))
    if t > 3.95:
        k = _smooth((t - 3.95) / 0.5)
        shooter = (shooter[0] - 0.012 * k, shooter[1] + 0.006 * k)
    blue = {
        "b1": (0.31 + sway(1)[0], 0.30 + sway(1)[1]),
        "shooter": shooter,
        "b3": (OPEN_MATE[0] + sway(3)[0], OPEN_MATE[1] + sway(3)[1]),
        "b4": (0.12 + sway(4)[0], 0.50 + sway(4)[1]),
        "b5": (0.20 + sway(5)[0], 0.22 + sway(5)[1]),
    }
    red = {"r1": (0.60, 0.33), "r2": (0.66, 0.62), "r3": (0.78, 0.45), "r4": (0.90, 0.50)}
    red = {k: (v[0] + sway(10 + i)[0], v[1] + sway(10 + i)[1]) for i, (k, v) in enumerate(red.items())}
    if t < 1.2:
        ball = (blue["b1"][0] + 0.012, blue["b1"][1] + 0.01)
    elif t < 1.8:
        u = _smooth((t - 1.2) / 0.6)
        ball = (_lerp(0.322, 0.245, u), _lerp(0.31, 0.585, u))
    elif t < 3.15:
        ball = (shooter[0] + 0.012, shooter[1] - 0.004)
    elif t < 3.48:
        u = (t - 3.15) / 0.33
        ball = (_lerp(0.367, WALL[0] - 0.006, u), _lerp(0.516, 0.49, u))
    elif t < 3.95:
        u = (t - 3.48) / 0.47
        ball = (_lerp(WALL[0] - 0.006, shooter[0] + 0.004, u), _lerp(0.49, shooter[1] - 0.012, u) - 0.05 * math.sin(math.pi * u))
    else:
        u = min(1.0, (t - 3.95) / 1.6)
        ball = (_lerp(shooter[0] + 0.004, 0.30, _smooth(u)), _lerp(shooter[1] - 0.012, 0.66, _smooth(u)))
    return {"blue": blue, "red": red, "ball": ball, "wall": WALL}


def _draw_pitch(t: float, w: int, h: int, fonts_hud=True) -> np.ndarray:
    img = np.empty((h, w, 3), np.uint8)
    stripes = 14
    for i in range(stripes):
        x0, x1 = int(i * w / stripes), int((i + 1) * w / stripes)
        img[:, x0:x1] = (52, 112, 66) if i % 2 else (46, 100, 59)
    line = (225, 232, 225)
    lw = max(2, h // 300)
    m = int(0.03 * w)
    cv2.rectangle(img, (m, int(0.06 * h)), (w - m, h - int(0.06 * h)), line, lw, cv2.LINE_AA)
    cv2.line(img, (w // 2, int(0.06 * h)), (w // 2, h - int(0.06 * h)), line, lw, cv2.LINE_AA)
    cv2.circle(img, (w // 2, h // 2), int(0.11 * h), line, lw, cv2.LINE_AA)
    for side in (0, 1):
        gx = m if side == 0 else w - m
        bx = int(0.09 * w)
        x0, x1 = (gx, gx + bx) if side == 0 else (gx - bx, gx)
        cv2.rectangle(img, (x0, int(0.30 * h)), (x1, int(0.70 * h)), line, lw, cv2.LINE_AA)
    p = pitch_positions(t)
    wx, wy, ww, wh = p["wall"]
    cv2.rectangle(img, (int(wx * w), int(wy * h)), (int((wx + ww) * w), int((wy + wh) * h)), (150, 150, 155), -1)
    cv2.rectangle(img, (int(wx * w), int(wy * h)), (int((wx + ww) * w), int((wy + wh) * h)), (95, 95, 100), max(1, lw // 2))
    r = int(0.022 * h)
    for team, col in (("blue", (66, 133, 235)), ("red", (220, 75, 72))):
        for k, (x, y) in p[team].items():
            c = (int(x * w), int(y * h))
            cv2.circle(img, (c[0] + 3, c[1] + 4), r, (25, 50, 30), -1, cv2.LINE_AA)
            cv2.circle(img, c, r, col, -1, cv2.LINE_AA)
            cv2.circle(img, c, r, (245, 245, 245), max(2, lw), cv2.LINE_AA)
    bx, by = p["ball"]
    cv2.circle(img, (int(bx * w) + 2, int(by * h) + 3), int(r * 0.42), (25, 50, 30), -1, cv2.LINE_AA)
    cv2.circle(img, (int(bx * w), int(by * h)), int(r * 0.42), (250, 250, 250), -1, cv2.LINE_AA)
    if fonts_hud:  # the game's own HUD (top centre) - broadcast graphics must not cover it
        hud_w, hud_h = int(0.16 * w), int(0.055 * h)
        x0, y0 = (w - hud_w) // 2, int(0.012 * h)
        cv2.rectangle(img, (x0, y0), (x0 + hud_w, y0 + hud_h), (20, 24, 28), -1)
        secs = 72 * 60 + 14 + t
        txt = f"BLU 0 - 0 RED   {int(secs // 60):02d}:{int(secs % 60):02d}"
        fs = h / 1500
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, h // 540))
        cv2.putText(img, txt, (x0 + (hud_w - tw) // 2, y0 + (hud_h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (240, 240, 240), max(1, h // 540), cv2.LINE_AA)
    return img


def make_pitch_demo(path: str | Path, *, seconds: float = 8.0, fps: int = 30, size=(1920, 1080), crf: int = 17) -> Path:
    """Encode the synthetic match (with a synthesized ambience + kick/impact audio)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    n = int(round(seconds * fps))
    sr = 48000
    with av.open(str(path), "w") as out:
        vs = out.add_stream("libx264", rate=fps)
        vs.width, vs.height, vs.pix_fmt = w, h, "yuv420p"
        vs.options = {"crf": str(crf), "g": str(fps), "preset": "medium"}
        as_ = out.add_stream("aac", rate=sr)
        as_.layout = "stereo"
        for i in range(n):
            fr = av.VideoFrame.from_ndarray(_draw_pitch(i / fps, w, h), format="rgb24")
            for pkt in vs.encode(fr):
                out.mux(pkt)
        for pkt in vs.encode():
            out.mux(pkt)
        rng = np.random.default_rng(7)
        total = int(seconds * sr)
        noise = rng.standard_normal(total).astype(np.float32)
        k = np.ones(400, np.float32) / 400
        amb = np.convolve(noise, k, mode="same") * 2.5 + noise * 0.01   # distant crowd-ish rumble
        tt = np.arange(total) / sr
        sig = amb * 0.25
        for t0, f0, amp in ((1.2, 90, 0.5), (3.15, 80, 0.8), (3.48, 160, 0.9), (3.95, 210, 0.6)):
            a = int(t0 * sr)
            seg = tt[: int(0.25 * sr)]
            hit = amp * np.sin(2 * np.pi * f0 * seg * (1 - 0.6 * seg)) * np.exp(-seg * 22)
            sig[a:a + len(hit)] += hit[: total - a].astype(np.float32)
        sig = (sig / max(1e-6, float(np.abs(sig).max())) * 0.6).astype(np.float32)
        stereo = np.stack([sig, sig])
        pos = 0
        while pos < total:
            m = min(1024, total - pos)
            af = av.AudioFrame.from_ndarray(np.ascontiguousarray(stereo[:, pos:pos + m]), format="fltp", layout="stereo")
            af.sample_rate = sr
            af.pts = pos
            for pkt in as_.encode(af):
                out.mux(pkt)
            pos += m
        for pkt in as_.encode():
            out.mux(pkt)
    return path


def make_clip(path: str | Path, *, frames: int = 180, fps: int = 30, size=(640, 360),
              vfr: bool = False, gop: int = 12, audio: bool = True, crf: int = 16) -> Path:
    """Encode a test clip. ``vfr=True`` alternates 1/fps and 2/fps frame durations."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    tb = Fraction(1, 90000)
    with av.open(str(path), "w") as out:
        vs = out.add_stream("libx264", rate=fps)
        vs.width, vs.height, vs.pix_fmt = w, h, "yuv420p"
        vs.time_base = tb
        vs.codec_context.time_base = tb
        vs.options = {"crf": str(crf), "g": str(gop), "bf": "2", "preset": "veryfast"}
        as_ = None
        if audio:
            as_ = out.add_stream("aac", rate=48000)
            as_.layout = "stereo"
        t = Fraction(0)
        times = []
        for i in range(frames):
            fr = av.VideoFrame.from_ndarray(draw_frame(i, frames, w, h), format="rgb24")
            fr.pts = int(t / tb)
            fr.time_base = tb
            times.append(t)
            for pkt in vs.encode(fr):
                out.mux(pkt)
            step = Fraction(1, fps) * (2 if (vfr and i % 2) else 1)
            t += step
        for pkt in vs.encode():
            out.mux(pkt)
        if as_ is not None:
            total = int(float(t) * 48000)
            tt = np.arange(total) / 48000.0
            tone = (0.25 * np.sin(2 * np.pi * 440 * tt)).astype(np.float32)
            stereo = np.stack([tone, tone])
            pos = 0
            while pos < total:
                n = min(1024, total - pos)
                af = av.AudioFrame.from_ndarray(np.ascontiguousarray(stereo[:, pos:pos + n]), format="fltp",
                                                layout="stereo")
                af.sample_rate = 48000
                af.pts = pos
                for pkt in as_.encode(af):
                    out.mux(pkt)
                pos += n
            for pkt in as_.encode():
                out.mux(pkt)
    return path
