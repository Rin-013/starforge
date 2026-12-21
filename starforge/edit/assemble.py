"""Frame-accurate episode assembler driven by a JSON rundown.

    python -m starforge.edit.assemble rundown.json out.mp4 [--workers N] [--crf 18] [--preset medium]

The program timeline is integer frames at the rundown's fps. Items (media clips and stills) are laid
end to end; transitions never change the program length:

  * ``cut``   hard cut (also the default between adjacent items with no transition listed)
  * ``dip``   the last N/2 frames of A fade to a colour, the first N/2 frames of B fade from it
  * ``sting`` an overlay (RGBA PNG directory, video with alpha, or opaque video) whose frame
              ``cut_frame`` lands on B's first frame; sting audio is mixed on top. Sting frames
              that fall outside the program are clipped and reported.

Media frames are picked by nearest source PTS (``starforge.replay.clip.Clip``; ties go to the
earlier frame) and never from outside ``[in, out)``, so VFR sources and sources at another frame
rate are retimed by source time. Frames are decoded with the source's own YUV matrix and range
(BT.709/601 tags; untagged HD is BT.709), its display-matrix rotation and its sample aspect ratio.
Sizes that do not match are letterboxed (fit, centred) on the background colour, never stretched;
alpha is scaled premultiplied (no dark fringes). Video stings are retimed by their own PTS too.

Audio is placed sample-accurately at each item's first frame, every place where an item's audio
starts or stops gets an equal-power fade of ``fade_ms``, then the mix is normalised: integrated
loudness and true peak are measured with FFmpeg's ``ebur128`` filter, a gain is applied, and a
look-ahead limiter enforces the true-peak ceiling (iterated). The mix is encoded to AAC first and
the *encoded* true peak is checked (and the limiter tightened) before the video pass muxes it with
``-c:a copy``. Targets that cannot be met are listed in ``report["loudness_warnings"]``. Frames are
streamed to FFmpeg as raw rgb24 over stdin; the episode is never held in memory as video.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import soundfile as sf

from starforge.replay.clip import Clip, ClipError, sha256_file
from starforge.replay.timeline import ValidationError

SCHEMA_VERSION = 1
HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
ITEM_TYPES = {"media", "still"}
TRANSITION_TYPES = {"cut", "dip", "sting"}
DEFAULTS = {"width": 1920, "height": 1080, "fps": 30, "background": "#101B2C"}
AUDIO_DEFAULTS = {"rate": 48000, "target_lufs": -16.0, "true_peak_db": -1.0, "fade_ms": 6.0}
LIMITER_MARGIN_DB = 0.5     # first limiter threshold sits this far under the true-peak ceiling
LIMITER_LOOKAHEAD_MS = 5.0  # attack: gain ramps down over 2x this before a peak
LIMITER_HOLD_MS = 25.0      # release: gain stays down this long after a peak (> one 40 Hz cycle)
NORMALIZE_PASSES = 8
MAX_GAIN_STEP_DB = 12.0
LOUDNESS_STEP_TOL = 0.3     # stop refining once the mix is this close to target
SATURATION_SLOPE = 0.25     # LU gained per dB of gain below which the limiter is eating the gain
LOUDNESS_TOLERANCE_LU = 1.0  # warn when the output misses the target by more than this
TRUE_PEAK_TOLERANCE_DB = 0.05
AAC_PASSES = 5

__all__ = ["assemble", "validate_rundown", "check_rundown", "measure_loudness", "ValidationError", "SCHEMA_VERSION"]


# ----------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------
def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _F(x) -> Fraction:
    """Exact Fraction from a JSON number (decimal repr, so 1.5 -> 3/2 and 0.1 -> 1/10)."""
    if isinstance(x, Fraction):
        return x
    return Fraction(repr(x)) if isinstance(x, float) else Fraction(x)


def _round_half_up(x: Fraction) -> int:
    return math.floor(x + Fraction(1, 2))


def _hex_rgb(h: str) -> tuple[int, int, int]:
    return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)


def _fps_fraction(fps) -> Fraction:
    f = _F(fps)
    return f if f.denominator == 1 else f.limit_denominator(1001)


def find_studio_root(start: Path) -> Path | None:
    """First of ``start`` and its parents that contains ``shows/registry.json``."""
    start = Path(start).resolve()
    for p in (start, *start.parents):
        if (p / "shows" / "registry.json").is_file():
            return p
    return None


def _resolve(p: str, base_dir: Path, studio_root: Path) -> Path:
    q = Path(p)
    if q.is_absolute():
        return q
    for root in (base_dir, studio_root):
        cand = (root / q)
        if cand.exists():
            return cand.resolve()
    return (base_dir / q).resolve()


def _png_frames(d: Path) -> list[Path]:
    return sorted((p for p in d.iterdir() if p.is_file() and p.suffix.lower() == ".png"), key=lambda p: p.name)


def _sha256_any(p: Path) -> str:
    if p.is_dir():  # PNG sequence: hash of (name, sha256) pairs, stable across machines
        h = hashlib.sha256()
        for f in _png_frames(p):
            h.update(f.name.encode("utf-8") + b"\0" + sha256_file(f).encode("ascii") + b"\n")
        return h.hexdigest()
    return sha256_file(p)


# ----------------------------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------------------------
def validate_rundown(d: dict, *, base_dir: str | Path | None = None, check_files: bool = True) -> dict:
    """Validate a raw rundown. Returns a normalised copy (defaults filled, paths resolved).

    Every problem found is collected and raised together as ``ValidationError(problems)``.
    """
    problems: list[str] = []
    if not isinstance(d, dict):
        raise ValidationError(["rundown must be a JSON object"])
    base = Path(base_dir).resolve() if base_dir is not None else Path.cwd().resolve()
    studio = find_studio_root(base) or base
    out: dict = {"schema_version": SCHEMA_VERSION, "base_dir": str(base), "studio_root": str(studio)}

    if d.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"schema_version must be {SCHEMA_VERSION}, got {d.get('schema_version')!r}")
    for key in ("width", "height"):
        v = d.get(key, DEFAULTS[key])
        if not (isinstance(v, int) and not isinstance(v, bool)) or not 16 <= v <= 8192 or v % 2:
            problems.append(f"{key} must be an even integer in [16, 8192], got {v!r}")
        out[key] = v
    fps = d.get("fps", DEFAULTS["fps"])
    if not _num(fps) or not 1 <= fps <= 240:
        problems.append(f"fps must be a number in [1, 240], got {fps!r}")
        fps = 30
    out["fps"] = fps
    bg = d.get("background", DEFAULTS["background"])
    if not isinstance(bg, str) or not HEX.match(bg):
        problems.append(f"background must be #RRGGBB, got {bg!r}")
        bg = DEFAULTS["background"]
    out["background"] = bg

    a = d.get("audio", {}) or {}
    if not isinstance(a, dict):
        problems.append("audio must be an object")
        a = {}
    audio = {**AUDIO_DEFAULTS, **a}
    if not (isinstance(audio["rate"], int) and not isinstance(audio["rate"], bool)) or not 8000 <= audio["rate"] <= 192000:
        problems.append(f"audio.rate must be an integer in [8000, 192000], got {audio['rate']!r}")
    for key, lo, hi in (("target_lufs", -70, -5), ("true_peak_db", -20, 0), ("fade_ms", 0, 1000)):
        if not _num(audio[key]) or not lo <= audio[key] <= hi:
            problems.append(f"audio.{key} must be a number in [{lo}, {hi}], got {audio[key]!r}")
    out["audio"] = audio

    items_raw = d.get("items")
    items: list[dict] = []
    ids: dict[str, int] = {}
    if not isinstance(items_raw, list) or not items_raw:
        problems.append("items must be a non-empty list")
        items_raw = []
    for i, raw in enumerate(items_raw):
        where = f"items[{i}]"
        if not isinstance(raw, dict):
            problems.append(f"{where}: not an object")
            continue
        it = dict(raw)
        iid = it.get("id")
        where = f"items[{i}] ({iid})"
        if not isinstance(iid, str) or not iid:
            problems.append(f"{where}: missing string id")
        elif iid in ids:
            problems.append(f"{where}: duplicate id")
        else:
            ids[iid] = i
        typ = it.get("type")
        if typ not in ITEM_TYPES:
            problems.append(f"{where}: unknown type {typ!r} (expected one of {sorted(ITEM_TYPES)})")
        p = it.get("path")
        if not isinstance(p, str) or not p:
            problems.append(f"{where}: missing path")
        else:
            rp = _resolve(p, base, studio)
            it["path"] = str(rp)
            if check_files and not rp.is_file():
                problems.append(f"{where}: file not found: {p}")
        ch = it.get("chapter")
        if ch is not None and (not isinstance(ch, str) or not ch.strip()):
            problems.append(f"{where}: chapter must be a non-empty string or null")
        it["chapter"] = ch.strip() if isinstance(ch, str) else None
        g = it.get("gain_db", 0)
        if not _num(g) or not -60 <= g <= 24:
            problems.append(f"{where}: gain_db must be a number in [-60, 24], got {g!r}")
        it["gain_db"] = g
        if typ == "media":
            t_in = it.get("in", 0)
            if t_in is None:
                t_in = 0
            t_out = it.get("out")
            if not _num(t_in) or t_in < 0:
                problems.append(f"{where}: in must be a number >= 0, got {t_in!r}")
            if t_out is not None and not _num(t_out):
                problems.append(f"{where}: out must be a number or null, got {t_out!r}")
            elif t_out is not None and _num(t_in) and t_out <= t_in:
                problems.append(f"{where}: out ({t_out}) must be after in ({t_in})")
            it["in"], it["out"] = t_in, t_out
            for k in ("duration", "audio"):
                if it.get(k) is not None:
                    problems.append(f"{where}: '{k}' is only valid on still items")
        elif typ == "still":
            dur = it.get("duration")
            if not _num(dur) or not 0 < dur <= 36000:
                problems.append(f"{where}: still duration must be a number in (0, 36000], got {dur!r}")
            au = it.get("audio")
            if au is not None:
                if not isinstance(au, str) or not au:
                    problems.append(f"{where}: audio must be a path or null")
                else:
                    ra = _resolve(au, base, studio)
                    it["audio"] = str(ra)
                    if check_files and not ra.is_file():
                        problems.append(f"{where}: audio file not found: {au}")
            for k in ("in", "out"):
                if it.get(k) is not None:
                    problems.append(f"{where}: '{k}' is only valid on media items")
        items.append(it)
    out["items"] = items

    trs_raw = d.get("transitions", []) or []
    transitions: list[dict] = []
    seen_pairs: set[tuple] = set()
    if not isinstance(trs_raw, list):
        problems.append("transitions must be a list")
        trs_raw = []
    for i, raw in enumerate(trs_raw):
        where = f"transitions[{i}]"
        if not isinstance(raw, dict):
            problems.append(f"{where}: not an object")
            continue
        t = dict(raw)
        btw = t.get("between")
        typ = t.get("type")
        if not (isinstance(btw, list) and len(btw) == 2 and all(isinstance(x, str) for x in btw)):
            problems.append(f"{where}: between must be [id_a, id_b]")
        else:
            where = f"transitions[{i}] ({btw[0]}->{btw[1]})"
            missing = [x for x in btw if x not in ids]
            if missing:
                problems.append(f"{where}: unknown item id(s) {missing}")
            elif ids[btw[1]] != ids[btw[0]] + 1:
                problems.append(f"{where}: items must be adjacent and in rundown order")
            if tuple(btw) in seen_pairs:
                problems.append(f"{where}: more than one transition for this boundary")
            seen_pairs.add(tuple(btw))
        if typ not in TRANSITION_TYPES:
            problems.append(f"{where}: unknown type {typ!r} (expected one of {sorted(TRANSITION_TYPES)})")
        elif typ == "dip":
            n = t.get("frames")
            if not (isinstance(n, int) and not isinstance(n, bool)) or not 2 <= n <= 600:
                problems.append(f"{where}: dip frames must be an integer in [2, 600], got {n!r}")
            col = t.get("color", bg)
            if not isinstance(col, str) or not HEX.match(col):
                problems.append(f"{where}: color must be #RRGGBB, got {col!r}")
            t["color"] = col
        elif typ == "sting":
            v = t.get("video")
            if not isinstance(v, str) or not v:
                problems.append(f"{where}: sting needs a video (PNG directory or video file)")
            else:
                rv = _resolve(v, base, studio)
                t["video"] = str(rv)
                if check_files:
                    if rv.is_dir():
                        if not _png_frames(rv):
                            problems.append(f"{where}: sting directory has no PNG frames: {v}")
                    elif not rv.is_file():
                        problems.append(f"{where}: sting video not found: {v}")
            au = t.get("audio")
            if au is not None:
                if not isinstance(au, str) or not au:
                    problems.append(f"{where}: sting audio must be a path or null")
                else:
                    ra = _resolve(au, base, studio)
                    t["audio"] = str(ra)
                    if check_files and not ra.is_file():
                        problems.append(f"{where}: sting audio not found: {au}")
            cf = t.get("cut_frame", 0)
            if not (isinstance(cf, int) and not isinstance(cf, bool)) or cf < 0:
                problems.append(f"{where}: cut_frame must be an integer >= 0, got {cf!r}")
            t["cut_frame"] = cf
            g = t.get("gain_db", 0)
            if not _num(g) or not -60 <= g <= 24:
                problems.append(f"{where}: gain_db must be a number in [-60, 24], got {g!r}")
            t["gain_db"] = g
        transitions.append(t)
    out["transitions"] = transitions
    if problems:
        raise ValidationError(problems)
    return out


# ----------------------------------------------------------------------------------------------
# sources
# ----------------------------------------------------------------------------------------------
def _fit(w: int, h: int, W: int, H: int) -> tuple[int, int, int, int]:
    s = min(W / w, H / h)
    nw, nh = max(1, min(W, int(round(w * s)))), max(1, min(H, int(round(h * s))))
    return (W - nw) // 2, (H - nh) // 2, nw, nh


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    if img.shape[1] == w and img.shape[0] == h:
        return img
    interp = cv2.INTER_AREA if w < img.shape[1] else cv2.INTER_CUBIC
    return cv2.resize(img, (w, h), interpolation=interp)


def _to8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint16:
        return (img >> 8).astype(np.uint8)
    return img.astype(np.uint8, copy=False)


def _read_image_rgba(path: Path) -> np.ndarray:
    """RGB or RGBA uint8 from any image cv2 can read (unicode-safe on Windows)."""
    data = np.fromfile(str(path), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ClipError(f"cannot read image {path}")
    img = _to8(img)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _over(dst: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
    """Alpha-composite ``rgba`` onto ``dst`` in place at (x, y) (straight alpha)."""
    h, w = rgba.shape[:2]
    roi = dst[y:y + h, x:x + w]
    a = rgba[..., 3:4].astype(np.uint16)
    if not a.any():
        return
    roi[:] = ((rgba[..., :3].astype(np.uint16) * a + roi.astype(np.uint16) * (255 - a) + 127) // 255).astype(np.uint8)


def _over_fit(dst: np.ndarray, rgba: np.ndarray, x: int, y: int, w: int, h: int) -> None:
    """Composite straight-alpha ``rgba`` onto ``dst`` at (x, y), scaled to ``w`` x ``h``.

    Scaling is done on premultiplied colour, so fully transparent pixels (whatever RGB they carry,
    usually black) cannot bleed into antialiased edges as a dark halo."""
    if rgba.shape[0] == h and rgba.shape[1] == w:
        _over(dst, np.ascontiguousarray(rgba), x, y)
        return
    a = rgba[..., 3:4].astype(np.float32)
    if not a.any():
        return
    prem = np.concatenate([rgba[..., :3].astype(np.float32) * (a / 255.0), a], axis=2)
    r = _resize(prem, w, h)
    alpha = np.clip(r[..., 3:4], 0.0, 255.0)
    rgb = np.clip(r[..., :3], 0.0, alpha)  # premultiplied colour can never exceed its alpha
    roi = dst[y:y + h, x:x + w]
    roi[:] = np.clip(rgb + roi.astype(np.float32) * (1.0 - alpha / 255.0) + 0.5, 0, 255).astype(np.uint8)


# AVColorSpace -> swscale coefficient set (SWS_CS_*). Unspecified sources follow the usual player
# convention: BT.709 for HD (height >= 720), BT.601 below.
_SWS_MATRIX = {1: 1, 4: 4, 5: 5, 6: 5, 7: 7, 9: 9, 10: 9}


def _frame_to_array(fr, fmt: str) -> np.ndarray:
    """RGB(A) uint8 from a decoded video frame, honouring its YUV matrix and range tags.

    ``VideoFrame.to_ndarray`` converts every YUV frame with swscale's default BT.601 matrix, which
    shifts the colours of BT.709 material (HD cameras, screen captures, our own output). PyAV only
    applies colourspace details when source and destination differ, so both are always passed."""
    f = fr.format
    if f.is_rgb or f.has_palette or f.name.startswith(("gray", "ya")):
        return fr.to_ndarray(format=fmt)
    m = _SWS_MATRIX.get(int(fr.colorspace or 2))
    if m is None:
        m = 1 if fr.height >= 720 else 5
    full = int(fr.color_range or 0) == 2 or f.name.startswith("yuvj")
    return fr.reformat(format=fmt, src_colorspace=m, dst_colorspace=(5 if m != 5 else 1),
                       src_color_range="JPEG" if full else "MPEG", dst_color_range="JPEG").to_ndarray()


class _Clip(Clip):
    """``Clip`` with display-correct frames: BT.709/601 per the source's tags (see
    ``_frame_to_array``), display-matrix rotation applied, optional RGBA output. ``display_size``
    is the upright size with the sample aspect ratio applied (what a player shows)."""

    def __init__(self, path, *, rgba: bool = False):
        super().__init__(path)
        self._fmt = "rgba" if rgba else "rgb24"
        rot = 0.0
        try:
            with av.open(str(self.path)) as c:
                for fr in c.decode(c.streams.video[0]):
                    rot = float(getattr(fr, "rotation", 0) or 0)
                    break
        except Exception:  # pragma: no cover - the main decoder reports real errors
            pass
        self.rotation = int(round(rot / 90.0)) % 4 * 90  # counter-clockwise degrees
        sar = self._vs.sample_aspect_ratio or self._vs.codec_context.sample_aspect_ratio
        self.sar = Fraction(sar) if sar and Fraction(sar) > 0 else Fraction(1)
        dw, dh = max(1, int(round(self.width * self.sar))), self.height
        self.display_size = (dh, dw) if self.rotation in (90, 270) else (dw, dh)

    def _convert(self, fr) -> np.ndarray:
        arr = _frame_to_array(fr, self._fmt)
        if self.rotation:
            arr = np.ascontiguousarray(np.rot90(arr, self.rotation // 90))
        return arr

    def frame(self, index: int) -> np.ndarray:  # Clip.frame with _convert instead of to_ndarray
        if not 0 <= index < self.frame_count:
            raise ClipError(f"frame {index} out of range 0..{self.frame_count - 1}")
        hit = self._cache.get(index)
        if hit is not None:
            self._cache.move_to_end(index)
            return hit
        sequential = self._decoder is not None and self._next_index is not None and \
            self._next_index <= index <= self._next_index + 90
        if not sequential:
            self._start_decoder(index)
        for _attempt in range(2):
            try:
                for fr in self._decoder:
                    if fr.pts is None:
                        continue
                    i = self._pts_to_index.get(fr.pts)
                    if i is None:
                        continue
                    self._next_index = i + 1
                    if i < index:
                        if index - i <= 4:
                            self._remember(i, self._convert(fr))
                        continue
                    arr = self._convert(fr)
                    self._remember(i, arr)
                    if i == index:
                        return arr
                    break
            except av.error.EOFError:
                pass
            self._start_decoder(index)
        raise ClipError(f"could not decode frame {index} (pts {self._pts[index]})")


def _audio_start_time(c, st) -> Fraction:
    """Presentation time of a standalone audio file's first sample (MP3/AAC encoder delay, etc.)."""
    if st.start_time is not None and st.time_base:
        return Fraction(st.start_time) * Fraction(st.time_base)
    if c.start_time is not None:
        return Fraction(c.start_time, 1_000_000)
    return Fraction(0)


def _audio_segment(path: Path, rate: int, start: Fraction, length: int, *,
                   zero_time: Fraction | None = None) -> tuple[np.ndarray, tuple[int, int]] | None:
    """``length`` stereo float32 samples of ``path``'s first audio stream from ``start`` seconds,
    plus the ``[first, end)`` sample range of the result that holds real audio.

    ``start`` is measured from ``zero_time`` on the container clock (e.g. the first video frame's
    presentation time, so audio follows the same origin as ``Clip.frame_times``); ``None`` means
    the audio stream's own start time, so a standalone file's first sample lands at ``start=0``.
    Missing samples (before the stream starts or past its end) are silence. None if no audio.
    """
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return None
        st = c.streams.audio[0]
        if zero_time is None:
            zero_time = _audio_start_time(c, st)
        abs_start = zero_time + start
        abs_end = abs_start + Fraction(length, rate)
        seek_t = abs_start - 1  # pre-roll: decoder output right after a seek is discarded
        if seek_t > 0 and st.time_base:
            c.seek(int(seek_t / Fraction(st.time_base)), stream=st, backward=True)
        res = av.AudioResampler(format="flt", layout="stereo", rate=rate)
        chunks, got, t_first = [], 0, None
        for fr in c.decode(st):
            if t_first is None:
                t_first = Fraction(fr.pts) * Fraction(fr.time_base) if fr.pts is not None and fr.time_base else Fraction(0)
            for o in res.resample(fr):
                arr = o.to_ndarray().reshape(-1, 2)
                chunks.append(arr)
                got += len(arr)
            if t_first + Fraction(got, rate) >= abs_end:
                break
        for o in res.resample(None):
            arr = o.to_ndarray().reshape(-1, 2)
            chunks.append(arr)
            got += len(arr)
    out = np.zeros((length, 2), np.float32)
    if not chunks or t_first is None:
        return out, (0, 0)
    buf = np.concatenate(chunks).astype(np.float32)
    off = _round_half_up((abs_start - t_first) * rate)  # sample in buf that lands at out[0]
    src0, dst0 = max(0, off), max(0, -off)
    n = min(length - dst0, len(buf) - src0)
    if n > 0:
        out[dst0:dst0 + n] = buf[src0:src0 + n]
        return out, (dst0, dst0 + n)
    return out, (0, 0)


def _alpha_fmt(fmt) -> bool:
    try:
        return bool(fmt.has_palette) or len(fmt.components) in (2, 4)
    except Exception:  # pragma: no cover
        return False


PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class _Sting:
    """Sting overlay frames on the sting's own clock.

    A PNG directory has no timing of its own: frame ``j`` is shown at ``j / program fps``. A video
    sting keeps its real frame times (``Clip`` PTS), so a sting authored at another frame rate (or
    VFR) is retimed like a media item: the program frame at sting time ``ts`` shows the sting frame
    nearest ``ts``, and ``cut_frame`` names a sting frame whose *time* lands on B's first frame.
    """

    def __init__(self, path: Path, W: int, H: int, bg: tuple[int, int, int], fps: Fraction):
        self.path = Path(path)
        self.W, self.H, self.bg = W, H, bg
        self.clip: _Clip | None = None
        if self.path.is_dir():
            self.files = _png_frames(self.path)
            self.count = len(self.files)
            if self.count < 1:
                raise ClipError(f"sting {self.path} has no frames")
            bad = []
            for f in self.files:  # cheap header check so a junk frame fails before encoding starts
                with open(f, "rb") as fh:
                    if fh.read(8) != PNG_MAGIC:
                        bad.append(f.name)
            if bad:
                raise ClipError(f"sting {self.path}: not PNG data: {bad[:5]}{' ...' if len(bad) > 5 else ''}")
            first = _read_image_rgba(self.files[0])
            self.alpha = first.shape[2] == 4
            self.src_size = self.display_size = (first.shape[1], first.shape[0])
            self.frame_times = [Fraction(j) / fps for j in range(self.count)]
            self.duration = Fraction(self.count) / fps
            self.src_fps, self.vfr = float(fps), False
        else:
            self.files = None
            with av.open(str(self.path)) as c:
                if not c.streams.video:
                    raise ClipError(f"no video stream in sting {self.path}")
                vs = c.streams.video[0]
                self.alpha = _alpha_fmt(vs.codec_context.format) if vs.codec_context.format else False
            self.clip = _Clip(self.path, rgba=self.alpha)
            self.count = self.clip.frame_count
            self.src_size = (self.clip.width, self.clip.height)
            self.display_size = self.clip.display_size
            self.frame_times = self.clip.frame_times
            self.duration = self.clip.duration
            self.src_fps, self.vfr = float(self.clip.nominal_fps), self.clip.is_vfr
        self.retimed = self.vfr or abs(self.src_fps - float(fps)) > 1e-3
        self.rect = _fit(self.display_size[0], self.display_size[1], W, H)

    def index_at(self, ts: Fraction) -> int:
        return _nearest_index(self.frame_times, ts)

    def _raw(self, j: int) -> np.ndarray:
        if self.files is not None:
            return _read_image_rgba(self.files[j])
        return self.clip.frame(j)

    def composite(self, frame: np.ndarray, j: int) -> None:
        x, y, w, h = self.rect
        img = self._raw(j)
        if img.shape[2] == 4:
            _over_fit(frame, img, x, y, w, h)
        else:  # opaque sting replaces the whole frame (letterboxed on the background)
            frame[:] = self.bg
            frame[y:y + h, x:x + w] = _resize(img, w, h)

    def close(self):
        if self.clip is not None:
            self.clip.close()
            self.clip = None


# ----------------------------------------------------------------------------------------------
# loudness
# ----------------------------------------------------------------------------------------------
_I_RE = re.compile(r"I:\s+(-?inf|-?[\d.]+)\s+LUFS")
_LRA_RE = re.compile(r"LRA:\s+(-?inf|-?[\d.]+)\s+LU")
_TP_RE = re.compile(r"Peak:\s+(-?inf|-?[\d.]+)\s+dBFS")


def measure_loudness(path: str | Path) -> dict:
    """Integrated loudness (LUFS), loudness range (LU) and true peak (dBTP) of a file's first audio
    stream, measured by FFmpeg's EBU R128 filter. Silence gives ``integrated_lufs=None``."""
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-map", "0:a:0",
           "-af", "ebur128=peak=true", "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"ebur128 measurement failed for {path}: {r.stderr[-800:]}")
    text = r.stderr[r.stderr.rfind("Summary:"):]

    def grab(rx):
        m = rx.findall(text)
        if not m or "inf" in m[-1]:
            return None
        return float(m[-1])

    i = grab(_I_RE)
    if i is not None and i <= -70.0:
        i = None
    return {"integrated_lufs": i, "lra_lu": grab(_LRA_RE), "true_peak_dbtp": grab(_TP_RE)}


def _sliding_min(x: np.ndarray, k: int) -> np.ndarray:
    """``out[i] = min(x[i:i+k])`` for every full window, in O(n) (van Herk / Gil-Werman)."""
    n = len(x)
    nb = -(-n // k)
    xp = np.concatenate([x, np.full(nb * k - n, np.inf, x.dtype)]).reshape(nb, k)
    pre = np.minimum.accumulate(xp, axis=1).ravel()
    suf = np.minimum.accumulate(xp[:, ::-1], axis=1)[:, ::-1].ravel()
    m = n - k + 1
    return np.minimum(suf[:m], pre[k - 1:k - 1 + m])


def _limit(x: np.ndarray, thr_db: float, rate: int) -> np.ndarray:
    """Look-ahead peak limiter, O(n), processed in chunks.

    Per-sample required gain ``g`` -> min over ``[t - hold, t + lookahead]`` -> box blur of
    ``2*lookahead + 1``. The gain is already down when a peak arrives (lookahead), never above
    what any peak needs (the blur window lies inside the min window), and is held for
    ``LIMITER_HOLD_MS`` after a peak instead of recovering at once, so the gain does not ripple
    inside a low-frequency cycle (that ripple is audible distortion and makes AAC overshoot)."""
    thr = np.float32(10 ** (thr_db / 20))
    n = len(x)
    if not n:
        return x
    L = max(1, int(rate * LIMITER_LOOKAHEAD_MS / 1000))
    R = max(L, int(rate * LIMITER_HOLD_MS / 1000))
    k = 2 * L + 1
    out = np.empty_like(x, dtype=np.float32)
    C = max(rate * 30, 4 * (R + L))
    for c0 in range(0, n, C):
        c1 = min(n, c0 + C)
        a, b = c0 - L - R, c1 + 2 * L            # g is needed on [a, b)
        lo, hi = max(0, a), min(n, b)
        pk = np.abs(x[lo:hi]).max(axis=1)
        if pk.max() <= thr:
            out[c0:c1] = x[c0:c1]
            continue
        g = np.minimum(np.float32(1.0), thr / np.maximum(pk, np.float32(1e-12))).astype(np.float32)
        g = np.concatenate([np.ones(lo - a, np.float32), g, np.ones(b - hi, np.float32)])
        m = _sliding_min(g, R + L + 1)           # m[i] covers g[i .. i+R+L]  ->  time t = a + R + i
        cs = np.concatenate([[0.0], np.cumsum(m, dtype=np.float64)])
        i0 = (c0 - L) - (a + R)
        cnt = c1 - c0
        s = ((cs[i0 + k:i0 + k + cnt] - cs[i0:i0 + cnt]) / k).astype(np.float32)
        s = np.minimum(s, g[c0 - a:c1 - a])      # float rounding guard
        out[c0:c1] = x[c0:c1] * s[:, None]
    return out


def _normalize(mix: np.ndarray, rate: int, target: float, ceiling: float, tmp: Path) -> tuple[np.ndarray, dict]:
    """Gain + limiter so the float mix measures ``target`` LUFS with true peak <= ``ceiling``.

    The loop refines the gain with a secant step (when the limiter eats gain, loudness rises
    slower than the gain does) and lowers the limiter threshold by any true-peak overshoot. If
    it cannot meet both within ``NORMALIZE_PASSES``, ``info['warnings']`` says so."""
    wav = tmp / "measure.wav"

    def meas(x):
        sf.write(str(wav), x, rate, subtype="FLOAT")
        return measure_loudness(wav)

    before = meas(mix)
    info = {"before": before, "target_lufs": target, "true_peak_ceiling_db": ceiling, "passes": [], "warnings": []}
    if before["integrated_lufs"] is None:
        info["note"] = "mix is silent (below the -70 LUFS gate); no loudness normalisation applied"
        info["after_mix"] = before
        info["gain_db"], info["limiter_threshold_db"] = 0.0, None
        return mix, info
    gain = target - before["integrated_lufs"]
    thr = ceiling - LIMITER_MARGIN_DB
    y, m = mix, before
    hist: list[tuple[float, float]] = []  # (gain, measured I) at the current threshold
    good: list[tuple[float, float, float, dict]] = []  # passes that respect the ceiling
    ok = saturated = False
    for _ in range(NORMALIZE_PASSES):
        y = _limit(mix * np.float32(10 ** (gain / 20)), thr, rate)
        m = meas(y)
        info["passes"].append({"gain_db": round(gain, 3), "limiter_threshold_db": round(thr, 3), **m})
        if m["integrated_lufs"] is None:
            break
        tp_ok = m["true_peak_dbtp"] is None or m["true_peak_dbtp"] <= ceiling
        err = target - m["integrated_lufs"]
        if tp_ok:
            good.append((gain, thr, m["integrated_lufs"], m))
            if abs(err) <= LOUDNESS_STEP_TOL:
                ok = True
                break
        if not tp_ok:
            thr -= (m["true_peak_dbtp"] - ceiling) + 0.1
            hist.clear()  # the loudness curve changes with the threshold
            continue
        hist.append((gain, m["integrated_lufs"]))
        slope = 1.0
        if len(hist) >= 2 and hist[-1][0] != hist[-2][0]:
            slope = (hist[-1][1] - hist[-2][1]) / (hist[-1][0] - hist[-2][0])
            if err > 0 and slope < SATURATION_SLOPE:
                saturated = True  # more gain only feeds the limiter: the target is out of reach
                break
            slope = min(1.0, max(SATURATION_SLOPE, slope))
        gain += max(-MAX_GAIN_STEP_DB, min(MAX_GAIN_STEP_DB, err / slope))
    if not ok and good:
        # closest pass to the target; among near-equals the least gain (= least limiting)
        best = min(abs(g[2] - target) for g in good)
        gain, thr, _i, m = min((g for g in good if abs(g[2] - target) <= best + 0.1), key=lambda g: g[0])
        if info["passes"][-1]["gain_db"] != round(gain, 3) or info["passes"][-1]["limiter_threshold_db"] != round(thr, 3):
            y = _limit(mix * np.float32(10 ** (gain / 20)), thr, rate)
        info["chosen_pass"] = {"gain_db": round(gain, 3), "limiter_threshold_db": round(thr, 3), **m}
    if not ok:
        i = m["integrated_lufs"]
        if i is None or abs(i - target) > LOUDNESS_TOLERANCE_LU:
            why = ("more gain only drives the limiter harder" if saturated else
                   f"not reached in {NORMALIZE_PASSES} passes")
            info["warnings"].append(
                f"mix loudness {i} LUFS misses the target {target} LUFS by more than {LOUDNESS_TOLERANCE_LU} LU "
                f"({why}: the material is too peaky for this target at a {ceiling} dBTP ceiling)")
    info["gain_db"] = round(gain, 3)
    info["limiter_threshold_db"] = round(thr, 3)
    info["after_mix"] = m
    return y, info


def _encode_audio(mix: np.ndarray, y: np.ndarray, rate: int, loud: dict, tmp: Path) -> tuple[Path, list[str]]:
    """Encode the normalised mix to AAC and make sure the *encoded* true peak respects the ceiling.

    AAC can overshoot the float mix's true peak (by several dB on heavily limited material). The
    encoded file is measured; on overshoot the limiter threshold is lowered by the overshoot plus a
    margin and the mix is re-limited and re-encoded. The returned .m4a is muxed with ``-c:a copy``."""
    ceiling = loud["true_peak_ceiling_db"]
    gain, thr = loud.get("gain_db", 0.0), loud.get("limiter_threshold_db")
    wav, m4a = tmp / "program.wav", tmp / "program.m4a"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(wav),
           "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(m4a)]
    loud["encode_passes"] = []
    for attempt in range(AAC_PASSES):
        sf.write(str(wav), y, rate, subtype="FLOAT")
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg audio encode failed: {r.stderr[-1500:]}")
        m = measure_loudness(m4a)
        loud["encode_passes"].append({"limiter_threshold_db": thr if thr is None else round(thr, 3), **m})
        tp = m["true_peak_dbtp"]
        if thr is None or tp is None or tp <= ceiling or attempt == AAC_PASSES - 1:
            break
        thr -= (tp - ceiling) + 0.2
        y = _limit(mix * np.float32(10 ** (gain / 20)), thr, rate)
    loud["limiter_threshold_db"] = thr if thr is None else round(thr, 3)
    loud["after_encode"] = m
    return m4a, cmd


def _loudness_warnings(loud: dict) -> list[str]:
    w = list(loud.get("warnings", []))
    out = loud.get("after_output") or {}
    target, ceiling = loud["target_lufs"], loud["true_peak_ceiling_db"]
    i, tp = out.get("integrated_lufs"), out.get("true_peak_dbtp")
    if loud["before"].get("integrated_lufs") is None:
        return w
    if i is None or abs(i - target) > LOUDNESS_TOLERANCE_LU:
        w.append(f"output integrated loudness {i} LUFS is outside target {target} +- {LOUDNESS_TOLERANCE_LU} LU")
    if tp is not None and tp > ceiling + TRUE_PEAK_TOLERANCE_DB:
        w.append(f"output true peak {tp} dBTP exceeds the {ceiling} dBTP ceiling")
    return list(dict.fromkeys(w))


# ----------------------------------------------------------------------------------------------
# planning
# ----------------------------------------------------------------------------------------------
def _nearest_index(times: list[Fraction], s: Fraction) -> int:
    i = bisect.bisect_left(times, s)
    if i <= 0:
        return 0
    if i >= len(times):
        return len(times) - 1
    return i if times[i] - s < s - times[i - 1] else i - 1  # ties -> earlier frame


class _Plan:
    def __init__(self, rd: dict):
        self.rd = rd
        self.W, self.H = rd["width"], rd["height"]
        self.fps = _fps_fraction(rd["fps"])
        self.bg = _hex_rgb(rd["background"])
        self.rate = rd["audio"]["rate"]
        problems: list[str] = []
        self.clips: dict[str, _Clip] = {}
        self.items: list[dict] = []
        start = 0
        for it in rd["items"]:
            e = {"spec": it, "id": it["id"], "type": it["type"], "path": Path(it["path"])}
            where = f"item {it['id']}"
            try:
                if it["type"] == "media":
                    clip = self.clips.get(it["path"])
                    if clip is None:
                        clip = self.clips[it["path"]] = _Clip(it["path"])
                    t_in = _F(it["in"])
                    t_out = _F(it["out"]) if it["out"] is not None else clip.duration
                    if t_out > clip.duration + Fraction(1, 1000):
                        problems.append(f"{where}: out {float(t_out):.3f}s is beyond the clip duration "
                                        f"{float(clip.duration):.3f}s")
                    if t_in >= clip.duration:
                        problems.append(f"{where}: in {float(t_in):.3f}s is at/after the clip end")
                    n = _round_half_up((t_out - t_in) * self.fps)
                    # source frames an item may show: from the one covering `in` to the last one
                    # that starts before `out` (nearest-PTS lookup alone can pick the frame at
                    # `out` when the source has under half the program's frame rate)
                    ft = clip.frame_times
                    si_lo = max(0, bisect.bisect_right(ft, t_in) - 1)
                    si_hi = max(si_lo, min(len(ft) - 1, bisect.bisect_left(ft, t_out) - 1))
                    e.update(clip=clip, t_in=t_in, t_out=t_out, frames=n, si_range=(si_lo, si_hi),
                             src=(clip.width, clip.height), display=clip.display_size,
                             rotation=clip.rotation, sar=clip.sar,
                             vfr=clip.is_vfr, src_fps=float(clip.nominal_fps))
                else:
                    img = _read_image_rgba(Path(it["path"]))
                    n = _round_half_up(_F(it["duration"]) * self.fps)
                    e.update(image=img, frames=n, src=(img.shape[1], img.shape[0]),
                             display=(img.shape[1], img.shape[0]))
            except (ClipError, av.error.FFmpegError) as exc:
                problems.append(f"{where}: {exc}")
                self.items.append(e)
                continue
            if n < 1:
                problems.append(f"{where}: shorter than one frame at {float(self.fps):g} fps")
            e["start"], e["end"] = start, start + max(n, 0)
            start = e["end"]
            self.items.append(e)
        self.total = start
        self.by_id = {e["id"]: e for e in self.items}

        # transitions -> per-frame effects
        self.effects: dict[int, list] = {}
        self.transitions: list[dict] = []
        self.stings: list[_Sting] = []
        self.clipped: list[dict] = []
        for t in rd["transitions"]:
            a, b = self.by_id.get(t["between"][0]), self.by_id.get(t["between"][1])
            if a is None or b is None or "start" not in a or "start" not in b:
                continue
            cut = b["start"]
            rec = {"between": t["between"], "type": t["type"], "cut_frame_out": cut}
            if t["type"] == "dip":
                n = t["frames"]
                ha, hb = n // 2, n - n // 2
                if ha > a["frames"] or hb > b["frames"]:
                    problems.append(f"transition {t['between']}: dip of {n} frames needs {ha} frames of "
                                    f"{a['id']} and {hb} of {b['id']}")
                    continue
                col = _hex_rgb(t["color"])
                for j in range(ha):
                    self.effects.setdefault(cut - ha + j, []).append(("dip", col, (j + 1) / ha))
                for j in range(hb):
                    self.effects.setdefault(cut + j, []).append(("dip", col, 1 - j / hb))
                rec.update(frames=n, color=t["color"], out_frames=[cut - ha, cut + hb])
                rec["_span"] = (cut - ha, cut + hb)
            elif t["type"] == "sting":
                try:
                    st = _Sting(Path(t["video"]), self.W, self.H, self.bg, self.fps)
                except (ClipError, av.error.FFmpegError) as exc:
                    problems.append(f"transition {t['between']}: {exc}")
                    continue
                cf = t["cut_frame"]
                if cf >= st.count:
                    problems.append(f"transition {t['between']}: cut_frame {cf} >= sting length {st.count}")
                    continue
                self.stings.append(st)
                # program frame f shows the sting at sting time ts(f) = t_cut + (f - cut)/fps,
                # for every f with 0 <= ts < sting duration (frame-for-frame when fps match)
                t_cut = st.frame_times[cf]
                first = cut - math.floor(t_cut * self.fps)
                end = cut + math.ceil((st.duration - t_cut) * self.fps)
                shown: list[int] = []
                outside_before, outside_after = set(), set()
                for f in range(first, end):
                    j = st.index_at(t_cut + Fraction(f - cut) / self.fps)
                    if f < 0:
                        outside_before.add(j)
                    elif f >= self.total:
                        outside_after.add(j)
                    else:
                        shown.append(j)
                        self.effects.setdefault(f, []).append(("sting", st, j))
                seen = set(shown)
                before = sorted(outside_before - seen)
                after = sorted(outside_after - seen)
                rec.update(video=t["video"], sting_frames=st.count, cut_frame=cf, alpha=st.alpha,
                           out_frames=[max(0, first), min(self.total, end)],
                           audio=t.get("audio"), gain_db=t["gain_db"], sting_first_out_frame=first,
                           sting_fps=round(st.src_fps, 6), sting_vfr=st.vfr, retimed=st.retimed,
                           sting_size=list(st.src_size), sting_display_size=list(st.display_size),
                           clipped_before=before, clipped_after=after)
                rec["_t0"] = Fraction(cut) / self.fps - t_cut  # program time of sting t=0 (audio)
                rec["_span"] = (first, end)
                if before or after:
                    self.clipped.append({"between": t["between"], "before_start": before, "after_end": after})
                rec["_sting"] = st
            self.transitions.append(rec)
        problems += self._overlaps()
        if problems:
            self.close()
            raise ValidationError(problems)

    def _overlaps(self) -> list[str]:
        """Two transitions whose effect spans share program frames would stack on an item too short
        to hold both (each dip or sting is only checked against its own two items above)."""
        out = []
        spans = sorted((t["_span"], t["between"], t["type"]) for t in self.transitions if "_span" in t)
        for i, (sa, ba, ta) in enumerate(spans):
            for sb, bb, tb in spans[i + 1:]:
                if sb[0] >= sa[1]:
                    break
                lo, hi = max(sa[0], sb[0], 0), min(sa[1], sb[1], self.total)
                if hi <= lo:
                    continue
                ids = [e["id"] for e in self.items if "start" in e and e["start"] < hi and e["end"] > lo]
                out.append(f"transitions {ba} ({ta}) and {bb} ({tb}) overlap on output frames [{lo}, {hi}) "
                           f"(item(s) {ids} too short for both; shorten a transition or lengthen the item)")
        return out

    def close(self):
        for c in self.clips.values():
            c.close()
        for s in self.stings:
            s.close()

    def sample_at(self, frame: int) -> int:
        return _round_half_up(Fraction(frame) * self.rate / self.fps)


# ----------------------------------------------------------------------------------------------
# audio
# ----------------------------------------------------------------------------------------------
def _edge_fades(seg: np.ndarray, n: int) -> None:
    """Equal-power (sine/cosine) fade-in at the head and fade-out at the tail, in place."""
    n = min(n, len(seg) // 2)
    if n <= 0:
        return
    ramp = np.sin(0.5 * np.pi * (np.arange(n, dtype=np.float64) + 0.5) / n).astype(np.float32)
    seg[:n] *= ramp[:, None]
    seg[-n:] *= ramp[::-1, None]


def _build_mix(plan: _Plan) -> np.ndarray:
    rate = plan.rate
    total = plan.sample_at(plan.total)
    mix = np.zeros((total, 2), np.float32)
    fade = int(round(rate * plan.rd["audio"]["fade_ms"] / 1000))
    for e in plan.items:
        a, b = plan.sample_at(e["start"]), plan.sample_at(e["end"])
        if b <= a:
            continue
        got = None
        if e["type"] == "media" and e["clip"].has_audio:
            clip = e["clip"]
            zero = Fraction(clip.start_pts) * clip.time_base
            got = _audio_segment(e["path"], rate, e["t_in"], b - a, zero_time=zero)
        elif e["type"] == "still" and e["spec"].get("audio"):
            got = _audio_segment(Path(e["spec"]["audio"]), rate, Fraction(0), b - a)
        if got is None:
            continue
        seg, (v0, v1) = got
        g = e["spec"].get("gain_db", 0) or 0
        if g:
            seg *= np.float32(10 ** (g / 20))
        # fade where the audio really starts/stops: the item edges, or inside the item when the
        # audio is shorter than it (outside [v0, v1) the segment is already silence)
        _edge_fades(seg[v0:v1], fade)
        mix[a:b] += seg
    for t in plan.transitions:
        if t["type"] != "sting" or not t.get("audio"):
            continue
        a = _round_half_up(t["_t0"] * rate)  # sting audio t=0 sits at sting video t=0
        path = Path(t["audio"])
        with av.open(str(path)) as c:
            dur = c.duration / 1e6 if c.duration else 0
        length = max(1, int(math.ceil(dur * rate)))
        got = _audio_segment(path, rate, Fraction(0), length)
        if got is None:
            continue
        seg, (v0, v1) = got
        if t["gain_db"]:
            seg *= np.float32(10 ** (t["gain_db"] / 20))
        _edge_fades(seg[v0:v1], fade)
        s0 = max(0, -a)  # clip sting audio that would start before the program
        a0, a1 = max(0, a), min(total, a + len(seg))
        if a1 > a0:
            mix[a0:a1] += seg[s0:s0 + (a1 - a0)]
    return mix


# ----------------------------------------------------------------------------------------------
# chapters
# ----------------------------------------------------------------------------------------------
def _chapters(plan: _Plan) -> list[dict]:
    chs = [{"title": e["spec"]["chapter"], "start_frame": e["start"], "item": e["id"]}
           for e in plan.items if e["spec"].get("chapter")]
    for i, c in enumerate(chs):
        c["end_frame"] = chs[i + 1]["start_frame"] if i + 1 < len(chs) else plan.total
        c["start"] = float(Fraction(c["start_frame"]) / plan.fps)
        c["end"] = float(Fraction(c["end_frame"]) / plan.fps)
    return chs


def _yt_stamp(seconds: float) -> str:
    s = int(math.floor(seconds + 1e-9))
    h, m, sec = s // 3600, (s % 3600) // 60, s % 60
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def _ffmeta_escape(s: str) -> str:
    return re.sub(r"([=;#\\\n])", r"\\\1", s)


def _write_ffmetadata(chs: list[dict], path: Path) -> None:
    lines = [";FFMETADATA1"]
    for c in chs:
        lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int(round(c['start'] * 1000))}",
                  f"END={int(round(c['end'] * 1000))}", f"title={_ffmeta_escape(c['title'])}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _chapter_warnings(chs: list[dict]) -> list[str]:
    w = []
    if chs and chs[0]["start_frame"] != 0:
        w.append("first chapter does not start at 00:00 (YouTube ignores chapters unless it does)")
    if 0 < len(chs) < 3:
        w.append("YouTube needs at least 3 chapters")
    short = [c["title"] for c in chs if c["end"] - c["start"] < 10]
    if short:
        w.append(f"chapters shorter than 10 s (YouTube minimum): {short}")
    return w


# ----------------------------------------------------------------------------------------------
# video
# ----------------------------------------------------------------------------------------------
class _FrameSource:
    def __init__(self, plan: _Plan):
        self.plan = plan
        self.bg_frame = np.empty((plan.H, plan.W, 3), np.uint8)
        self.bg_frame[:] = plan.bg
        self._key = None
        self._val = None
        self._still_cache: dict[int, np.ndarray] = {}
        self.source_frames: dict[str, list[int]] = {}

    def _place(self, img: np.ndarray, display: tuple[int, int] | None = None) -> np.ndarray:
        """Fit ``img`` (upright pixels) into the program frame, letterboxed on the background.
        ``display`` is the size a player shows (sample aspect ratio applied), which can differ
        from the pixel size for anamorphic sources."""
        W, H = self.plan.W, self.plan.H
        dw, dh = display or (img.shape[1], img.shape[0])
        if (dw, dh) == (W, H) and img.shape[1] == W and img.shape[0] == H and img.shape[2] == 3:
            return img
        x, y, w, h = _fit(dw, dh, W, H)
        out = self.bg_frame.copy()
        if img.shape[2] == 4:
            _over_fit(out, img, x, y, w, h)
        else:
            out[y:y + h, x:x + w] = _resize(img, w, h)
        return out

    def base(self, idx: int, e: dict, k: int) -> np.ndarray:
        if e["type"] == "still":
            v = self._still_cache.get(idx)
            if v is None:
                self._still_cache.clear()
                v = self._still_cache[idx] = self._place(e["image"])
            return v
        clip = e["clip"]
        s = e["t_in"] + Fraction(k) / self.plan.fps
        lo, hi = e["si_range"]
        si = min(hi, max(lo, _nearest_index(clip.frame_times, s)))  # never show material past `out`
        sf_ = self.source_frames.setdefault(e["id"], [si, si])
        sf_[0], sf_[1] = min(sf_[0], si), max(sf_[1], si)
        key = (id(clip), si)
        if key != self._key:
            self._key, self._val = key, self._place(clip.frame(si), clip.display_size)
        return self._val

    def frame(self, f: int, idx: int, e: dict) -> np.ndarray:
        img = self.base(idx, e, f - e["start"])
        fx = self.plan.effects.get(f)
        if not fx:
            return img
        img = img.copy()
        for kind, a, b in fx:
            if kind == "dip":
                col = np.empty_like(img)
                col[:] = a
                cv2.addWeighted(img, 1.0 - b, col, b, 0.0, dst=img)
            else:
                a.composite(img, b)
        return img


def _encode_cmd(plan: _Plan, audio: Path, meta: Path | None, out: Path, *, crf: int, preset: str,
                workers: int | None) -> list[str]:
    fps = plan.fps
    rate_s = str(fps.numerator) if fps.denominator == 1 else f"{fps.numerator}/{fps.denominator}"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{plan.W}x{plan.H}", "-framerate", rate_s, "-i", "-",
           "-i", str(audio)]
    if meta is not None:
        cmd += ["-f", "ffmetadata", "-i", str(meta)]
    cmd += ["-map", "0:v:0", "-map", "1:a:0"]  # audio: AAC already encoded and peak-checked
    if meta is not None:
        cmd += ["-map_chapters", "2"]
    cmd += ["-vf", ("scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
                   "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709"),
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
    if workers:
        cmd += ["-threads", str(int(workers))]
    cmd += ["-c:a", "copy", "-movflags", "+faststart", str(out)]
    return cmd


# ----------------------------------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------------------------------
def assemble(rundown: dict | str | Path, out_path: str | Path, *, workers: int | None = None,
             base_dir: str | Path | None = None, crf: int = 18, preset: str = "medium",
             progress=None) -> dict:
    """Assemble a rundown into ``out_path`` (H.264/AAC mp4). Returns the report dict, which is also
    written to ``<out>.report.json``; chapters go to ``<out>.chapters.txt``.

    ``rundown`` is a dict or a path to a rundown JSON (relative paths resolve against its folder,
    then the studio root). ``workers`` caps the encoder's threads (None = FFmpeg's choice).
    Refuses to overwrite an existing output.
    """
    out_path = Path(out_path).resolve()
    if out_path.exists():
        raise FileExistsError(f"refusing to overwrite {out_path}")
    report_path = out_path.with_suffix(".report.json")
    chapters_path = out_path.with_suffix(".chapters.txt")
    for p in (report_path, chapters_path):
        if p.exists():
            raise FileExistsError(f"refusing to overwrite {p}")
    rundown_file = None
    if isinstance(rundown, (str, Path)):
        rundown_file = Path(rundown).resolve()
        raw = json.loads(rundown_file.read_text(encoding="utf-8"))
        base = rundown_file.parent if base_dir is None else Path(base_dir)
    else:
        raw = rundown
        base = Path(base_dir) if base_dir is not None else Path.cwd()
    rd = validate_rundown(raw, base_dir=base)
    t_start = time.time()
    plan = _Plan(rd)
    if plan.total < 1:
        plan.close()
        raise ValidationError(["program is empty"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_name(out_path.stem + ".partial" + out_path.suffix)
    if partial.exists():
        plan.close()
        raise FileExistsError(f"refusing to overwrite {partial}")
    try:
        with tempfile.TemporaryDirectory(prefix="sf_assemble_") as td:
            tmp = Path(td)
            # ---- audio
            t_a = time.time()
            mix = _build_mix(plan)
            ad = rd["audio"]
            y, loud = _normalize(mix, plan.rate, float(ad["target_lufs"]), float(ad["true_peak_db"]), tmp)
            m4a, audio_cmd = _encode_audio(mix, y, plan.rate, loud, tmp)
            del mix, y
            audio_seconds = time.time() - t_a
            # ---- chapters
            chs = _chapters(plan)
            meta = None
            if chs:
                meta = tmp / "chapters.ffmeta"
                _write_ffmetadata(chs, meta)
            # ---- video
            cmd = _encode_cmd(plan, m4a, meta, partial, crf=crf, preset=preset, workers=workers)
            src = _FrameSource(plan)
            t_v = time.time()
            # the error log is closed by `with` on every path, so the temp dir can always be removed
            # (an open handle makes TemporaryDirectory cleanup fail on Windows and mask the error)
            with open(tmp / "ffmpeg.err", "w+b") as errlog:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errlog)
                q: queue.Queue = queue.Queue(maxsize=12)
                werr: list[BaseException] = []

                def writer():
                    try:
                        while True:
                            buf = q.get()
                            if buf is None:
                                return
                            if not werr:
                                proc.stdin.write(buf)
                    except BaseException as exc:  # broken pipe: ffmpeg died; drain the queue
                        werr.append(exc)
                        while q.get() is not None:
                            pass

                th = threading.Thread(target=writer, daemon=True)
                th.start()
                try:
                    for idx, e in enumerate(plan.items):
                        for f in range(e["start"], e["end"]):
                            if werr:
                                break
                            img = src.frame(f, idx, e)
                            q.put(memoryview(np.ascontiguousarray(img)).cast("B"))
                            if progress is not None:
                                progress(f + 1, plan.total)
                finally:
                    q.put(None)
                    th.join()
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                    rc = proc.wait()
                video_seconds = time.time() - t_v
                if rc != 0 or werr:
                    errlog.seek(0)
                    msg = errlog.read().decode("utf-8", "replace")[-2000:]
                    raise RuntimeError(f"ffmpeg encode failed (exit {rc}): {msg or werr}")
        os.rename(partial, out_path)
    except BaseException:
        plan.close()
        if partial.exists():
            partial.unlink()  # our own half-written file
        raise
    final = measure_loudness(out_path)
    loud["after_output"] = final
    loud["warnings"] = _loudness_warnings(loud)
    elapsed = time.time() - t_start
    duration = float(Fraction(plan.total) / plan.fps)

    chapter_lines = [f"{_yt_stamp(c['start'])} {c['title']}" for c in chs]
    chapters_path.write_text("\n".join(chapter_lines) + ("\n" if chapter_lines else ""), encoding="utf-8")

    inputs = {}
    if rundown_file is not None:
        inputs[str(rundown_file)] = sha256_file(rundown_file)
    for e in plan.items:
        inputs[str(e["path"])] = inputs.get(str(e["path"])) or _sha256_any(e["path"])
        if e["type"] == "still" and e["spec"].get("audio"):
            inputs[e["spec"]["audio"]] = _sha256_any(Path(e["spec"]["audio"]))
    for t in plan.transitions:
        for k in ("video", "audio"):
            if t.get(k):
                inputs[t[k]] = _sha256_any(Path(t[k]))

    frame_map = []
    for e in plan.items:
        m = {"id": e["id"], "type": e["type"], "path": str(e["path"]), "chapter": e["spec"].get("chapter"),
             "out_start_frame": e["start"], "out_end_frame": e["end"], "frames": e["frames"],
             "out_start": float(Fraction(e["start"]) / plan.fps), "out_end": float(Fraction(e["end"]) / plan.fps),
             "source_size": list(e["src"]), "display_size": list(e["display"]),
             "letterboxed": tuple(e["display"]) != (plan.W, plan.H),
             "gain_db": e["spec"].get("gain_db", 0)}
        if e["type"] == "media":
            m.update(source_in=float(e["t_in"]), source_out=float(e["t_out"]),
                     source_fps=e["src_fps"], source_vfr=e["vfr"],
                     rotation=e["rotation"], sample_aspect_ratio=str(e["sar"]),
                     source_frames=src.source_frames.get(e["id"]))
        else:
            m.update(duration=float(Fraction(e["frames"]) / plan.fps), audio=e["spec"].get("audio"))
        frame_map.append(m)
    transitions = [{k: v for k, v in t.items() if not k.startswith("_")} for t in plan.transitions]
    plan.close()
    report = {
        "output": str(out_path), "schema_version": SCHEMA_VERSION,
        "size": [plan.W, plan.H], "fps": float(plan.fps), "fps_exact": str(plan.fps),
        "frames": plan.total, "duration": duration,
        "items": frame_map, "transitions": transitions, "clipped_sting_frames": plan.clipped,
        "loudness_warnings": loud["warnings"],
        "chapters": chs, "chapters_txt": str(chapters_path), "chapter_warnings": _chapter_warnings(chs),
        "audio": {"rate": plan.rate, "samples": plan.sample_at(plan.total), "fade_ms": rd["audio"]["fade_ms"],
                  "loudness": loud},
        "ffmpeg_command": cmd, "audio_ffmpeg_command": audio_cmd, "inputs_sha256": inputs,
        "timing": {"total_seconds": round(elapsed, 2), "audio_seconds": round(audio_seconds, 2),
                   "video_seconds": round(video_seconds, 2),
                   "x_realtime": round(duration / elapsed, 2) if elapsed > 0 else None,
                   "video_x_realtime": round(duration / video_seconds, 2) if video_seconds > 0 else None},
        "encode": {"video": f"libx264 crf {crf} preset {preset} yuv420p bt709", "audio": "aac 192k 48 kHz stereo"},
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def check_rundown(rundown: dict | str | Path, *, base_dir: str | Path | None = None) -> dict:
    """Full dry run without encoding: ``validate_rundown`` plus every check that needs the media
    (probing clips, stills and stings). Raises ``ValidationError`` with all problems; returns
    ``{"frames", "duration", "clipped_sting_frames"}``."""
    if isinstance(rundown, (str, Path)):
        f = Path(rundown).resolve()
        raw = json.loads(f.read_text(encoding="utf-8"))
        base = f.parent if base_dir is None else Path(base_dir)
    else:
        raw, base = rundown, Path(base_dir) if base_dir is not None else Path.cwd()
    plan = _Plan(validate_rundown(raw, base_dir=base))
    try:
        if plan.total < 1:
            raise ValidationError(["program is empty"])
        return {"frames": plan.total, "duration": float(Fraction(plan.total) / plan.fps),
                "clipped_sting_frames": plan.clipped}
    finally:
        plan.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m starforge.edit.assemble",
                                 description="Assemble a JSON rundown into a finished episode mp4.")
    ap.add_argument("rundown")
    ap.add_argument("out", nargs="?", help="output mp4 (required unless --validate-only)")
    ap.add_argument("--workers", type=int, default=None, help="encoder threads (default: FFmpeg's choice)")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--validate-only", action="store_true",
                    help="check the rundown (schema, paths, and everything that needs the media: in/out "
                         "against clip length, dip/sting fit, overlapping transitions) and exit")
    a = ap.parse_args(argv)
    if not a.validate_only and not a.out:
        ap.error("the output path is required")
    try:
        if a.validate_only:
            rep = check_rundown(a.rundown)
            print(f"rundown OK: {rep['frames']} frames, {rep['duration']:.3f} s")
            if rep["clipped_sting_frames"]:
                print(f"clipped sting frames: {rep['clipped_sting_frames']}")
            return 0
        rep = assemble(a.rundown, a.out, workers=a.workers, crf=a.crf, preset=a.preset)
    except ValidationError as exc:
        print("rundown is invalid:", file=sys.stderr)
        for p in exc.problems:
            print(f"  - {p}", file=sys.stderr)
        return 2
    except FileExistsError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    lo = rep["audio"]["loudness"]
    for w in rep["loudness_warnings"]:
        print(f"WARNING: {w}", file=sys.stderr)
    print(json.dumps({"output": rep["output"], "frames": rep["frames"], "duration": rep["duration"],
                      "chapters": len(rep["chapters"]), "clipped_sting_frames": rep["clipped_sting_frames"],
                      "loudness_before": lo["before"], "loudness_after": lo.get("after_output"),
                      "loudness_warnings": rep["loudness_warnings"],
                      "x_realtime": rep["timing"]["x_realtime"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
