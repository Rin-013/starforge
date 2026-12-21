"""Media access of the assembler: paths, times, pictures, clips, audio segments and stings."""
from __future__ import annotations

import bisect
import hashlib
import math
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from starforge.replay.clip import Clip, ClipError, sha256_file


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


def _nearest_index(times: list[Fraction], s: Fraction) -> int:
    i = bisect.bisect_left(times, s)
    if i <= 0:
        return 0
    if i >= len(times):
        return len(times) - 1
    return i if times[i] - s < s - times[i - 1] else i - 1  # ties -> earlier frame
