"""Frame-accurate clip access via PyAV (in-process; no per-frame subprocesses).

* The frame table is built from packet PTS (sorted into presentation order), so variable-frame-rate
  sources are handled by real timestamps rather than an assumed fps.
* ``frame(i)`` returns RGB uint8 frames. Sequential reads stream from one decoder; backward or long
  forward jumps seek to the previous keyframe and decode forward to the exact PTS.
* A small LRU cache serves pauses and slow motion (the same frame repeated) for free.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path

import av
import numpy as np


class ClipError(RuntimeError):
    pass


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class Clip:
    def __init__(self, path: str | Path, cache_frames: int = 48):
        self.path = Path(path)
        if not self.path.is_file():
            raise ClipError(f"clip not found: {self.path}")
        try:
            self._container = av.open(str(self.path))
        except Exception as exc:  # pragma: no cover - depends on file
            raise ClipError(f"cannot open {self.path}: {exc}") from exc
        if not self._container.streams.video:
            raise ClipError(f"no video stream in {self.path}")
        self._vs = self._container.streams.video[0]
        self._vs.thread_type = "AUTO"
        self.time_base = Fraction(self._vs.time_base)
        self.width = self._vs.codec_context.width
        self.height = self._vs.codec_context.height
        self.has_audio = bool(self._container.streams.audio)
        self._index_frames()
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_size = max(2, cache_frames)
        self._decoder = None
        self._next_index = None  # index the streaming decoder will yield next

    # -- probing -----------------------------------------------------------------------------
    def _index_frames(self):
        pts = []
        with av.open(str(self.path)) as probe:
            vs = probe.streams.video[0]
            for pkt in probe.demux(vs):
                if pkt.pts is not None and pkt.size:
                    pts.append(pkt.pts)
        if not pts:
            raise ClipError(f"no video frames in {self.path}")
        pts = sorted(set(pts))
        first = pts[0]
        self._pts = pts
        self._pts_to_index = {p: i for i, p in enumerate(pts)}
        self.frame_times = [Fraction(p - first) * self.time_base for p in pts]  # start at 0
        self.start_pts = first
        if len(pts) > 1:
            deltas = [b - a for a, b in zip(pts, pts[1:])]
            self.is_vfr = len(set(deltas)) > 1
            last_dur = Fraction(sorted(deltas)[len(deltas) // 2]) * self.time_base
        else:
            self.is_vfr = False
            rate = self._vs.average_rate or 30
            last_dur = 1 / Fraction(rate)
        self.duration = self.frame_times[-1] + last_dur
        rate = self._vs.average_rate
        self.nominal_fps = Fraction(rate) if rate else (len(pts) / self.duration)

    @property
    def frame_count(self) -> int:
        return len(self._pts)

    def info(self) -> dict:
        return {
            "path": str(self.path), "width": self.width, "height": self.height,
            "frames": self.frame_count, "duration": float(self.duration),
            "nominal_fps": float(self.nominal_fps), "vfr": self.is_vfr, "audio": self.has_audio,
        }

    # -- decoding ------------------------------------------------------------------------------
    def _start_decoder(self, index: int):
        target_pts = self._pts[index]
        self._container.seek(target_pts, stream=self._vs, backward=True, any_frame=False)
        self._decoder = self._container.decode(self._vs)
        self._next_index = None  # unknown until first frame

    def _remember(self, i: int, arr: np.ndarray):
        self._cache[i] = arr
        self._cache.move_to_end(i)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    def frame(self, index: int) -> np.ndarray:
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
                        if index - i <= 4:  # keep frames just before the target (step-back friendly)
                            self._remember(i, fr.to_ndarray(format="rgb24"))
                        continue
                    arr = fr.to_ndarray(format="rgb24")
                    self._remember(i, arr)
                    if i == index:
                        return arr
                    break  # overshot (should not happen); reseek
            except av.error.EOFError:
                pass
            self._start_decoder(index)
        raise ClipError(f"could not decode frame {index} (pts {self._pts[index]})")

    def frame_at(self, source_time: Fraction) -> np.ndarray:
        import bisect
        i = bisect.bisect_right(self.frame_times, Fraction(source_time)) - 1
        return self.frame(max(0, min(i, self.frame_count - 1)))

    def close(self):
        self._container.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load_audio(path: str | Path, rate: int = 48000) -> np.ndarray | None:
    """Decode a file's first audio stream to float32 stereo (n, 2) at ``rate``; None if no audio."""
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return None
        res = av.AudioResampler(format="flt", layout="stereo", rate=rate)
        chunks = []
        for fr in c.decode(c.streams.audio[0]):
            for out in res.resample(fr):
                chunks.append(out.to_ndarray().reshape(-1, 2))
        for out in res.resample(None):
            chunks.append(out.to_ndarray().reshape(-1, 2))
    if not chunks:
        return np.zeros((0, 2), np.float32)
    return np.concatenate(chunks).astype(np.float32)
