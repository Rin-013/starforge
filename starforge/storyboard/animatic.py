"""Storyboard animatic (pure; numpy + Pillow + an ffmpeg binary): panels held for their shot durations.

Each shot shows its panel for exactly its program span (frame-accurate at the render doc's fps); a moving shot
with a start and an end panel cross-dissolves from one to the other with a smootherstep ease over the shot, a
simple stand-in for the move. Burned in: shot id, shot type and camera move (top left), program timecode
(top right, every frame), and the line being spoken (bottom). The scene's voice mix (render doc ``mix``) is
muxed in; without a mix, the lines' own WAVs are mixed at their start times. ffmpeg: ``ffmpeg`` on PATH, else
``imageio_ffmpeg``'s bundled binary; nothing is downloaded.
"""
from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image, ImageDraw

from .compose import CAMERA, font
from .table import timecode

SIZE = (1280, 720)


def find_ffmpeg() -> str | None:
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        a = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        a = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
    elif sw == 1:
        a = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported WAV sample width {sw}")
    return a.reshape(-1, ch).mean(axis=1), sr


def mix_lines(doc: Mapping, out: Path, *, root: Path, sr: int = 48000) -> Path | None:
    """A mono 16-bit mix of the lines' WAVs at their start times (fallback when the doc has no mix)."""
    dur = float(doc.get("duration") or 0)
    if dur <= 0:
        return None
    buf = np.zeros(int(dur * sr) + 1, np.float32)
    used = 0
    for ln in doc.get("lines") or []:
        ap = ln.get("audio_path") or ln.get("audio")
        if not ap:
            continue
        p = Path(ap) if Path(ap).is_absolute() else root / ap
        try:
            a, r = _read_wav(p)
        except (OSError, ValueError, wave.Error, EOFError):
            continue
        if r != sr:
            idx = np.arange(0, len(a), r / sr)
            a = np.interp(idx, np.arange(len(a)), a).astype(np.float32)
        s = int(float(ln.get("start") or 0) * sr)
        e = min(len(buf), s + len(a))
        if e > s:
            buf[s:e] += a[: e - s]
            used += 1
    if not used:
        return None
    pcm = (np.clip(buf, -1, 1) * 32767).astype("<i2")
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return out


def _smooth(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * u * (u * (u * 6 - 15) + 10)


def _base(img: Image.Image | None, shot: Mapping, size: tuple[int, int]) -> np.ndarray:
    W, H = size
    im = img.convert("RGB").resize(size, Image.LANCZOS) if img is not None else Image.new("RGB", size, (230, 228, 222))
    d = ImageDraw.Draw(im, "RGBA")
    f = font(max(16, H // 30), "bold")
    mv = (shot.get("move") or {}).get("label", "")
    head = f"{shot['id']}  {str(shot.get('shot_type', '')).replace('_', ' ').upper()}"
    l, t, r, b = d.textbbox((0, 0), head + "   " + mv, font=f)
    d.rectangle((12, 12, 12 + (r - l) + 20, 12 + (b - t) + 14), fill=(20, 20, 22, 200))
    d.text((22, 19 - t), head, font=f, fill=(255, 255, 255))
    hw = d.textlength(head + "   ", font=f)
    d.text((22 + hw, 19 - t), mv, font=f, fill=CAMERA if (shot.get("move") or {}).get("moving") else (200, 200, 200))
    return np.asarray(im, np.uint8).copy()


def _burn(arr: np.ndarray, t: float, fps: float, shot: Mapping, size: tuple[int, int]) -> np.ndarray:
    W, H = size
    im = Image.fromarray(arr)
    d = ImageDraw.Draw(im, "RGBA")
    f = font(max(16, H // 30), "monobold")
    tc = timecode(t, fps)
    tw = d.textlength(tc, font=f)
    d.rectangle((W - tw - 40, 12, W - 12, 12 + H // 30 + 16), fill=(20, 20, 22, 200))
    d.text((W - 26, 18), tc, font=f, fill=(255, 255, 255), anchor="ra")
    ln = next((x for x in shot.get("lines") or [] if x["start"] <= t < x["end"]), None)
    if ln:
        fs = font(max(15, H // 34))
        txt = f"{ln['speaker'].upper()}: {ln['excerpt']}"
        while d.textlength(txt, font=fs) > W - 80 and len(txt) > 8:
            txt = txt[:-2]
        tw = d.textlength(txt, font=fs)
        y = H - H // 34 - 34
        d.rectangle(((W - tw) / 2 - 14, y - 8, (W + tw) / 2 + 14, y + H // 34 + 12), fill=(20, 20, 22, 190))
        d.text((W / 2, y), txt, font=fs, fill=(255, 255, 255), anchor="ma")
    return np.asarray(im, np.uint8)


def write_animatic(table: Mapping, panel_images: Mapping[str, Image.Image], out: Path, *, audio: Path | None = None,
                   size: tuple[int, int] = SIZE, fps: float | None = None, ffmpeg: str | None = None,
                   timeout: float = 900.0) -> dict:
    """Encode the animatic MP4 (H.264 + AAC when ``audio``). Refuses to overwrite ``out``."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    exe = ffmpeg or find_ffmpeg()
    if not exe:
        raise RuntimeError("ffmpeg not found (PATH or imageio_ffmpeg)")
    fps = float(fps or table.get("fps") or 24)
    dur = float(table.get("duration") or 0)
    n = max(1, int(round(dur * fps)))
    W, H = size
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", f"{fps:g}", "-i", "-"]
    if audio:
        cmd += ["-i", str(audio)]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    if audio:
        cmd += ["-c:a", "aac", "-b:a", "160k", "-t", f"{n / fps:.3f}"]
    cmd.append(str(out))
    shots = list(table.get("shots") or [])
    bases: dict = {}
    a, b = np.empty((2, H, W, 3), np.float32)      # the crossfade's own two buffers (a fresh 11 MB each cost 3x more)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            creationflags=flags)
    si = 0
    try:
        for f in range(n):
            t = f / fps
            while si + 1 < len(shots) and shots[si + 1]["start_frame"] <= f:
                si += 1
            s = shots[si] if shots else {"id": "-", "panels": [], "start": 0, "end": dur}
            if si not in bases:
                bases[si] = [_base(panel_images.get(p["id"]), s, size) for p in s["panels"]] or [_base(None, s, size)]
                if len(bases[si]) == 2:
                    bases[si] = [x.astype(np.float32) for x in bases[si]]
            pair = bases[si]
            if len(pair) == 2:
                u = _smooth((t - s["start"]) / max(1e-6, s["end"] - s["start"]))
                np.multiply(pair[0], 1 - u, out=a)
                np.multiply(pair[1], u, out=b)
                a += b
                a += 0.5
                frame = a.astype(np.uint8)
            else:
                frame = pair[0]
            proc.stdin.write(_burn(frame, t, fps, s, size))
            if len(bases) > 3:                          # keep memory flat on long scenes
                for k in [k for k in bases if k < si - 1]:
                    bases.pop(k, None)
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        rc = proc.wait(timeout=timeout)
    except BaseException:
        proc.kill()
        raise
    proc.stderr.close()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}): {err.strip()[:400]}")
    return {"path": out, "frames": n, "fps": fps, "size": [W, H], "audio": bool(audio), "seconds": round(n / fps, 3)}


__all__ = ["write_animatic", "mix_lines", "find_ffmpeg"]
