"""Render a replay program (clip + validated events + theme) to video.

Layouts (same timeline, same clip state, same annotation data):
  * ``fullscreen``  16:9 broadcast frame, footage letterboxed into the frame
  * ``portrait``    9:16 Short: footage in a band, reframed by ``reframe`` crop events
  * ``monitor``     the studio replay-wall texture (no lower thirds / score cards)

Program JSON:
  {"schema_version": 1, "show": "<show_id>", "clip": {"id": "...", "path": "..."},
   "duration": 20.0, "start_source": 0, "autoplay": true,
   "cues": {"timeline": "<audio timeline.json>", "words": true},     # optional
   "dialogue_wav": "<mix.wav>",                                       # optional
   "events": [...]}
"""
from __future__ import annotations

import json
import subprocess
import time
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

from starforge.broadcast.graphics import Graphics
from starforge.replay import audio as audio_mod
from starforge.replay.clip import Clip, load_audio, sha256_file
from starforge.replay.cues import load_cue_table
from starforge.replay.timeline import Timeline, validate_events
from starforge.telestrator.draw import Viewport, fit_rect, render_drawings

from starforge.project import ROOT

LAYOUTS = {
    "fullscreen": {"area": (0.0, 0.0, 1.0, 1.0), "ui_scale": None, "graphics": True},
    "portrait": {"area": (0.0, 0.2, 1.0, 0.5625), "ui_scale": 0.7, "graphics": True, "chrome_area": True},
    "monitor": {"area": (0.0, 0.0, 1.0, 1.0), "ui_scale": None, "graphics": False},
}


def _hex_rgb(h: str) -> tuple[int, int, int]:
    return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)


def _path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def default_crop(src_w: int, src_h: int, area_px: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Centered crop matching the area's aspect (used only until a reframe event says otherwise)."""
    aw, ah = area_px[2], area_px[3]
    target = aw / ah
    src = src_w / src_h
    if abs(target - src) < 1e-3:
        return (0.0, 0.0, 1.0, 1.0)
    if target < src:  # area narrower than source: crop width
        cw = target / src
        return ((1 - cw) / 2, 0.0, cw, 1.0)
    ch = src / target
    return (0.0, (1 - ch) / 2, 1.0, ch)


class ProgramRenderer:
    def __init__(self, program: dict, *, theme: dict, presenters: dict | None = None,
                 layout: str = "fullscreen", size=(1920, 1080), fps: int = 30,
                 speeds=(0.25, 0.5, 1, 2), audio_policy: dict | None = None, chrome: bool = True):
        self.program = program
        self.layout_name = layout
        self.layout = LAYOUTS[layout]
        self.W, self.H = size
        self.fps = fps
        self.theme = theme
        self.presenters = presenters or {}
        self.audio_policy = audio_policy or {}
        self.chrome = chrome  # replay bug / status tag / transport bar
        self.clip = Clip(_path(program["clip"]["path"]))
        events = program["events"]
        self.cue_table = None
        word_edge='end'
        if program.get("cues"):
            cues=program['cues']
            self.cue_table = load_cue_table(_path(cues["timeline"]), with_words=bool(cues.get("words")),
                word_timings_path=_path(cues['word_timings']) if cues.get('word_timings') else None,studio_only=True)
            word_edge=cues.get('word_edge','end' if cues.get('word_timings') else 'start')
        from starforge.telestrator.sync import compile_word_events
        events = compile_word_events(events,self.cue_table or {},word_edge=word_edge)
        self.events = validate_events(events, clip_duration=float(self.clip.duration), speeds=speeds)
        self.timeline = Timeline(self.events, self.clip.frame_times, self.clip.duration,
                                 start_source=Fraction(str(program.get("start_source", 0))),
                                 autoplay=program.get("autoplay", True))
        last = max([float(e["at"]) for e in self.events] + [0.0])
        self.duration = float(program.get("duration", last + 3.0))
        ax, ay, aw, ah = self.layout["area"]
        self.area_px = (ax * self.W, ay * self.H, aw * self.W, ah * self.H)
        ui = self.layout["ui_scale"] or min(self.W / 1920, self.H / 1080)
        self.gfx = Graphics(theme, ui_scale=ui)
        self.ui_scale = ui
        self.crop0 = tuple(program.get("crop", default_crop(self.clip.width, self.clip.height, self.area_px)))
        self.bg = np.empty((self.H, self.W, 3), np.uint8)
        self.bg[:] = _hex_rgb(theme.get("navy", "#101B2C"))
        self._content_cache: dict = {}
        # optional progressive captions (starforge.captions): drawn on the PROGRAM clock, so a slowed
        # replay never reveals future dialogue. program["captions"] = {"timeline", "word_timings", "delay"}
        self.captions = None
        cap = program.get("captions")
        if cap:
            from starforge.captions import CaptionOverlay
            self.captions = CaptionOverlay.from_files(_path(cap["timeline"]),
                                                      _path(cap["word_timings"]) if cap.get("word_timings") else None,
                                                      theme=theme, delay=float(cap.get("delay", 0.0)))

    # -- frame assembly ---------------------------------------------------------------------------
    def content_rect(self, crop) -> tuple[float, float, float, float]:
        cw, ch = crop[2] * self.clip.width, crop[3] * self.clip.height
        return fit_rect(cw, ch, self.area_px)

    def frame_at(self, n: int) -> tuple[np.ndarray, object, Viewport]:
        t = Fraction(n, self.fps)
        pb = self.timeline.playback(t)
        crop = self.timeline.crop(t, self.crop0)
        rect = self.content_rect(crop)
        vp = Viewport(rect, crop)
        frame = self.bg.copy()
        key = (pb.frame_index, tuple(round(c, 5) for c in crop), tuple(round(r, 2) for r in rect))
        content = self._content_cache.get(key)
        if content is None:
            src = self.clip.frame(pb.frame_index)
            sx0, sy0 = int(round(crop[0] * self.clip.width)), int(round(crop[1] * self.clip.height))
            sx1 = int(round((crop[0] + crop[2]) * self.clip.width))
            sy1 = int(round((crop[1] + crop[3]) * self.clip.height))
            roi = src[sy0:sy1, sx0:sx1]
            w, h = max(1, int(round(rect[2]))), max(1, int(round(rect[3])))
            interp = cv2.INTER_AREA if w < roi.shape[1] else cv2.INTER_CUBIC
            content = cv2.resize(roi, (w, h), interpolation=interp)
            if len(self._content_cache) > 8:
                self._content_cache.clear()
            self._content_cache[key] = content
        x, y = int(round(rect[0])), int(round(rect[1]))
        h, w = content.shape[:2]
        frame[y:y + h, x:x + w] = content[: self.H - y, : self.W - x]
        render_drawings(frame, self.timeline.drawings(t), vp, scale=self.ui_scale, theme={
            "label_fg": self.theme.get("navy", "#101B2C"), "label_accent": self.theme.get("navy", "#101B2C"),
            "font": self.theme.get("font", "C:/Windows/Fonts/bahnschrift.ttf")})
        graphics = self.timeline.graphics(t) if self.layout["graphics"] else []
        self.gfx.draw_frame(frame, playback=pb if self.chrome else None, clip_duration=float(self.clip.duration),
                            graphics=graphics, presenters=self.presenters,
                            show_transport=self.layout_name != "monitor",
                            chrome_area=self.area_px if self.layout.get("chrome_area") else None)
        if self.captions is not None and self.layout_name != "monitor":
            self.captions.draw_frame(frame, float(t))
        return frame, pb, vp

    # -- output ------------------------------------------------------------------------------------
    def render(self, out_path: str | Path, *, audio: bool = True, crf: int = 18, frame_hook=None,
               write_frames_dir: str | Path | None = None) -> dict:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            raise FileExistsError(f"refusing to overwrite {out_path}")
        nframes = int(round(self.duration * self.fps))
        wav = None
        if audio:
            src_audio = load_audio(self.clip.path) if self.clip.has_audio else None
            dialogue_track, intervals = None, []
            if self.program.get("dialogue_wav"):
                d, sr = sf.read(str(_path(self.program["dialogue_wav"])), dtype="float32", always_2d=True)
                if sr != audio_mod.SR:
                    raise ValueError(f"dialogue wav must be {audio_mod.SR} Hz, got {sr}")
                dialogue_track = d if d.shape[1] == 2 else np.repeat(d[:, :1], 2, axis=1)
            if self.cue_table:
                intervals = [(v["start"], v["end"]) for v in self.cue_table.values()]
            track = audio_mod.build_source_audio(self.timeline, src_audio, duration=self.duration, fps=self.fps,
                                                 policy=self.audio_policy, dialogue=intervals)
            if dialogue_track is not None:
                track = audio_mod.mix(track, dialogue_track[: len(track)])
            wav = out_path.with_suffix(".audio.wav")
            sf.write(str(wav), track, audio_mod.SR, subtype="PCM_16")
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{self.W}x{self.H}", "-r", str(self.fps), "-i", "-"]
        if wav:
            cmd += ["-i", str(wav)]
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-movflags", "+faststart"]
        if wav:
            cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd += [str(out_path)]
        t0 = time.time()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        frames_dir = Path(write_frames_dir) if write_frames_dir else None
        if frames_dir:
            frames_dir.mkdir(parents=True, exist_ok=False)
        try:
            for n in range(nframes):
                frame, pb, vp = self.frame_at(n)
                if frame_hook:
                    frame_hook(n, frame, pb, vp)
                if frames_dir:
                    cv2.imwrite(str(frames_dir / f"{n:05d}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                proc.stdin.write(frame.tobytes())
        finally:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg encode failed")
        elapsed = time.time() - t0
        studio = self.timeline.studio_track()
        report = {
            "output": str(out_path), "layout": self.layout_name, "size": [self.W, self.H], "fps": self.fps,
            "frames": nframes, "duration": self.duration, "render_seconds": round(elapsed, 2),
            "clip": {**self.clip.info(), "id": self.program["clip"].get("id"), "sha256": sha256_file(self.clip.path)},
            "events": len(self.events), "studio_cues": len(studio), "audio": bool(wav),
        }
        out_path.with_suffix(".report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if studio:
            out_path.with_suffix(".studio_cues.json").write_text(json.dumps(studio, indent=2), encoding="utf-8")
        return report
