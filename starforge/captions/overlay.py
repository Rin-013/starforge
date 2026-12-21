"""Pillow/numpy overlay for replay/studio frames; uses program audio time."""
from __future__ import annotations

from functools import lru_cache
from io import BytesIO
import json

from starforge.captions.words import (
    compile_spoken_captions, local_path, revealed_layout, verify_audio_hashes, visible_captions,
)


class CaptionOverlay:
    """Progressive cue renderer. Never pass replay source time to draw_frame.

    Theme keys: caption_font (optional project-local file), caption_font_size
    (1080p reference pixels), caption_color, caption_background RGBA,
    caption_speaker_colors, caption_speaker_labels, caption_margin, caption_hold.
    """
    def __init__(self, cues, *, theme=None):
        self.cues = cues
        self.theme = dict(theme or {})
        for cue in cues:
            if not cue.get("progressive") or cue.get("timing") not in ("audio_word_end", "masked_override_line_end"):
                raise ValueError("CaptionOverlay requires compiled spoken-word cues")
        self._font_bytes = (local_path(self.theme["caption_font"]).read_bytes()
                            if self.theme.get("caption_font") else None)

    @classmethod
    def from_files(cls, timeline_path, word_timings_path=None, *, theme=None, delay=0.0):
        timeline = json.loads(local_path(timeline_path).read_text(encoding="utf-8"))
        timings = (json.loads(local_path(word_timings_path).read_text(encoding="utf-8"))
                   if word_timings_path else timeline.get("caption_word_timings"))
        if timings is None:
            raise ValueError("Spoken captions require audio-word timings")
        verify_audio_hashes(timeline, timings)
        config = theme or {}
        cues = compile_spoken_captions(timeline, timings, delay=delay,
            hold=config.get("caption_hold", .8), max_chars=config.get("caption_page_chars", 72),
            max_words=config.get("caption_page_words", 12))
        return cls(cues, theme=config)

    @lru_cache(maxsize=12)
    def _font(self, size):
        from PIL import ImageFont
        return (ImageFont.truetype(BytesIO(self._font_bytes), size=size) if self._font_bytes
                else ImageFont.load_default(size=size))

    @staticmethod
    def _wrap(draw, text, face, width):
        lines = []
        current = ""
        for word in text.split():
            trial = (current + " " + word).strip()
            if current and draw.textlength(trial, font=face) > width:
                lines.append(current)
                current = word
            else:
                current = trial
        return lines + ([current] if current else [])

    def draw_image(self, image, program_seconds):
        from PIL import Image, ImageDraw
        active = visible_captions(self.cues, float(program_seconds))
        if not active:
            return image.copy()
        w, h = image.size
        scale = min(w / 1920, h / 1080)
        margin = max(12, round(self.theme.get("caption_margin", 35) * scale))
        face = self._font(max(18, round(self.theme.get("caption_font_size", 34) * scale)))
        padding = max(8, round(14 * scale))
        line_height = round(face.size * 1.28)
        layer = Image.new("RGBA", image.size)
        draw = ImageDraw.Draw(layer)
        blocks = []
        for cue in active:
            label = self.theme.get("caption_speaker_labels", {}).get(cue["speaker"], cue["speaker"].upper())
            page = label + ": " + cue["page_text"]
            full_lines = self._wrap(draw, page, face, w - 2 * (margin + padding))
            lines = revealed_layout(full_lines, cue["visible_words"] + len((label + ":").split()))
            blocks.append((cue, lines, len(lines) * line_height + 2 * padding))
        total = sum(block[2] + padding for block in blocks) - padding
        if total + 2 * margin > h:
            raise ValueError("Caption rows do not fit; reduce caption page size/font")
        y = h - margin - total
        for cue, lines, height in blocks:
            draw.rounded_rectangle((margin, y, w - margin, y + height), radius=max(4, round(8 * scale)),
                fill=tuple(self.theme.get("caption_background", (12, 18, 28, 235))))
            color = self.theme.get("caption_speaker_colors", {}).get(cue["speaker"], self.theme.get("caption_color", "#F4F4F4"))
            for i, line in enumerate(lines):
                draw.text((margin + padding, y + padding + i * line_height), line, font=face, fill=color)
            y += height + padding
        return Image.alpha_composite(image.convert("RGBA"), layer).convert(image.mode)

    def draw_frame(self, frame, program_seconds):
        """Draw onto an RGB numpy frame in place and return it."""
        import numpy as np
        from PIL import Image
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Caption frames must be RGB uint8 [H,W,3]")
        frame[:] = np.asarray(self.draw_image(Image.fromarray(frame), program_seconds))
        return frame
