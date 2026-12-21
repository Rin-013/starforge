"""Show-agnostic, audio-clock-driven spoken-word captions.

Rendering dependencies are loaded only when a CaptionOverlay is used.
"""
from starforge.captions.words import (
    compile_spoken_captions, visible_captions, verify_audio_hashes,
    display_units, srt_timestamp, revealed_layout,
)
from .overlay import CaptionOverlay

__all__ = ["CaptionOverlay", "compile_spoken_captions", "visible_captions",
           "verify_audio_hashes", "display_units", "srt_timestamp", "revealed_layout"]
