# Spoken-word captions

Words appear at their measured audio **end**, never at sentence start. Optional
nonnegative delay adds a small lag. Each speaker has a separate progressive row;
words accumulate within a page and pages replace each other without exposing the
next word. A completed page holds briefly before clearing. Layout is prepared once
per page so adding a word does not move earlier words between lines.

The package is show-agnostic. Speaker names, colours, fonts and page sizes come
from the caller/theme. Use `starforge.component("captions")` or import
`starforge.captions`. The studio compositor defaults to spoken-word mode; the old
proportional captions remain available only through explicit `--caption-mode legacy`.
Existing delivered media is preserved.

## Input contract

Use the audio build's timeline (`lines[].id/speaker/start/duration/text/audio_path`).
Word timestamps are relative to each isolated take, not a mixed overlapping track:

```json
{
  "schema_version": 1,
  "timebase": "line_relative_seconds",
  "method": "reviewed_word_alignment",
  "reviewed": true,
  "lines": {
    "line_001": {
      "audio_sha256": "<SHA256 of that exact WAV>",
      "text_sha256": "<SHA256 of approved UTF-8 line text>",
      "words": [
        {"word": "Hello,", "start": 0.12, "end": 0.42},
        {"word": "world.", "start": 0.48, "end": 0.85}
      ]
    }
  }
}
```

Audio/script hashes are checked on production file ingestion. Recognition must
match the approved words; the recognizer never supplies unapproved display text.
Missing timings, lexical mismatches, stale hashes and invalid timing ranges fail
explicitly. Timing estimation is not forced alignment or proof of audible word
boundaries. Listen/read-review alignments and keep `reviewed` truthful.

If `caption` differs from `text`, raw words are never used for display. A nonempty
override is revealed as a single safe label after the take; an empty override stays
hidden. For finer redaction timing, author reviewed display-specific timing data
rather than exposing the underlying line.

## Workflow

1. Finish the actual takes and the audio schedule.
2. Obtain per-word timings from the TTS engine or align each original WAV. The CLI
   `align` command optionally uses faster-whisper with an **existing project-local
   model directory** and `local_files_only=True`; it never downloads models or uses
   a paid API. That optional aligner/dependency/model is not bundled here.
3. Compile a new timeline with `python -m starforge.captions.words compile --timeline
   <timeline.json> --word-timings <words.json> --out <new-timeline.json>`. Paths stay
   within the workspace. The output file must not already exist.
4. Draw them on raw frames with `CaptionOverlay` (below). Already-captioned frames cannot be reused in
   spoken mode because their earlier text could disclose upcoming words.
5. Review the final audio/video, including overlaps, long words, silence and masks.

`CaptionOverlay.from_files(timeline_path, word_timings_path, theme=theme)` is the
in-process alternative. `draw_frame(rgb_frame, program_seconds)` modifies an RGB
numpy frame in place. Its clock is the **dialogue/program audio clock**. A replay
clip's source clock may pause, seek or change speed independently and must not drive
spoken captions.

Pillow and numpy are optional drawing dependencies. Pure caption compilation uses
the standard library. The default font is embedded in Pillow; an optional
`caption_font` must name a project-local file. No system font path is required.
Theme keys include `caption_speaker_labels`, `caption_speaker_colors`,
`caption_font_size`, `caption_page_chars`, `caption_page_words`, `caption_hold`.
