# starforge.edit — rundown → finished episode

Frame-accurate episode assembler. A JSON **rundown** lists media clips and stills in order, the
transitions between them, and the audio targets; `assemble` streams the program to FFmpeg and
writes an H.264/AAC mp4 with embedded chapters, a YouTube chapter list and a JSON report.

```
python -m starforge.edit.assemble rundown.json out.mp4 [--workers N] [--crf 18] [--preset medium]
python -m starforge.edit.assemble rundown.json --validate-only
```

`--validate-only` is a full dry run (`check_rundown`): schema and paths, then it probes every clip,
still and sting and reports everything `assemble` would reject (an `out` past the clip end, a dip
or sting that does not fit, overlapping transitions, unreadable media), without encoding.

```python
from starforge.edit import assemble, validate_rundown
report = assemble("episode/rundown.json", "renders/ep01.mp4")
```

## Rundown (schema_version 1)

```json
{ "schema_version": 1, "width": 1920, "height": 1080, "fps": 30, "background": "#101B2C",
  "audio": {"rate": 48000, "target_lufs": -16.0, "true_peak_db": -1.0, "fade_ms": 6},
  "items": [
    {"id": "open", "type": "media", "path": "clips/open.mp4", "in": 0, "out": null, "chapter": "Open", "gain_db": 0},
    {"id": "seg1", "type": "media", "path": "clips/seg1.mov", "in": 1.5, "out": 9.0, "chapter": "The Incident"},
    {"id": "card", "type": "still", "path": "cards/title.png", "duration": 2.0, "chapter": null, "audio": null}
  ],
  "transitions": [
    {"between": ["open", "seg1"], "type": "cut"},
    {"between": ["seg1", "card"], "type": "dip", "frames": 8, "color": "#101B2C"},
    {"between": ["x", "y"], "type": "sting", "video": "stings/whip/", "audio": "stings/whip.wav", "cut_frame": 12, "gain_db": 0}
  ] }
```

* Relative paths resolve against the rundown's folder, then the studio root (the first parent
  holding `shows/registry.json`; the rundown folder if there is none).
* `validate_rundown(d, base_dir=...)` returns a normalised copy or raises
  `ValidationError(problems)` listing **every** problem. Problems that need the media (an `out`
  past the clip's end, a dip longer than its items, a `cut_frame` past the sting) are collected the
  same way when `assemble` (or `check_rundown`) probes the inputs, before anything is written.
  This includes transitions whose spans overlap (e.g. dips on both sides of an item shorter than
  the two halves): they would stack on the same frames, so they are rejected.

## Semantics

| | |
|---|---|
| Timeline | integer frames at `fps`; items are laid end to end; transitions never change the length |
| Media | output frame *k* of an item shows the source frame whose PTS is nearest `in + k/fps` (ties → earlier), clamped to the frames inside `[in, out)` (a low-fps source never flashes the frame at `out`), via `starforge.replay.clip.Clip`, so VFR and other-fps sources are retimed by source time |
| Colour | YUV is converted with the source's own matrix and range tags (BT.709 / BT.601 / …; untagged sources: BT.709 at ≥ 720 lines, BT.601 below), so BT.709 material and re-assembled output keep their colours |
| Sizes | letterboxed (fit, centred) on `background` by **display** size: sample aspect ratio applied (anamorphic 1440×1080 → 16:9) and display-matrix rotation applied (phone portrait clips come out upright, pillarboxed); never stretched. Alpha (PNG stills, stings) is scaled premultiplied, so transparent pixels do not darken edges |
| cut | hard cut (also the default for adjacent items with no transition listed) |
| dip | last `frames//2` of A fade to `color` (default `background`), first `frames - frames//2` of B fade from it; A's last and B's first frame are solid colour |
| sting | sting frame `cut_frame` lands on B's first frame. A PNG directory plays one frame per program frame; a video sting is retimed by its own PTS like media (a 60 fps or VFR sting plays at real speed and stays in sync with its audio; `cut_frame` is a sting frame index whose *time* lands on the cut; the report says `retimed`). RGBA PNG directory or video with alpha (qtrle/ProRes 4444/PNG-in-mov…) is alpha-composited; opaque video replaces the frame. Frames that would fall outside the program are clipped and listed in the report |
| Audio | each item's audio (silence if none) resampled to `rate`, placed sample-accurately at its first frame (`round(frame·rate/fps)`), `gain_db` applied, equal-power (sin/cos) fades of `fade_ms` wherever the audio starts or stops: the item edges, and inside the item when its audio is shorter than it. Standalone audio files (still audio, sting audio) start at their own presentation start, so MP3/AAC encoder delay is not added. Sting audio t=0 is placed at sting video t=0 |
| Loudness | EBU R128 measured with FFmpeg `ebur128` (integrated + true peak); gain to `target_lufs` (secant-refined), then an O(n) look-ahead limiter (5 ms attack, 25 ms hold) under `true_peak_db`. The mix is then encoded to AAC and the **encoded** true peak is measured; on overshoot the limiter threshold is lowered and the audio re-encoded. When the material cannot reach the target under the ceiling (more gain only feeds the limiter) the closest, least-limited pass is used and `report["loudness_warnings"]` says so (the CLI prints them) |
| Output | libx264 yuv420p (BT.709 matrix, tagged bt709/tv), AAC 192k 48 kHz stereo (encoded and peak-checked first, muxed with `-c:a copy`), `+faststart`, chapters from ffmetadata |

Chapters start at the item's first output frame (for a sting-in item that is the sting's cut
frame). `<out>.chapters.txt` uses YouTube description format (`00:00 Open`); the report warns when
YouTube's rules (first chapter at 00:00, ≥ 3 chapters, ≥ 10 s each) are not met.

## Outputs and safety

* Refuses to overwrite `out`, `<out>.report.json` or `<out>.chapters.txt` (`FileExistsError`).
  The mp4 is encoded to `<stem>.partial.mp4` and renamed when complete; intermediates (mix WAV,
  ffmetadata) live in a temporary directory.
* `<out>.report.json`: frame map per item (output start/end frame, source in/out, source frames
  used, coded and display size, rotation, sample aspect ratio, letterboxing), transitions (sting
  fps / retiming), clipped sting frames, loudness before / after mix / per encode pass / after
  output plus `loudness_warnings`, the FFmpeg commands (video and audio), sha256 of every input
  (a PNG directory hashes its sorted frames), timing and real-time factor.
* If anything fails mid-encode (a bad sting frame, a decode error, Ctrl-C), the original error
  propagates, the partial mp4 is removed and the temp directory is cleaned up. Every PNG in a
  sting directory is header-checked during planning.
* Video is streamed as raw rgb24 over stdin through a bounded queue (a writer thread overlaps
  encoding with decoding); only the audio is held in memory: the float32 stereo mix
  (~23 MB per minute at 48 kHz) plus its limited copy while normalising, so about 46 MB per minute
  at peak (~2.8 GB for an hour).

## Tests

`tests/starforge/test_assemble.py` (synthetic barcode clips from `starforge.replay.fixtures`):
frame-exact cuts with trims and 25→30 fps retiming, dips, PNG / alpha-video / opaque stings with
clipping, chapters, click-free boundaries, loudness and limiter, overwrite refusal, collected
validation errors, 4:3 pillarboxing; plus review regressions: BT.709 colour across two
generations, `[in, out)` clamping for a 10 fps source, premultiplied alpha scaling (no halo),
anamorphic SAR, display-matrix rotation, 60 fps sting retiming, overlapping-transition rejection,
`--validate-only` media checks, error propagation and temp cleanup, corrupt sting PNG, fades where
short audio ends, MP3 encoder delay, encoded true-peak enforcement and loudness warnings.
