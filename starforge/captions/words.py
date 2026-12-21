"""Progressive captions: a word becomes visible only at/after its audio end.

Word timings are per isolated line WAV, in seconds relative to that take. Display
uses the approved script, never unreviewed recognizer text. No proportional timing
fallback is provided. Alignment estimates still need listening/reading review.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import unicodedata

from starforge.project import ROOT


def _seconds(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {label}: {value}")
    return float(value)


def _normalized(word):
    return "".join(c for c in unicodedata.normalize("NFKC", word).casefold() if c.isalnum())


def display_units(text):
    """Keep punctuation with spoken words, retaining approved spelling/case."""
    result = []
    leading = []
    for token in text.split():
        if _normalized(token):
            result.append(" ".join(leading + [token]))
            leading = []
        elif result:
            result[-1] += " " + token
        else:
            leading.append(token)
    if leading:
        raise ValueError("Caption contains punctuation without a spoken word")
    return result


def _pages(units, max_chars, max_words):
    pages = []
    page = []
    for unit in units:
        if page and (len(page) >= max_words or len(" ".join(page + [unit])) > max_chars):
            pages.append(page)
            page = []
        page.append(unit)
    if page:
        pages.append(page)
    return pages


def compile_spoken_captions(timeline, timings, *, delay=0.0, hold=0.8,
                             max_chars=72, max_words=12):
    """Return legacy-compositor-compatible progressive cues with stable page data.

    timings = {schema_version: 1, timebase: 'line_relative_seconds', lines:
               {line_id: {words: [{word, start, end}], ...}}}
    A changed `caption` override is revealed atomically after the line, never by
    falling back to its raw dialogue. Empty overrides stay hidden. Same-speaker
    turns replace the prior display at their first revealed word.
    """
    delay = _seconds(delay, "caption delay")
    hold = _seconds(hold, "caption hold")
    if type(max_chars) is not int or max_chars < 1 or type(max_words) is not int or max_words < 1:
        raise ValueError("Invalid caption page limits")
    if timings.get("schema_version") != 1 or timings.get("timebase") != "line_relative_seconds":
        raise ValueError("Expected v1 line_relative_seconds word timing document")
    entries = timings.get("lines")
    if not isinstance(entries, dict):
        raise ValueError("Word timings need lines keyed by stable line id")
    turns = []
    ids = set()
    for line in timeline["lines"]:
        line_id = line["id"]
        if line_id in ids:
            raise ValueError(f"Duplicate caption line id: {line_id}")
        ids.add(line_id)
        start = _seconds(line["start"], "line start")
        duration = _seconds(line["duration"], "line duration")
        speaker = line["speaker"]
        text = line.get("caption", line["text"])
        if not isinstance(text, str):
            raise ValueError(f"Caption must be text: {line_id}")
        if not text.strip():
            continue
        if "caption" in line and text != line["text"]:
            reveal = start + duration + delay
            turns.append([dict(start=reveal, end=reveal + hold, speaker=speaker, text=text,
                               line_id=line_id, progressive=True, page_text=text,
                               visible_words=len(text.split()), timing="masked_override_line_end")])
            continue
        entry = entries.get(line_id)
        if not isinstance(entry, dict):
            raise ValueError(f"Missing word timings for {line_id}; sentence-proportional fallback is disabled")
        text_hash = hashlib.sha256(line["text"].encode("utf-8")).hexdigest()
        if entry.get("text_sha256", text_hash) != text_hash:
            raise ValueError(f"Stale script alignment: {line_id}")
        units = display_units(text)
        words = entry.get("words")
        if not isinstance(words, list) or len(words) != len(units):
            raise ValueError(f"Word count mismatch for {line_id}")
        ends = []
        previous = 0.0
        for unit, word in zip(units, words):
            word_start = _seconds(word["start"], "word start")
            word_end = _seconds(word["end"], "word end")
            if word_start < previous or word_end <= word_start or word_end > duration:
                raise ValueError(f"Invalid/overlapping word timings for {line_id}")
            if _normalized(word.get("word", "")) != _normalized(unit):
                raise ValueError(f"Script/recognizer mismatch for {line_id}: {unit!r}")
            previous = word_end
            ends.append(start + word_end + delay)
        cues = []
        index = 0
        for page in _pages(units, max_chars, max_words):
            page_text = " ".join(page)
            for count in range(1, len(page) + 1):
                prefix = " ".join(page[:count])
                cues.append(dict(start=ends[index], end=0.0, speaker=speaker, text=prefix,
                                 line_id=line_id, progressive=True, page_text=page_text,
                                 visible_words=len(prefix.split()), timing="audio_word_end"))
                index += 1
        for i, cue in enumerate(cues):
            cue["end"] = cues[i + 1]["start"] if i + 1 < len(cues) else start + duration + delay + hold
        if cues:
            turns.append(cues)
    turns.sort(key=lambda cues: (cues[0]["start"], cues[0]["line_id"]))
    for i, cues in enumerate(turns):
        speaker = cues[0]["speaker"]
        next_turn = next((c[0]["start"] for c in turns[i + 1:] if c[0]["speaker"] == speaker), math.inf)
        for cue in cues:
            cue["end"] = min(cue["end"], next_turn, timeline.get("credits_start", math.inf))
    return sorted((cue for turn in turns for cue in turn if cue["end"] > cue["start"]),
                  key=lambda cue: (cue["start"], cue["speaker"], cue["line_id"]))


def srt_timestamp(seconds):
    """Round upward so subtitle millisecond quantization never reveals early."""
    ms = math.ceil(_seconds(seconds, "subtitle timestamp") * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def revealed_layout(full_lines, visible_words):
    """Reveal prefixes in a pre-wrapped page, retaining blank future line slots."""
    result = []
    remaining = visible_words
    for line in full_lines:
        words = line.split()
        result.append(" ".join(words[:max(0, remaining)]))
        remaining = max(0, remaining - len(words))
    return result


def visible_captions(cues, time):
    """Pure playback query, including independently timed overlapping speakers."""
    time = _seconds(time, "playback time")
    return sorted((cue for cue in cues if cue["start"] <= time < cue["end"]),
                  key=lambda cue: (cue["speaker"], cue["line_id"]))


def local_path(value):
    path = Path(value)
    path = path if path.is_absolute() else ROOT / path
    if not path.is_relative_to(ROOT):
        raise ValueError("Caption path outside project")
    cursor = ROOT
    for part in path.relative_to(ROOT).parts:
        if part in ("..", "."):
            raise ValueError("Caption path traversal")
        cursor /= part
        if not cursor.resolve().is_relative_to(ROOT):
            raise ValueError("Caption link outside project")
    return path


def verify_audio_hashes(timeline, timings):
    """Production gate: alignments must identify the exact approved take bytes."""
    for line in timeline["lines"]:
        if not line.get("caption", line["text"]).strip():
            continue
        if "caption" in line and line["caption"] != line["text"]:
            continue
        entry = timings.get("lines", {}).get(line["id"], {})
        audio = line.get("audio_path", line.get("audio"))
        if not audio or not entry.get("audio_sha256") or not entry.get("text_sha256"):
            raise ValueError(f"Missing audio/script provenance for {line['id']}")
        digest = hashlib.sha256(local_path(audio).read_bytes()).hexdigest()
        if digest != entry["audio_sha256"]:
            raise ValueError(f"Stale audio alignment for {line['id']}")


def align_timeline(timeline, model_dir):
    """Offline per-take Whisper timing, fail on lexical mismatch; no model download.

    This is ASR timestamp estimation, not guaranteed forced alignment. It returns
    unreviewed estimates; unsupported wording must be manually aligned/reviewed.
    """
    from faster_whisper import WhisperModel
    model = WhisperModel(str(local_path(model_dir)), device="cpu", compute_type="int8",
                         local_files_only=True)
    entries = {}
    for line in timeline["lines"]:
        if not line.get("caption", line["text"]).strip():
            continue
        if "caption" in line and line["caption"] != line["text"]:
            continue
        path = local_path(line.get("audio_path", line.get("audio", "")))
        raw = path.read_bytes()
        segments, _ = model.transcribe(str(path), language="en", word_timestamps=True,
                                       vad_filter=False, condition_on_previous_text=False)
        words = [dict(word=w.word.strip(), start=w.start, end=w.end)
                 for segment in segments for w in (segment.words or []) if w.word.strip()]
        entries[line["id"]] = dict(words=words, audio_sha256=hashlib.sha256(raw).hexdigest(),
            text_sha256=hashlib.sha256(line["text"].encode("utf-8")).hexdigest())
    result = dict(schema_version=1, timebase="line_relative_seconds", lines=entries,
                  method="faster_whisper_word_timestamps", reviewed=False)
    compile_spoken_captions(timeline, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["align", "compile"])
    parser.add_argument("--timeline", required=True)
    parser.add_argument("--word-timings")
    parser.add_argument("--model-dir")
    parser.add_argument("--out", required=True, help="New file; existing outputs are never overwritten")
    parser.add_argument("--delay", type=float, default=0)
    args = parser.parse_args()
    timeline = json.loads(local_path(args.timeline).read_text(encoding="utf-8"))
    if args.command == "align":
        if not args.model_dir:
            parser.error("align requires an existing project-local --model-dir")
        output = align_timeline(timeline, args.model_dir)
    else:
        if not args.word_timings:
            parser.error("compile requires --word-timings")
        timings = json.loads(local_path(args.word_timings).read_text(encoding="utf-8"))
        verify_audio_hashes(timeline, timings)
        output = dict(timeline)
        output["captions"] = compile_spoken_captions(timeline, timings, delay=args.delay)
        output["caption_mode"] = "spoken_words"
        output["caption_word_timings"] = timings
        output["caption_timing_reviewed"] = timings.get("reviewed") is True
    path = local_path(args.out)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, ensure_ascii=False)
    print(path)


if __name__ == "__main__":
    main()
