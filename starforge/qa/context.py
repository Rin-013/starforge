"""What the gates share: the scene with its resolved times and inputs, lazily read audio, and small helpers."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

from starforge.project import ROOT

LIPSYNC_CACHE = ROOT / "output" / ".starforge" / "lipsync"
FULL_SCALE = 32767.0 / 32768.0
BEAT_TRACKS = ("sfx", "replay", "broll", "graphics", "props", "events", "motion", "gestures", "camera")
# A gap is excused only by an authored beat: entries with "auto": true (planner nods, gaze, blinks) never
# excuse dead air, so plan_performance cannot hide silence the audio really has (review P1).
GROUP_ACTORS = ("*listeners", "*all", "*speaker")
DEFAULT_GESTURE_HOLD = 0.6
_WORD_RE = re.compile(r"[\w]+(?:['’][\w]+)*", re.UNICODE)
_HEAD_RE = {k: re.compile(rb'"' + k.encode() + rb'"\s*:\s*"([^"]*)"') for k in ("schema", "wav_sha256", "line_id")}
_FPS_RE = re.compile(rb'"frames_fps"\s*:\s*(\d+)')


def _iss(code: str, path: str, message: str, *, got: Any = None, fix: list | None = None, auto: bool = False,
         did_you_mean: list | None = None) -> dict:
    from starforge.validate.issues import make
    return make(code, path, message, got=got, fix=fix, auto_fixable=auto, did_you_mean=did_you_mean,
                replace_with_match=False, source="starforge.qa").to_dict()


def _esc(s: Any) -> str:
    return str(s).replace("~", "~0").replace("/", "~1")


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _shift_ref(ref: Any, delta: float) -> Any:
    """``ref`` moved by ``delta`` seconds, keeping its anchor ("L3.start+1" -> "L3.start+1.4"); None if not possible."""
    import dataclasses
    from starforge.spec import timeref as tr
    try:
        r = tr.parse(ref)
    except Exception:
        return None
    if r.kind == "seconds":
        return round(max(0.0, (r.seconds or 0.0) + delta), 3)
    if r.word_index is not None:
        return None
    return dataclasses.replace(r, offset=round(r.offset + delta, 3)).text()


def _entry_at(doc: Mapping | None, pointer: str) -> Any:
    """The scene object that owns a time-ref pointer such as /tracks/gestures/3/at (None if absent)."""
    node: Any = doc
    for part in pointer.split("/")[1:-1]:
        if isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        elif isinstance(node, Mapping):
            node = node.get(part)
        else:
            return None
    return node


def _merge_spans(spans) -> list[list[float]]:
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + 1e-6:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _section_of(issue: Mapping) -> str | None:
    ref = issue.get("allowed_ref")
    return ref.rsplit("/", 1)[-1] if isinstance(ref, str) and "#/" in ref else None


# ------------------------------------------------------------------------------------------ context
class Ctx:
    """Everything the gates share: the scene, resolved times, inputs and lazily read audio."""

    def __init__(self, doc: dict | None, *, scene_path: str | None, assembled: Path | None, mix: Path | None,
                 visemes: Mapping[str, Path] | None, root: Path, lipsync_cache: Path | None):
        self.doc = doc if isinstance(doc, dict) else None
        self.scene_path = scene_path
        self.assembled, self.mix = assembled, mix
        self.visemes_arg = dict(visemes or {})
        self.root = root
        self.lipsync_cache = lipsync_cache
        fps = self.doc.get("fps") if self.doc else None
        self.fps = fps if isinstance(fps, int) and not isinstance(fps, bool) and fps > 0 else 24
        self.lines: list[tuple[int, dict]] = [(i, ln) for i, ln in enumerate((self.doc or {}).get("lines") or [])
                                              if isinstance(ln, dict) and isinstance(ln.get("id"), str)]
        self.line_index = {ln["id"]: i for i, ln in self.lines}
        self.table: dict = {}
        self.estimated = True
        self.times: dict[str, float] = {}
        if self.doc is not None and self.lines:
            from starforge.validate.scene import _cue_table, _resolve_all
            self.table, self.estimated, _end = _cue_table(self.doc)
            self.times = _resolve_all(self.doc, self.table)
        self.scene_mix: Path | None = None    # set when a gate measured the scene's own (pre-master) audio.mix
        self._audio: dict[str, tuple] = {}
        self._sha: dict[str, str] = {}
        self._line_visemes: dict | None = None
        self._cache_index: dict | None = None

    # ---- naming
    def rel(self, p: Path | None) -> str | None:
        if p is None:
            return None
        try:
            return p.resolve().relative_to(self.root).as_posix()
        except ValueError:
            return str(p)

    @property
    def timing(self) -> str | None:
        if not self.lines:
            return None
        return "estimated" if self.estimated else "audio"

    # ---- audio
    def sha256(self, p: Path) -> str:
        key = str(p)
        if key not in self._sha:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            self._sha[key] = h.hexdigest()
        return self._sha[key]

    def samples(self, p: Path):
        """(float32 array [frames, channels], sample rate). soundfile first, PyAV for containers."""
        key = str(p)
        if key not in self._audio:
            self._audio[key] = _read_samples(p)
        return self._audio[key]

    def line_audio(self, i: int, ln: dict) -> tuple[Path | None, str | None, dict | None]:
        """(path, rel, issue) for a line's timing.audio; (None, None, None) when the line has no audio."""
        timing = ln.get("timing") if isinstance(ln.get("timing"), dict) else {}
        rel = timing.get("audio")
        if not isinstance(rel, str) or not rel:
            return None, None, None
        from starforge.validate.paths import inside
        p = inside(rel, self.root)
        ptr = f"/lines/{i}/timing/audio"
        if p is None:
            return None, rel, _iss("E_PATH_OUTSIDE_STUDIO", ptr, f"line {ln['id']!r} audio {rel!r} is outside the "
                                   "studio folder", got=rel)
        if not p.is_file():
            return None, rel, _iss("E_QA_AUDIO_MISSING", ptr, f"line {ln['id']!r} audio {rel!r} does not exist "
                                   "(re-run the audio stage)", got=rel)
        return p, rel, None

    # ---- visemes
    def cache_index(self) -> dict[str, list[tuple[Path, str | None, int | None]]]:
        """wav_sha256 -> [(visemes path, line_id, frames_fps)] from the lip-sync cache (file heads only)."""
        if self._cache_index is None:
            idx: dict = {}
            d = self.lipsync_cache
            if d is not None and d.is_dir():
                for p in sorted(d.glob("*.json")):
                    try:
                        with open(p, "rb") as f:
                            head = f.read(1024)
                    except OSError:
                        continue
                    m = {k: rx.search(head) for k, rx in _HEAD_RE.items()}
                    if not m["schema"] or m["schema"].group(1) != b"starforge.visemes/1" or not m["wav_sha256"]:
                        continue
                    fps = _FPS_RE.search(head)
                    idx.setdefault(m["wav_sha256"].group(1).decode(), []).append(
                        (p, m["line_id"].group(1).decode() if m["line_id"] else None,
                         int(fps.group(1)) if fps else None))
            self._cache_index = idx
        return self._cache_index

    def line_visemes(self) -> dict[str, dict]:
        """Per line with audio: {index, wav, wav_rel, issues[], visemes, doc, source, duration, ...}."""
        if self._line_visemes is not None:
            return self._line_visemes
        out: dict[str, dict] = {}
        for i, ln in self.lines:
            lid = ln["id"]
            wav, rel, problem = self.line_audio(i, ln)
            if rel is None:
                continue
            rec: dict = {"index": i, "wav": wav, "wav_rel": rel, "issues": [], "doc": None, "visemes": None,
                         "source": None}
            out[lid] = rec
            if problem:
                rec["issues"].append(problem)
                continue
            try:
                data, sr = self.samples(wav)
                rec["wav_duration"] = data.shape[0] / float(sr)
            except Exception as e:  # unreadable audio is a finding, not a crash
                rec["issues"].append(_iss("E_QA_AUDIO_UNREADABLE", f"/lines/{i}/timing/audio",
                                          f"line {lid!r} audio {rel!r} cannot be decoded: {e}", got=rel))
                continue
            sha = self.sha256(wav)
            call = {"tool": "lipsync", "arguments": {"wav": rel, "text": ln.get("text"), "line_id": lid,
                                                     "fps": self.fps}}
            rec["fix_call"] = call
            vp, source = self.visemes_arg.get(lid), "argument"
            if vp is None:
                source = "cache"
                cands = self.cache_index().get(sha, [])
                cands = sorted(cands, key=lambda c: (c[1] != lid, c[2] != self.fps, c[0].name))
                vp = cands[0][0] if cands else None
            if vp is None:
                rec["issues"].append(_iss(
                    "E_QA_VISEMES_MISSING", f"/lines/{i}",
                    f"line {lid!r} has audio ({rel}) but no visemes: none passed for it and none in the lip-sync "
                    f"cache for this WAV; call lipsync(wav={rel!r}, text=..., line_id={lid!r}, fps={self.fps})",
                    got=lid))
                continue
            rec["visemes"], rec["source"] = vp, source
            try:
                doc = json.loads(Path(vp).read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                rec["issues"].append(_iss("E_QA_VISEMES_INVALID", f"/lines/{i}", f"line {lid!r} visemes "
                                          f"{self.rel(Path(vp))} cannot be read: {e}", got=self.rel(Path(vp))))
                continue
            from starforge.lipsync import validate_visemes
            bad = validate_visemes(doc) if isinstance(doc, dict) else [{"message": "not a JSON object"}]
            if bad:
                rec["issues"].append(_iss("E_QA_VISEMES_INVALID", f"/lines/{i}", f"line {lid!r} visemes "
                                          f"{self.rel(Path(vp))} is not a valid starforge.visemes/1 document: "
                                          f"{bad[0].get('message')}", got=self.rel(Path(vp))))
                continue
            rec["doc"] = doc
            rec["wav_sha256"] = sha
        self._line_visemes = out
        return out


# ------------------------------------------------------------------------------------------ audio io
def _read_samples(p: Path):
    import numpy as np
    try:
        import soundfile as sf
        data, sr = sf.read(str(p), always_2d=True, dtype="float32")
        return data, int(sr)
    except Exception as first:
        try:
            import av
        except ImportError:
            raise first from None
        chunks, sr = [], None
        with av.open(str(p)) as c:
            if not c.streams.audio:
                raise ValueError("no audio stream") from None
            st = c.streams.audio[0]
            for frame in c.decode(st):
                a = frame.to_ndarray()
                sr = frame.sample_rate
                if frame.format.is_planar:
                    a = a.T
                else:
                    a = a.reshape(-1, len(frame.layout.channels))
                if a.dtype.kind == "i":
                    a = a.astype(np.float32) / float(np.iinfo(a.dtype).max + 1)
                chunks.append(a.astype(np.float32, copy=False))
        if not chunks:
            raise ValueError("audio stream decoded to no samples") from None
        return np.concatenate(chunks, axis=0), int(sr)


def _max_run(mask) -> int:
    import numpy as np
    if not mask.any():
        return 0
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max())
