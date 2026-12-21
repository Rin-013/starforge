"""What the plan stages share: issues, file readers, the runtime they call out through and cache reports."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping

from starforge import cache as _cache

from starforge.project import ENGINE, ROOT

PROFILES_PATH = Path(__file__).resolve().parent / "render_profiles.json"
# bump a stage version when its output layout or maths changes (invalidates that stage's cache keys)
STAGE_VERSIONS = {"tts": 2, "tts_bind": 2, "tts_pin": 1, "timing": 3, "mix": 1, "words": 2, "visemes": 1,
                  "performance": 2, "shots": 3, "lighting": 1, "compile": 2}
_VOICE_NON_ACOUSTIC = ("licence", "license", "provisional", "notes", "name", "credit")
LEAD_IN_S = 0.3          # first line start when nothing is authored
DEFAULT_PAUSE_S = 0.25   # gap before a line whose pause_before is not set
TTS_TAKES = 3            # STT-checked takes per synthesized line (build_v3 --takes)
BUILD_V3 = ENGINE / "voice" / "tts" / "build_v3.py"
BUILD_DATA = ENGINE / "voice" / "tts" / "build_data.py"
STUDIO_VOCAB_PY = ROOT / "production" / "v3" / "studio_vocab.py"


def _issue(code: str, path: str, message: str, **kw) -> dict:
    """An Issue (starforge.issue/1 fields only); ``stage`` becomes ``source`` 'starforge.plan.<stage>'."""
    sev = kw.pop("severity", None) or ("warning" if code.startswith("W_") else "info" if code.startswith("I_")
                                       else "error")
    out = {"code": code, "severity": sev, "path": path, "message": message}
    for k in ("got", "did_you_mean", "fix"):
        if kw.get(k) is not None:
            out[k] = kw[k]
    out["auto_fixable"] = bool(kw.get("auto_fixable", False) and out.get("fix"))
    stage = kw.get("stage")
    out["source"] = kw.get("source") or (f"starforge.plan.{stage}" if stage else "starforge.plan")
    return out


_ISSUE_KEYS = ("code", "severity", "path", "message", "got", "allowed_ref", "did_you_mean", "fix", "auto_fixable",
               "source")


def _clean(i: Mapping, stage: str | None = None) -> dict:
    """Keep only starforge.issue/1 fields; tag the stage in ``source`` when the issue has none."""
    out = {k: i[k] for k in _ISSUE_KEYS if k in i}
    out.setdefault("auto_fixable", False)
    out.setdefault("path", "")
    if stage and not out.get("source"):
        out["source"] = f"starforge.plan.{stage}"
    return out


def rel(p: Path | str) -> str:
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def inside(arg: Any) -> Path | None:
    from starforge.validate.paths import inside as _inside
    return _inside(arg, ROOT) if isinstance(arg, (str, os.PathLike)) and str(arg) else None


def load_profiles() -> dict:
    return json.loads(PROFILES_PATH.read_text(encoding="utf-8"))["profiles"]


def _file_sha(p: Path) -> str | None:
    try:
        return _cache.sha256_file(p)
    except OSError:
        return None


def _wav_seconds(p: Path) -> float | None:
    import wave
    try:
        with wave.open(str(p), "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        try:
            import soundfile as sf
            info = sf.info(str(p))
            return info.frames / float(info.samplerate)
        except Exception:
            return None


def _dir_sha(d: Path, pattern: str = "*.py") -> str:
    return _cache.sha256_json([[f.name, _file_sha(f)] for f in sorted(d.glob(pattern)) if f.is_file()])


_JSON_MEMO: dict = {}


def _json_file(p: Path) -> Any:
    """Parsed JSON, memoised per (path, size, mtime) for this process; None when unreadable."""
    try:
        st = p.stat()
    except OSError:
        return None
    memo = (str(p), st.st_size, st.st_mtime_ns)
    if memo not in _JSON_MEMO:
        try:
            _JSON_MEMO[memo] = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _JSON_MEMO[memo] = None
    return _JSON_MEMO[memo]


# ------------------------------------------------------------------------------------- runtime
class Runtime:
    """External steps, replaceable in tests (``pipeline.RUNTIME.tts_command = lambda: [...]``)."""

    def tts_command(self) -> list[str]:
        return [sys.executable, str(BUILD_V3)]

    def tts_version(self) -> dict:
        """build_v3 + build_data sources and the TTS model identity (same fields build_v3's own line cache
        keys on: build_data.model_identity), so a code or model upgrade re-synthesizes."""
        return {"build_v3": _file_sha(BUILD_V3), "build_data": _file_sha(BUILD_DATA), "model": self.tts_model()}

    def tts_model(self) -> dict:
        try:
            from importlib.metadata import PackageNotFoundError, version
            try:
                v = version("pocket-tts")
            except PackageNotFoundError:
                v = "not-installed"
        except Exception:  # pragma: no cover
            v = "unknown"
        return {"id": "pocket-tts/default", "version": v}

    def voice_prompt_status(self, prompt: Any) -> tuple[bool, str | None]:
        """(usable offline, sha256 of a local prompt file). ``hf://org/repo/path`` prompts are usable only
        when already cached under local-models/huggingface/hub (where build_v3 points HF_HOME); a
        project-relative WAV is hashed so a re-recorded prompt re-synthesizes; a bare name is a built-in
        voice of the TTS model."""
        if not isinstance(prompt, str) or not prompt:
            return True, None
        if "://" in prompt:
            scheme, rest = prompt.split("://", 1)
            parts = rest.split("/")
            if scheme == "hf" and len(parts) >= 3:
                snaps = ROOT / "local-models" / "huggingface" / "hub" / f"models--{parts[0]}--{parts[1]}" / "snapshots"
                sub = "/".join(parts[2:])
                try:
                    if snaps.is_dir() and any((s / sub).is_file() for s in snaps.iterdir()):
                        return True, None
                except OSError:
                    pass
            return False, None
        lp = inside(prompt)
        if lp is not None and lp.is_file():
            return True, _file_sha(lp)
        return True, None

    def tts_available(self) -> tuple[bool, str]:
        """Is a local TTS model cached? build_v3 points HF_HOME at local-models/huggingface; without a
        Pocket TTS snapshot there it would try a download, which the engine never starts by itself."""
        if not BUILD_V3.is_file():
            return False, f"{rel(BUILD_V3)} is missing"
        if os.environ.get("STARFORGE_TTS_MODEL_READY") == "1":   # the operator says the model is local
            return True, "STARFORGE_TTS_MODEL_READY=1"
        hub = ROOT / "local-models" / "huggingface" / "hub"
        found = [p.name for p in hub.iterdir() if "pocket" in p.name.lower()] if hub.is_dir() else []
        if found:
            return True, ", ".join(found)
        return False, (f"no Pocket TTS model is cached under {rel(hub)} (build_v3 sets HF_HOME to local-models/"
                       "huggingface); synthesizing new lines needs a one-time model download")

    def words_model(self) -> str:
        """faster-whisper model for word timings: STARFORGE_WORDS_MODEL, else the best one cached in a studio
        model folder (output/.starforge/models/faster-whisper, local-models/whisper), else 'small'."""
        from starforge.replay.cues import studio_words_model
        return studio_words_model()

    def words(self, wav: Path) -> list[dict]:
        from starforge.replay.cues import word_timings
        return word_timings(wav, model_size=self.words_model(), device="cpu", studio_only=True)

    def words_version(self) -> dict:
        from starforge.replay import cues
        return {"model": self.words_model(), "device": "cpu", "cues": _file_sha(Path(cues.__file__))}

    def visemes(self, wav: Path, text: str, fps: int, line_id: str) -> dict:
        from starforge.lipsync import run_detailed
        return run_detailed(wav, text, fps=fps, line_id=line_id)

    _rhubarb: dict | None = None

    def visemes_version(self) -> dict:
        from starforge import lipsync
        try:
            msha = lipsync.load_map()["sha256"]
        except Exception:
            msha = None
        if Runtime._rhubarb is None:
            try:
                d = lipsync.doctor()
                Runtime._rhubarb = {"version": d.get("version"), "exe_sha256": d.get("exe_sha256")}
            except Exception:
                Runtime._rhubarb = {}
        return {"format": lipsync.FORMAT_VERSION, "map": msha, "rhubarb": Runtime._rhubarb,
                "lipsync": _dir_sha(Path(lipsync.__file__).parent)}

    def renderer_vocab_module(self):
        """production/v3/studio_vocab.py loaded read-only by path (pure, no bpy); None if absent."""
        if not STUDIO_VOCAB_PY.is_file():
            return None
        prev = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            spec = importlib.util.spec_from_file_location("_starforge_studio_vocab", STUDIO_VOCAB_PY)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
        finally:
            sys.dont_write_bytecode = prev


RUNTIME = Runtime()


class PlanFailed(Exception):
    def __init__(self, issues: list[dict]):
        super().__init__(issues[0]["message"] if issues else "plan failed")
        self.issues = issues


def _forced(force: set, stage: str, line: str | None = None) -> bool:
    """Is ``stage`` (or one line of it) forced? 'all' covers every stage except tts: re-synthesizing speech
    must be asked for by name ('tts' or 'tts:<line>')."""
    if stage == "tts":
        return "tts" in force or (line is not None and f"tts:{line}" in force)
    return "all" in force or stage in force or (line is not None and f"{stage}:{line}" in force)


def _store(stage: str, key: str, outputs: Mapping, forced: bool, **kw) -> "_cache.Entry":
    """cache.put; a forced recompute replaces a differing entry (moved aside, never deleted)."""
    return _cache.put(stage, key, outputs, replace=forced, **kw)


def _forced_report(forced: bool, hit: bool, e) -> dict:
    if not forced:
        return {}
    return {"forced": True, "changed": bool(getattr(e, "superseded", None)),
            **({"superseded": e.superseded} if getattr(e, "superseded", None) else {})}


def _report(ctx, name: str, cache: str, t0: float, outputs: dict | None = None, **extra) -> dict:
    rep = {"name": name, "cache": cache, "seconds": round(time.perf_counter() - t0, 3), "outputs": outputs or {},
           **extra}
    if ctx is not None:
        ctx.progress(rep)
    return rep


def _per_line(hits: int, misses: int, missed: list, forced: int = 0) -> dict:
    return {"hits": hits, "misses": misses, "missed": missed, **({"forced": forced} if forced else {})}


def _cache_state(hits: int, misses: int, forced: int = 0) -> str:
    return "forced" if forced and not hits and not misses else "miss" if misses or forced else "hit"
