# SPDX-License-Identifier: Apache-2.0
"""Frozen Qwen voice references: ``presenters/<host>/voice/qwen_ref.json`` (schema ``starforge.voice.qwen_ref/1``).

A registry pins everything a take depends on: the reference wav (project path + sha256), its transcript
(ICL cloning), the model repo + revision, the sampling settings and seeds, the candidate/round counts, the
take-guard settings and the drift gate (cohort wavs + sha256, threshold and its calibration status).
``load`` verifies every hash, so a silently edited reference fails loudly instead of drifting the voice.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from starforge.project import ROOT
SCHEMA = "starforge.voice.qwen_ref/1"


class RegistryError(RuntimeError):
    pass


def presenters_dir() -> Path:
    return Path(os.environ.get("STARFORGE_PRESENTERS_DIR") or ROOT / "presenters")


def registry_path(host: str) -> Path:
    return presenters_dir() / host / "voice" / "qwen_ref.json"


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def project_path(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else ROOT / q


def load(host: str, path: str | Path | None = None, verify: bool = True) -> dict:
    p = Path(path) if path else registry_path(host)
    if not p.is_file():
        raise RegistryError(f"no frozen Qwen reference for '{host}': {p} is missing")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("schema") != SCHEMA:
        raise RegistryError(f"{p}: schema {doc.get('schema')!r}, expected {SCHEMA}")
    for k in ("host", "ref", "model", "settings", "drift_gate"):
        if k not in doc:
            raise RegistryError(f"{p}: missing '{k}'")
    if doc["host"] != host:
        raise RegistryError(f"{p}: host is {doc['host']!r}, not {host!r}")
    if verify:
        wav = project_path(doc["ref"]["wav"])
        if not wav.is_file():
            raise RegistryError(f"{p}: reference wav {wav} is missing")
        got = sha256(wav)
        if got != doc["ref"]["sha256"]:
            raise RegistryError(f"{p}: reference wav {wav} sha256 {got} != frozen {doc['ref']['sha256']}")
        for e in doc["drift_gate"].get("cohort", []):
            w = project_path(e["wav"])
            if not w.is_file() or sha256(w) != e["sha256"]:
                raise RegistryError(f"{p}: cohort wav {e['wav']} is missing or changed")
    doc["_path"] = str(p)
    return doc


def cohort_for_mean(doc: dict) -> list[dict]:
    """Cohort entries used in the drift mean (same-speaker entries are excluded when the gate says so)."""
    g = doc["drift_gate"]
    excl = g.get("exclude_same_speaker", True)
    return [e for e in g.get("cohort", []) if not (excl and e.get("same_speaker"))]
