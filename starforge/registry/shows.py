"""Studio show registry: load show configs and presenters, namespace outputs per show."""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

from starforge.project import ROOT


def _load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def registry() -> dict:
    """The project's shows; a folder without a registry is a project that has none yet."""
    if not (ROOT / "shows" / "registry.json").is_file():
        return {"schema_version": 1, "presenters": [], "shows": {}}
    return _load("shows/registry.json")


def show_ids() -> list[str]:
    return list(registry()["shows"])


def show(show_id: str) -> dict:
    reg = registry()["shows"]
    if show_id not in reg:
        raise KeyError(f"unknown show {show_id!r}; known: {sorted(reg)}")
    cfg = _load(reg[show_id]["config"])
    if cfg.get("show_id") != show_id:
        raise ValueError(f"{reg[show_id]['config']} declares show_id={cfg.get('show_id')!r}")
    return cfg


def presenter(presenter_id: str) -> dict:
    return _load(f"presenters/{presenter_id}/profile.json")


def cast(show_id: str) -> list[dict]:
    """Presenters for a show: canonical profile + the show's job title."""
    out = []
    for p in show(show_id)["presenters"]:
        prof = presenter(p["id"])
        out.append({**prof, "role": p["role"]})
    return out


def output_dir(show_id: str, kind: str, stamp: str | None = None, create: bool = True) -> Path:
    """A fresh, namespaced output folder: <output_root>/<kind>/<stamp>. Never reuses an existing one."""
    cfg = show(show_id)
    root = ROOT / cfg.get("paths", {}).get("output_root", f"output/{show_id}")
    stamp = stamp or _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    d = root / kind / stamp
    if create:
        d.mkdir(parents=True, exist_ok=False)
    return d


def theme(show_id: str) -> dict:
    cfg = show(show_id)
    t = dict(cfg.get("branding", {}))
    t.update(cfg.get("theme", {}))
    t.setdefault("short_name", cfg.get("short_name", cfg.get("name", show_id)))
    t.setdefault("name", cfg.get("name", show_id))
    t.setdefault("motto", cfg.get("motto", ""))
    return t
