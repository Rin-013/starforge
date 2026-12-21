"""Project-contained renderer inputs. No Blender imports or cache writes."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import os

from starforge.core.vrm_validation import load_vrm_metadata


class StudioInputError(ValueError):
    def __init__(self, code, path, message, got=None):
        self.issue = dict(code=code, severity="error", path=path, message=message, auto_fixable=False)
        if got is not None:
            self.issue["got"] = got
        super().__init__(message)


def project_path(root, value, pointer="", *, must_exist=True):
    text=str(value)
    if text.replace('\\','/').startswith('//'):
        raise StudioInputError('E_PATH_OUTSIDE_STUDIO',pointer,'Network and device paths are not project inputs.',text)
    root = Path(root).resolve()
    lexical=Path(os.path.abspath(root / value))
    if not lexical.is_relative_to(root):
        raise StudioInputError('E_PATH_OUTSIDE_STUDIO',pointer,'Path must stay inside the project.',text)
    path = lexical.resolve()
    if not path.is_relative_to(root):
        raise StudioInputError("E_PATH_OUTSIDE_STUDIO", pointer, "Path must stay inside the project.", str(value))
    if must_exist and not path.is_file():
        raise StudioInputError("E_FILE_MISSING", pointer, "Project input file does not exist.", str(value))
    return path


def output_path(root, value):
    path=project_path(root,value,'/out',must_exist=False)
    if not path.is_relative_to(Path(root).resolve()/'output'):
        raise StudioInputError('E_PATH_OUTSIDE_STUDIO','/out','Render outputs must stay under output/.',str(value))
    return path


def source_frames(source, *, start, fps, count=None):
    """Read both old excerpt-relative and current global-index render folders."""
    source=Path(source)
    existing=sorted(source.glob('*.png'))
    report={}
    for filename in ('render_manifest.json','report.json'):
        path=source.parent/filename
        if path.is_file():
            report=json.loads(path.read_text(encoding='utf-8'));break
    base=round(start*fps)
    global_indices=bool(report.get('frame_range')) or (base!=0 and ((source/f'{base:05}.png').exists() or not (source/'00000.png').exists()))
    if count is not None:
        origin=base if global_indices else 0
        return [(source/f'{origin+n:05}.png',start+n/fps) for n in range(count)]
    return [(p,int(p.stem)/fps if global_indices and p.stem.isdigit() else start+i/fps)
            for i,p in enumerate(existing)]


def read_json(root, value, pointer=""):
    try:
        return json.loads(project_path(root, value, pointer).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise StudioInputError("E_FILE_UNREADABLE", pointer, str(exc), str(value)) from exc


def approved_avatar(root, path, sha256):
    """Canonical profile approval is mandatory; a sidecar cannot grant it.

    Commercial metadata is checked independently by load_vrm_metadata. Audited
    sidecars are additional evidence, never a replacement for profile approval.
    """
    root = Path(root).resolve()
    approved = False
    for profile_file in sorted((root / "presenters").glob("*/profile.json")):
        avatar = read_json(root, profile_file).get("avatar", {})
        for spec in avatar.get("variants", {}).values():
            if spec.get("vrm") and project_path(root, spec["vrm"], must_exist=False) == path:
                if spec.get("status") == "rejected":
                    return False
                approved |= spec.get("status") == "approved"
    return bool(approved)


def load_cast(root, entries, set_marks=None):
    """The cast with avatars and positions. ``set_marks`` ({name: position}) are the marks of the set being rendered."""
    if not isinstance(entries, list) or not entries:
        raise StudioInputError("E_BAD_ARGUMENT", "/stage/cast", "Cast must be a nonempty array.")
    result, ids = [], set()
    for i, raw in enumerate(entries):
        pointer = f"/stage/cast/{i}"
        if not isinstance(raw, dict):
            raise StudioInputError("E_BAD_ARGUMENT", pointer, "Cast entry must be an object.")
        actor_id = raw.get("id")
        if not isinstance(actor_id, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", actor_id):
            raise StudioInputError("E_BAD_ARGUMENT", pointer+"/id", "Use an alphanumeric actor id with underscores or hyphens.", actor_id)
        if actor_id.lower() in ids:
            raise StudioInputError("E_DUPLICATE_ID", pointer+"/id", "Cast ids must be unique ignoring case.", actor_id)
        ids.add(actor_id.lower())
        raw=dict(raw)
        if not raw.get('vrm') or raw.get('avatar'):
            from starforge.registry.avatars import resolve_ref
            profiles={p.parent.name:read_json(root,p) for p in (Path(root)/'presenters').glob('*/profile.json')}
            ref,issues=resolve_ref(raw.get('avatar') or raw.get('presenter') or actor_id,profiles,pointer=pointer+'/avatar')
            if ref is None:
                error=StudioInputError('E_UNKNOWN_AVATAR',pointer+'/avatar','Cannot resolve registered avatar reference.')
                error.issues=issues;raise error
            if ref.get('status')!='approved':
                raise StudioInputError('E_AVATAR_LICENCE_UNAUDITED',pointer+'/avatar','Selected registry variant must be approved.',raw.get('avatar'))
            if raw.get('vrm') and project_path(root,raw['vrm'])!=project_path(root,ref['vrm']):
                raise StudioInputError('E_AVATAR_INVALID',pointer+'/vrm','VRM path conflicts with the selected registry variant.')
            raw['vrm']=ref['vrm']
        if 'position' not in raw:
            from starforge.registry.cameras import load_studio_vocab
            marks={**((load_studio_vocab() or {}).get('marks') or {}),**(set_marks or {})}
            mark=raw.get('mark')
            if mark is not None and mark not in marks:
                raise StudioInputError('E_UNKNOWN_MARK',pointer+'/mark','Unknown renderer stage mark.',mark)
            raw['position']=marks[mark] if mark else [(i-(len(entries)-1)/2)*1.65,-.15,0]
        path = project_path(root, raw.get("vrm", ""), pointer+"/vrm")
        try:
            metadata = load_vrm_metadata(path, project_root=root, require_commercial=True)
        except ValueError as exc:
            code = "E_AVATAR_NOT_COMMERCIAL" if "commercial" in str(exc).lower() else "E_AVATAR_INVALID"
            raise StudioInputError(code, pointer+"/vrm", str(exc), raw.get("vrm")) from exc
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if not approved_avatar(root, path, sha):
            raise StudioInputError("E_AVATAR_LICENCE_UNAUDITED", pointer+"/vrm",
                                   "Avatar needs an approved canonical profile variant.", raw.get("vrm"))
        eye_height=None
        sidecar=path.with_suffix('.capabilities.json')
        if sidecar.is_file():
            record=read_json(root,sidecar)
            height=record.get('eye_height_m')
            if record.get('vrm_sha256')==sha and type(height) in (int,float) and math.isfinite(height) and height>0:eye_height=height
        position = raw.get("position", [0, -.15, 0])
        facing, scale = raw.get("facing_deg", 0), raw.get("scale", 1)
        values = [*position, facing, scale] if isinstance(position, (list, tuple)) and len(position) == 3 else []
        if len(values) != 5 or any(type(v) not in (int, float) or not math.isfinite(v) for v in values) or scale <= 0:
            raise StudioInputError("E_BAD_ARGUMENT", pointer, "Position, facing and positive scale must be finite numbers.")
        result.append({**raw, "id": actor_id, "name": raw.get("name", actor_id), "path": path,
                       "position": list(position), "facing_deg": facing, "scale": scale,
                       "metadata": metadata, "sha256": sha,"eye_height_m":eye_height})
    return result
