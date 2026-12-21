# SPDX-License-Identifier: Apache-2.0
"""Portable motion/prop bundle contract for the Unity scene player.

Canonical source caches are never modified. Export emits a new bundle with the
root_pos alias and C-order little-endian float32 arrays the C# reader consumes.
Positions/quaternions stay canonical in the archive; Unity converts at playback.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path, PureWindowsPath
import shutil
import zipfile

import numpy as np

from starforge import component
from .manifest import validate_prop_bundle

UNITY_ARRAYS = ("times", "root_pos", "joint_local_quat", "expressions")


def zup_to_unity_pos(xyz):
    value = np.asarray(xyz, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError("Expected finite xyz vector")
    return value[[0, 2, 1]]


def zup_to_unity_quat(xyzw):
    value = np.asarray(xyzw, dtype=np.float64)
    if value.shape != (4,) or not np.isfinite(value).all():
        raise ValueError("Expected finite xyzw quaternion")
    norm = np.linalg.norm(value)
    if norm < 1e-6:
        return np.array([0., 0., 0., 1.])
    return value[[0, 2, 1, 3]] * [-1, -1, -1, 1] / norm


def _relative(value):
    if not isinstance(value, str) or not value or ':' in value:
        raise ValueError(f"Unsafe bundle path: {value!r}")
    windows = PureWindowsPath(value)
    if windows.is_absolute() or windows.drive or value.startswith(('/', '\\')) or '..' in windows.parts:
        raise ValueError(f"Unsafe bundle path: {value!r}")
    return Path(*windows.parts)


def _member(root, value):
    path = root / _relative(value)
    cursor = root
    for part in path.relative_to(root).parts:
        cursor /= part
        if not cursor.resolve().is_relative_to(root):
            raise ValueError(f"Bundle link escapes directory: {value!r}")
    return path


def _check_manifest_paths(data):
    """Check nested strings and checksum keys before any referenced file read."""
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(key, str) and (key.startswith(('/', '\\')) or PureWindowsPath(key).drive or '..' in PureWindowsPath(key).parts):
                raise ValueError(f"Unsafe manifest key: {key!r}")
            _check_manifest_paths(value)
    elif isinstance(data, list):
        for item in data:
            _check_manifest_paths(item)
    elif isinstance(data, str):
        if data.startswith(('https://', 'http://')):
            return  # provenance URLs are information, never fetched
        win = PureWindowsPath(data)
        if data.startswith(('/', '\\')) or win.drive or '..' in win.parts:
            raise ValueError(f"Unsafe manifest path: {data!r}")


def _json(root, name):
    data = json.loads(_member(root, name).read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError(f"Expected object in {name}")
    _check_manifest_paths(data)
    return data


def _root(directory):
    root = Path(directory).absolute()
    if root.resolve() != root:
        raise ValueError("Bundle root must use its real path, not an alias")
    return root


def _load_motion(root, *, unity):
    manifest = _json(root, 'motion_manifest.json')
    filename = manifest.get('npz_file')
    if unity and filename != 'motion_cache.npz':
        raise ValueError("Unity reader requires motion_cache.npz")
    path = _member(root, filename)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate NPZ entries")
        for name in names:
            _relative(name)
        if unity:
            for name in UNITY_ARRAYS:
                if name + '.npy' not in names:
                    raise ValueError(f"Unity reader requires {name}.npy")
                with archive.open(name + '.npy') as stream:
                    version = np.lib.format.read_magic(stream)
                    if version not in ((1, 0), (2, 0)):
                        raise ValueError("Unsupported Unity NPY header version")
                    size_bytes = 2 if version == (1, 0) else 4
                    length_raw = stream.read(size_bytes)
                    if len(length_raw) != size_bytes:
                        raise ValueError("Truncated Unity NPY header")
                    length = int.from_bytes(length_raw, 'little')
                    header_raw = stream.read(length)
                    if len(header_raw) != length:
                        raise ValueError("Truncated Unity NPY header")
                    header = ast.literal_eval(header_raw.decode('ascii'))
                    # Check literal descriptor: dtype.str would normalize '=f4'
                    # into '<f4' on this machine, while the C# reader rejects it.
                    if not isinstance(header, dict) or header.get('descr') != '<f4' or header.get('fortran_order') is not False:
                        raise ValueError(f"Unity requires C-order <f4: {name}")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    canonical = dict(arrays)
    if 'root_position' not in canonical and 'root_pos' in canonical:
        canonical['root_position'] = canonical['root_pos']
    if 'root_pos' in arrays and not np.array_equal(arrays['root_pos'], canonical['root_position']):
        raise ValueError("Conflicting root_pos/root_position arrays")
    component('cache_validation').validate_motion_cache(manifest, canonical)
    return manifest, arrays, path


def _optional(root):
    result = {}
    for filename in ('lighting_rig.json', 'shot_plan.json', 'prop_manifest.json'):
        if not _member(root, filename).is_file():
            continue
        data = _json(root, filename)
        if filename == 'prop_manifest.json':
            # Validate all file references before the prop helper opens them.
            _member(root, data.get('gaussian_ply'))
            _member(root, data.get('mesh_glb'))
            for key in data.get('sha256', {}):
                _member(root, key)
            result[filename] = dict(data=data, validation=validate_prop_bundle(root))
        elif filename == 'lighting_rig.json':
            if not isinstance(data.get('lights'), list) or not isinstance(data.get('world'), dict):
                raise ValueError("Invalid lighting rig structure")
            for light in data['lights']:
                if light.get('kind') not in ('AREA', 'POINT', 'SPOT', 'SUN'):
                    raise ValueError("Unknown light kind")
                for key in ('position', 'target', 'color_rgb'):
                    value = np.asarray(light.get(key), dtype=float)
                    if value.shape != (3,) or not np.isfinite(value).all():
                        raise ValueError(f"Invalid light {key}")
                power = light.get('power_watts')
                if not isinstance(power, (float, int)) or not np.isfinite(power) or power < 0:
                    raise ValueError("Invalid light power")
            result[filename] = dict(data=data)
        else:
            decisions = data.get('decisions')
            if not isinstance(decisions, list) or not decisions:
                raise ValueError("Shot plan requires decisions")
            previous = -1.
            for decision in decisions:
                time = decision.get('time')
                if not isinstance(time, (float, int)) or not np.isfinite(time) or time < 0 or time < previous:
                    raise ValueError("Invalid shot time/order")
                if not isinstance(decision.get('preset_name'), str) or not decision['preset_name']:
                    raise ValueError("Shot plan requires preset_name")
                previous = time
            result[filename] = dict(data=data)
    return result


def validate_unity_scene_bundle(bundle_dir: Path):
    """Validate the exact C# reader's byte/layout contract and optional sidecars."""
    root = _root(bundle_dir)
    manifest, arrays, _ = _load_motion(root, unity=True)
    optional = _optional(root)
    return dict(num_frames=manifest['num_frames'], fps=manifest['fps'],
        unity_arrays={name: dict(dtype=arrays[name].dtype.str, shape=list(arrays[name].shape)) for name in UNITY_ARRAYS},
        optional_files=list(optional), coordinate_conversion='applied_by_unity_runtime')


def export_unity_scene_bundle(source_dir: Path, out_dir: Path):
    """Export a new portable bundle; preserve canonical arrays and original bytes.

    The current Unity player converts canonical positions/quaternions itself, so
    this exporter does NOT pre-convert coordinates (that would convert twice).
    Optional prop files/checksums are copied intact; failures leave partial output
    for inspection, never trigger cleanup or delete any directory.
    """
    source = _root(source_dir)
    manifest, arrays, cache_path = _load_motion(source, unity=False)
    optional = _optional(source)
    arrays = {name: np.ascontiguousarray(value) for name, value in arrays.items()}
    root_position = arrays.get('root_position', arrays.get('root_pos'))
    arrays['root_position'] = np.ascontiguousarray(root_position, dtype='<f4')
    arrays['root_pos'] = arrays['root_position'].copy()
    arrays.setdefault('expressions', np.zeros((manifest['num_frames'], 0), dtype='<f4'))
    for name in UNITY_ARRAYS:
        arrays[name] = np.ascontiguousarray(arrays[name], dtype='<f4')
    # Catch overflow introduced by dtype conversion before creating output.
    component('cache_validation').validate_motion_cache(manifest, arrays)
    manifest = dict(manifest, npz_file='motion_cache.npz')
    metadata = dict(manifest.get('metadata', {}))
    metadata['unity_bridge'] = dict(version=1,
        source_manifest_sha256=hashlib.sha256((source / 'motion_manifest.json').read_bytes()).hexdigest(),
        source_cache_sha256=hashlib.sha256(cache_path.read_bytes()).hexdigest())
    manifest['metadata'] = metadata
    out = _root(out_dir)
    if out.is_relative_to(source):
        raise ValueError("Export must not add files inside the source bundle")
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'motion_cache.npz').open('xb') as handle:
        np.savez_compressed(handle, **arrays)
    with (out / 'motion_manifest.json').open('x', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=2)
    for filename, record in optional.items():
        data = record['data']
        with (out / filename).open('x', encoding='utf-8') as handle:
            json.dump(data, handle, indent=2)
    prop = optional.get('prop_manifest.json', {}).get('data')
    if prop:
        files = {prop['gaussian_ply'], prop['mesh_glb'], *prop.get('sha256', {})}
        if prop.get('provenance', {}).get('source_image'):
            image = prop['provenance']['source_image']
            if not image.startswith(('http://', 'https://')) and _member(source, image).is_file():
                files.add(image)
        for filename in files:
            target = _member(out, filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            with _member(source, filename).open('rb') as src, target.open('xb') as dst:
                shutil.copyfileobj(src, dst)
    validate_unity_scene_bundle(out)
    return out
