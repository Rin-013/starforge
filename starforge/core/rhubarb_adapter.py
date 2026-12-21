"""Map Rhubarb JSON cues into Starforge's existing VRM expression channels.

Original adapter; Rhubarb remains an optional offline executable. This mapping is
an artistic approximation: five vowel morphs cannot reproduce all nine 2D shapes.
Source format: https://github.com/DanielSWolf/rhubarb-lip-sync#json-format
"""
from __future__ import annotations

import copy
import math

CHANNELS = ("a", "e", "i", "o", "u")
# A is bilabial closure, NOT the VRM 'a' vowel. X is silence.
SHAPES = {
    "A": (0, 0, 0, 0, 0), "X": (0, 0, 0, 0, 0),
    "B": (0, 0, 0.65, 0, 0), "C": (0.25, 0.75, 0, 0, 0),
    "D": (1, 0, 0, 0, 0), "E": (0, 0, 0, 0.85, 0),
    "F": (0, 0, 0, 0, 1), "G": (0, 0, 0.25, 0, 0),
    "H": (0, 0.6, 0.2, 0, 0),
}


def _seconds(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {label}")
    return float(value)


def sample_rhubarb(document, times):
    """Return five weights per timestamp; gaps/closures/endpoints are silent.

    Cues use half-open [start, end) intervals. No inference, time stretching, or
    audio modification is performed. Input timestamps must be sorted.
    """
    if not isinstance(document, dict) or not isinstance(document.get("mouthCues"), list):
        raise ValueError("Expected Rhubarb mouthCues list")
    duration = _seconds(document.get("metadata", {}).get("duration"), "duration")
    cues = []
    previous_end = 0.0
    for cue in document["mouthCues"]:
        start = _seconds(cue.get("start"), "cue start")
        end = _seconds(cue.get("end"), "cue end")
        shape = cue.get("value")
        if end <= start or start < previous_end or end > duration + 1e-6 or shape not in SHAPES:
            raise ValueError("Invalid, overlapping, or unsupported Rhubarb cue")
        cues.append((start, end, SHAPES[shape]))
        previous_end = end
    result = []
    index = 0
    previous_time = -1.0
    for time in times:
        t = _seconds(float(time), "timestamp")
        if t < previous_time:
            raise ValueError("Timestamps must be sorted")
        previous_time = t
        while index < len(cues) and t >= cues[index][1]:
            index += 1
        weights = cues[index][2] if index < len(cues) and cues[index][0] <= t < cues[index][1] else SHAPES["X"]
        result.append(tuple(float(x) for x in weights))
    return result


def apply_rhubarb_to_cache(manifest, arrays, document):
    """Return copied manifest/arrays with mouth channels replaced or appended.

    Preserves body motion, blink/emotion/contact channels and caller-owned data.
    Compatible with starforge.cache_validation and VRM/Blender/Unity renderers.
    """
    import numpy as np
    from .cache_validation import validate_motion_cache

    validate_motion_cache(manifest, arrays)
    duration = _seconds(document.get("metadata", {}).get("duration"), "duration")
    if duration > float(arrays["times"][-1]) + 1.0 / float(manifest["fps"]) + 1e-6:
        raise ValueError("Speech extends beyond cache; extend motion explicitly first")
    output_manifest = copy.deepcopy(manifest)
    output_arrays = {key: value.copy() for key, value in arrays.items()}
    names = list(manifest.get("expression_names", []))
    for channel in CHANNELS:
        if channel not in names:
            names.append(channel)
    weights = np.zeros((len(arrays["times"]), len(names)), dtype=np.float32)
    original = arrays.get("expressions")
    if original is not None:
        weights[:, :original.shape[1]] = original
    sampled = np.asarray(sample_rhubarb(document, arrays["times"]), dtype=np.float32)
    for i, name in enumerate(CHANNELS):
        weights[:, names.index(name)] = sampled[:, i]
    output_manifest["expression_names"] = names
    output_manifest.setdefault("metadata", {})["mouth_source"] = {
        "format": "rhubarb-json", "mapping": "vrm-five-vowel-approximation-v1",
        "audio_duration_seconds": duration,
    }
    output_arrays["expressions"] = weights
    validate_motion_cache(output_manifest, output_arrays)
    return output_manifest, output_arrays
