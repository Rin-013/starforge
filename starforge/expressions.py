"""Deterministic VRM expression evaluation, independent of Blender/Newton.

Consumes normalized groups/settings from starforge.vrm_validation. Morph targets
are keyed by (node_or_None, mesh, glTF_target_index), NEVER Blender Basis indices.
Material/texture binds and imported Blender object resolution remain out of scope.
Spec: vrm-c/vrm-specification/specification/VRMC_vrm-1.0/expressions.md.
"""
from __future__ import annotations

import math
from numbers import Real


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"Expected finite numeric {label}")
    return float(value)


def _clamp(value):
    return min(1.0, max(0.0, value))


def _category(name):
    # Custom keys stay separate; no arbitrary lowercasing of their identifiers.
    if name in ("a", "e", "i", "o", "u"):
        return "Mouth"
    if name in ("blink", "blink_l", "blink_r"):
        return "Blink"
    if name in ("lookUp", "lookDown", "lookLeft", "lookRight", "lookup", "lookdown", "lookleft", "lookright"):
        return "LookAt"
    return None


def resolve_shape_key_index(target_index: int, morph_count: int,
                            imported_names: list[str], target_names: list[str] | None = None) -> int:
    """Resolve glTF target index to Blender key index, excluding the Basis key.

    Caller must supply names in key_blocks order and verify reference_key is first.
    Full imports retain target order; partial imports need unique explicit names.
    Ambiguous mappings are rejected rather than animating another facial feature.
    """
    if (type(target_index) is not int or type(morph_count) is not int
            or not 0 <= target_index < morph_count or not imported_names):
        raise ValueError("Invalid morph target index/count")
    if len(imported_names) == morph_count + 1:
        return target_index + 1
    if target_names is not None and len(target_names) == morph_count:
        name = target_names[target_index]
        if isinstance(name, str) and name and target_names.count(name) == 1:
            matches = [i for i, candidate in enumerate(imported_names) if i > 0 and candidate == name]
            if len(matches) == 1:
                return matches[0]
    raise ValueError("Ambiguous or missing imported morph target")


def evaluate_expression_weights(weights: dict, settings: dict) -> dict[str, float]:
    """Clamp inputs, evaluate binary expressions, then procedural overrides.

    Settings define supported expressions; missing input means zero. Unknown input
    expressions have no effect, allowing the same canonical cache across avatars.
    Override influences use the initial binary-evaluated snapshot, so input/dict
    order cannot change the result. Same-category overrides are ignored.
    """
    initial = {}
    for name, config in settings.items():
        if not isinstance(config, dict):
            raise ValueError(f"Invalid expression settings: {name}")
        binary = config.get("isBinary", False)
        if type(binary) is not bool:
            raise ValueError("isBinary must be boolean")
        for category in ("Mouth", "Blink", "LookAt"):
            if config.get("override" + category, "none") not in ("none", "block", "blend"):
                raise ValueError(f"Invalid override{category}")
        value = _clamp(_finite(weights.get(name, 0.0), f"expression weight {name}"))
        initial[name] = float(value > 0.5) if binary else value

    factors = {}
    for category in ("Mouth", "Blink", "LookAt"):
        total = 0.0
        blocked = False
        for name, value in initial.items():
            if value == 0 or _category(name) == category:
                continue
            mode = settings[name].get("override" + category, "none")
            if mode == "block":
                blocked = True
            elif mode == "blend":
                total += value
        factors[category] = 0.0 if blocked else 1.0 - _clamp(total)

    effective = {}
    for name, value in initial.items():
        factor = factors.get(_category(name), 1.0)
        if settings[name].get("isBinary", False) and factor < 1.0:
            effective[name] = 0.0
        else:
            effective[name] = value * factor
    return effective


def evaluate_morph_targets(weights: dict, groups: dict, settings: dict | None = None,
                           *, clamp_output: bool = False) -> dict[tuple, float]:
    """Sum all expressions into each target, including zeros to reset stale poses.

    Bind weights are normalized VRM0-style percentages [0..100]. By default sums
    are retained, as required for additive morph mixing; optional clamp_output is
    an explicit renderer policy and not part of the accumulation algorithm.
    """
    settings = settings or {}
    supported = {name: settings.get(name, {}) for name in groups}
    effective = evaluate_expression_weights(weights, supported)
    accumulated = {}
    for name, binds in groups.items():
        if not isinstance(binds, list):
            raise ValueError(f"Invalid morph binds: {name}")
        for bind in binds:
            node = bind.get("node")
            mesh = bind.get("mesh")
            index = bind.get("index")
            if (node is not None and (type(node) is not int or node < 0)
                    or type(mesh) is not int or mesh < 0
                    or type(index) is not int or index < 0):
                raise ValueError("Invalid normalized morph target identity")
            scale = _finite(bind.get("weight"), "bind weight")
            if not 0 <= scale <= 100:
                raise ValueError("Normalized bind weight outside [0,100]")
            key = (node, mesh, index)
            accumulated[key] = accumulated.get(key, 0.0) + effective[name] * scale / 100.0
    if clamp_output:
        accumulated = {key: _clamp(value) for key, value in accumulated.items()}
    return accumulated
