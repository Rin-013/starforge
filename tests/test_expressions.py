"""Semantic expression tests; no files, runtimes, model downloads or cleanup."""
import pytest

from starforge_core import expressions as expr


def bind(weight=100, node=None, mesh=0, index=0):
    return {"node": node, "mesh": mesh, "index": index, "weight": weight}


@pytest.mark.parametrize("value,expected", [(-1, 0), (.5, 0), (.5001, 1), (2, 1)])
def test_binary_threshold(value, expected):
    assert expr.evaluate_expression_weights({"joy": value}, {"joy": {"isBinary": True}})["joy"] == expected


def test_multiple_expressions_accumulate_and_reset():
    groups = {"a": [bind(75)], "joy": [bind(50)]}
    assert expr.evaluate_morph_targets({"a": 1, "joy": 1}, groups)[(None, 0, 0)] == 1.25
    assert expr.evaluate_morph_targets({"a": 1, "joy": 1}, groups, clamp_output=True)[(None, 0, 0)] == 1
    assert expr.evaluate_morph_targets({}, groups)[(None, 0, 0)] == 0


@pytest.mark.parametrize("category,target", [("Mouth", "a"), ("Blink", "blink_l"), ("LookAt", "lookUp")])
def test_block_suppresses_entire_procedural_category(category, target):
    settings = {"joy": {"override" + category: "block"}, target: {}}
    assert expr.evaluate_expression_weights({"joy": .01, target: 1}, settings)[target] == 0


def test_blend_sums_override_influences():
    settings = {"joy": {"overrideMouth": "blend"}, "angry": {"overrideMouth": "blend"}, "a": {}}
    result = expr.evaluate_expression_weights({"joy": .2, "angry": .3, "a": .8}, settings)
    assert result["a"] == pytest.approx(.4)


def test_binary_override_source_uses_thresholded_value():
    settings = {"joy": {"isBinary": True, "overrideBlink": "block"}, "blink": {}}
    assert expr.evaluate_expression_weights({"joy": .5, "blink": 1}, settings)["blink"] == 1
    assert expr.evaluate_expression_weights({"joy": .51, "blink": 1}, settings)["blink"] == 0


def test_binary_target_is_fully_suppressed_by_any_blend():
    settings = {"joy": {"overrideBlink": "blend"}, "blink": {"isBinary": True}}
    assert expr.evaluate_expression_weights({"joy": .01, "blink": 1}, settings)["blink"] == 0


def test_same_category_override_is_ignored():
    settings = {"blink": {"overrideBlink": "block"}, "blink_l": {}}
    assert expr.evaluate_expression_weights({"blink": 1, "blink_l": 1}, settings)["blink_l"] == 1


def test_order_independence():
    settings = {"joy": {"overrideMouth": "blend"}, "a": {}, "blink": {}}
    weights = {"joy": .25, "a": 1, "blink": .5}
    assert expr.evaluate_expression_weights(weights, settings) == expr.evaluate_expression_weights(dict(reversed(list(weights.items()))), dict(reversed(list(settings.items()))))


def test_node_instances_and_custom_names_remain_distinct():
    groups = {"a": [bind(node=2)], "custom:a": [bind(node=3)]}
    result = expr.evaluate_morph_targets({"a": .2, "custom:a": .7}, groups)
    assert result == {(2, 0, 0): .2, (3, 0, 0): .7}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "1", True])
def test_nonfinite_or_nonnumeric_weights_rejected(value):
    with pytest.raises(ValueError):
        expr.evaluate_expression_weights({"a": value}, {"a": {}})


def test_unknown_input_does_not_leak_to_custom_or_known_expressions():
    assert expr.evaluate_expression_weights({"AA": 1, "custom:a": 1}, {"a": {}}) == {"a": 0}


@pytest.mark.parametrize("bad_bind", [bind(-1), bind(101), bind(index=-1), bind(mesh=True), bind(node=-1)])
def test_bad_binding_rejected(bad_bind):
    with pytest.raises(ValueError):
        expr.evaluate_morph_targets({"a": 1}, {"a": [bad_bind]})


def test_inputs_are_not_mutated():
    weights = {"a": 1}
    groups = {"a": [bind()]}
    settings = {"a": {}}
    expr.evaluate_morph_targets(weights, groups, settings)
    assert weights == {"a": 1} and groups == {"a": [bind()]} and settings == {"a": {}}


def test_first_target_skips_basis():
    assert expr.resolve_shape_key_index(0, 2, ["Basis", "mouth", "blink"]) == 1
    assert expr.resolve_shape_key_index(1, 2, ["Basis", "mouth", "blink"]) == 2


def test_skipped_targets_need_explicit_unique_name():
    assert expr.resolve_shape_key_index(1, 2, ["Basis", "blink"], ["unused", "blink"]) == 1
    with pytest.raises(ValueError):
        expr.resolve_shape_key_index(0, 2, ["Basis", "blink"], ["unused", "blink"])


@pytest.mark.parametrize("names,targets", [(["Basis", "blink"], None),
                                        (["Basis", "blink"], ["blink", "blink"]),
                                        (["Basis"], ["Basis", "blink"])])
def test_ambiguous_mapping_never_falls_back_to_basis(names, targets):
    with pytest.raises(ValueError):
        expr.resolve_shape_key_index(0, 2, names, targets)
