from pathlib import Path

import pytest

from starforge.project import ROOT
from starforge.registry import shows
from starforge.stage import inputs
from starforge.stage.inputs import StudioInputError, approved_avatar, load_cast, project_path


def seated_cast():
    """The sample show's hosts on three marks, in cast order."""
    return [dict(id=p["id"], name=p["name"], vrm=p["avatar"]["vrm"], position=[x, -.15, 0], scale=1, facing_deg=0)
            for p, x in zip(shows.cast("demo_show"), (-1.65, 0, 1.65))]


def test_show_cast_keeps_its_positions_and_is_audited():
    actors = load_cast(ROOT, seated_cast())
    assert [(a["id"], a["position"]) for a in actors] == [
        ("ada", [-1.65, -.15, 0]), ("bo", [0, -.15, 0]), ("cy", [1.65, -.15, 0])]
    assert all(a["metadata"]["commercial_allowed"] for a in actors)
    assert all("assets/vrm/" not in a["path"].relative_to(ROOT).as_posix() for a in actors)


def test_new_actor_id_does_not_require_a_speaker_whitelist():
    entry = {**seated_cast()[1], "id": "guest_42", "name": "Guest", "position": [2, 1, .2],
             "scale": .9, "facing_deg": 35}
    actor, = load_cast(ROOT, [entry])
    assert actor["id"] == "guest_42"
    assert actor["facing_deg"] == 35


def test_compiler_avatar_reference_and_stage_mark_resolve_without_vrm_literal(monkeypatch):
    monkeypatch.setenv('STARFORGE_STUDIO_VOCAB', str(ROOT / 'production/v3/studio_vocab.json'))   # holds the marks
    actor, = load_cast(ROOT, [dict(id='guest', presenter='bo', avatar='bo@v1', mark='seat_right')])
    assert actor['path'].name == 'bo_body.vrm'
    assert actor['position'] == [1.65, -.15, 0]


def test_canonical_profile_approval_is_available_for_legacy_model():
    actor, = load_cast(ROOT, [seated_cast()[0]])
    assert approved_avatar(ROOT, actor["path"], actor["sha256"])


def test_cast_cannot_self_approve(monkeypatch):
    monkeypatch.setattr(inputs, "approved_avatar", lambda *args: False)
    with pytest.raises(StudioInputError) as exc:
        load_cast(ROOT, [{**seated_cast()[0], "approved": True, "status": "approved"}])
    assert exc.value.issue["code"] == "E_AVATAR_LICENCE_UNAUDITED"


def test_path_boundary_duplicate_ids_and_nonfinite_transform():
    with pytest.raises(StudioInputError):
        project_path(ROOT, "../private.vrm")
    entry = seated_cast()[0]
    with pytest.raises(StudioInputError) as exc:
        load_cast(ROOT, [entry, {**entry, "id": entry["id"].upper()}])
    assert exc.value.issue["code"] == "E_DUPLICATE_ID"
    with pytest.raises(StudioInputError):
        load_cast(ROOT, [{**entry, "scale": float("nan")}])
