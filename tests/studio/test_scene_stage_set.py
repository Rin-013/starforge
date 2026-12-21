"""validate_scene on a Stage v2 set.

* A scene whose ``stage.set`` is a stage set file (``starforge.stage_set/1``) is checked against that set:
  its marks are the valid ``cast[].mark`` values and its named look targets (screens such as ``replay`` and
  ``rankings``, ``monitor``, ``desk``, anchors, ``camera_main``) are valid gaze / gesture targets. Before
  this, ``replay`` was ``E_UNKNOWN_TARGET`` (the validator only knew the legacy studio's marks) and the
  spec-level ``W_UNKNOWN_TARGET`` stayed even when the target was a named set target.
* With no ``stage.set`` the show config's ``stage.set`` is used when the scene's backend is ``stage``.
* Renderer support (``W_BACKEND_UNSUPPORTED`` / ``I_BACKEND_PARTIAL``) follows the backend plan_shots compiles
  for (env STARFORGE_RENDERER, else the show config's ``stage.renderer``): the stage renderer's own gesture
  library for ``stage``, the registry ``backends`` table for the legacy studio renderer.

Presenter profiles are pinned to the baseline fixtures (``hermetic.py``) so an approval in a live profile cannot move the result.
"""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from unittest import mock


from starforge import api  # noqa: E402
from starforge.validate import validate_scene  # noqa: E402

import hermetic  # noqa: E402

SPORTS_SET = "shows/demo_sports/stage/set.json"
_PIN = hermetic.pin(presenters="baseline")


def setUpModule():
    _PIN.start()


def tearDownModule():
    _PIN.stop()


def scene(**over) -> dict:
    d = {"schema": "starforge.scene/1", "id": "stage-set-check", "show": "demo_sports", "fps": 30,
         "stage": {"set": SPORTS_SET},
         "cast": [{"id": "ada", "presenter": "ada", "mark": "seat_left", "voice": "profile"},
                  {"id": "cy", "presenter": "cy", "mark": "seat_right", "voice": "profile"}],
         "lines": [{"id": "L1", "speaker": "ada", "text": "Cy, which one is ours?"},
                   {"id": "L2", "speaker": "cy", "text": "Look at the replay.", "interrupts": "L1",
                    "overlap_prev": 0.3}],
         "tracks": {"gaze": [{"actor": "*listeners", "rule": "speaker"},
                             {"actor": "ada", "at": "L1.start", "to": "L1.end", "target": "desk"},
                             {"actor": "cy", "at": "L2.start", "to": "L2.end", "target": "replay"}],
                    "gestures": [{"actor": "cy", "at": "L2.word:replay", "gesture": "point_screen",
                                  "target": "replay"},
                                 {"actor": "ada", "at": "L1.start", "gesture": "nod", "params": {"count": 1}}]}}
    d.update(over)
    return d


def issues(doc, renderer=None, level="plan"):
    with hermetic.pin(renderer=renderer) if renderer else mock.patch.dict("os.environ", {}):
        return [i.to_dict() for i in validate_scene(doc, level=level)]


def codes(found) -> set:
    return {(i["code"], i["path"]) for i in found}


class StageSetTargets(unittest.TestCase):
    def test_named_set_targets_are_valid_on_a_stage_set_file(self):
        found = issues(scene(), renderer="stage")
        self.assertEqual([i for i in found if i["severity"] in ("error", "warning")], [], found)

    def test_unknown_target_lists_the_sets_own_targets(self):
        doc = scene()
        doc["tracks"]["gaze"][2]["target"] = "replay_wall"
        found = issues(doc, renderer="stage")
        err = [i for i in found if i["code"] == "E_UNKNOWN_TARGET"]
        self.assertEqual([i["path"] for i in err], ["/tracks/gaze/2/target"])
        self.assertIn("'replay'", err[0]["message"])
        self.assertIn("replay", err[0].get("did_you_mean") or [])
        self.assertNotIn(("W_UNKNOWN_TARGET", "/tracks/gaze/2/target"), codes(found))   # superseded by the error

    def test_marks_come_from_the_stage_set(self):
        doc = scene()
        doc["cast"][0]["mark"] = "seat_far"
        found = issues(doc, renderer="stage")
        err = [i for i in found if i["code"] == "E_UNKNOWN_MARK"]
        self.assertEqual([i["path"] for i in err], ["/cast/0/mark"])
        self.assertIn("seat_center", err[0]["message"])

    def test_prop_marks_may_name_a_prop_anchor_but_cast_marks_may_not(self):
        doc = scene(props=[{"id": "mug", "mark": "desk_center"}])
        self.assertEqual([i for i in issues(doc, renderer="stage") if i["severity"] == "error"], [])
        doc["cast"][1]["mark"] = "desk_center"
        err = [i for i in issues(doc, renderer="stage") if i["code"] == "E_UNKNOWN_MARK"]
        self.assertEqual([i["path"] for i in err], ["/cast/1/mark"])

    def test_show_stage_set_is_used_when_the_scene_names_none(self):
        doc = scene()
        del doc["stage"]
        self.assertEqual([i for i in issues(doc, renderer="stage") if i["severity"] in ("error", "warning")], [])
        # the legacy studio renderer does not build the show's stage set: 'replay' is unknown there
        legacy = issues(doc, renderer="legacy")
        self.assertIn(("E_UNKNOWN_TARGET", "/tracks/gaze/2/target"), codes(legacy))

    def test_a_broken_stage_set_is_reported_not_raised(self):
        doc = scene(stage={"set": "fixtures/scene_min.json"})   # a file, but not a stage set
        found = issues(doc, renderer="stage")
        self.assertIn(("E_SET_SCHEMA", "/stage/set"), codes(found))
        self.assertFalse([i for i in found if i["code"] == "I_CHECK_SKIPPED"], found)


class BackendSupportFollowsTheScenesBackend(unittest.TestCase):
    def test_stage_backend_plays_nod_and_point_screen(self):
        found = issues(scene(), renderer="stage")
        self.assertFalse([i for i in found if i["code"] in ("W_BACKEND_UNSUPPORTED", "I_BACKEND_PARTIAL")], found)

    def test_legacy_backend_still_warns(self):
        found = issues(scene(), renderer="legacy")
        self.assertIn(("W_BACKEND_UNSUPPORTED", "/tracks/gestures/0/gesture"), codes(found))   # point_screen
        self.assertIn(("W_BACKEND_UNSUPPORTED", "/tracks/gestures/1/gesture"), codes(found))   # nod
        self.assertTrue(all("studio_blender" in i["message"] for i in found if i["code"] == "W_BACKEND_UNSUPPORTED"))

    def test_gesture_missing_from_the_stage_library_is_flagged_for_stage(self):
        from starforge.stage import controller
        real = controller.implemented_gestures(controller.load_gesture_library())
        with mock.patch.object(controller, "implemented_gestures", lambda lib: set(real) - {"nod"}):
            found = issues(scene(), renderer="stage")
        w = [i for i in found if i["code"] == "W_BACKEND_UNSUPPORTED"]
        self.assertEqual([i["path"] for i in w], ["/tracks/gestures/1/gesture"])
        self.assertIn("stage_blender", w[0]["message"])

    def test_show_config_selects_the_backend_without_a_pin(self):
        """Both shows configure stage.renderer = 'stage'; with no env pin that is the backend validated for."""
        from starforge import render
        env = {k: v for k, v in __import__("os").environ.items() if k != render.RENDERER_ENV}
        with mock.patch.dict("os.environ", env, clear=True):
            self.assertEqual(render.resolve_backend(scene()), "stage")
            found = [i.to_dict() for i in validate_scene(scene())]
        self.assertFalse([i for i in found if i["code"] == "W_BACKEND_UNSUPPORTED"], found)


if __name__ == "__main__":
    unittest.main()
