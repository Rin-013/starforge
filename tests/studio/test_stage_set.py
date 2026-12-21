"""Stage sets (starforge.stage.set_spec): validation, normalization, anchors, schema, show sets, guards."""
from __future__ import annotations

import copy
import json
import math
import re
import subprocess
import sys
import unittest
from pathlib import Path

from starforge.project import ENGINE, ROOT

from starforge.stage import set_spec  # noqa: E402
from starforge.stage.set_spec import SetSpecError, load_set, set_anchors, validate_set  # noqa: E402

EXAMPLE = str(ENGINE / "stage" / "sets" / "example_talk_show.json")
SHOW_SETS = ("shows/demo_show/stage/set.json", "shows/demo_sports/stage/set.json")
CATALOGUE = json.loads((ENGINE / "schemas/issue_codes.json").read_text(encoding="utf-8"))["codes"]
ISSUE_SCHEMA = json.loads((ENGINE / "schemas/issue.schema.json").read_text(encoding="utf-8"))


def minimal(**over):
    doc = {"schema": "starforge.stage_set/1", "id": "t",
           "modules": [{"type": "floor", "id": "floor"},
                       {"type": "monitor", "id": "mon", "position": [2, -1, 1.6], "rotation_deg": -45}],
           "marks": {"a": {"position": [-0.8, 0, 0]}, "b": {"position": [0.8, 0, 0], "facing_deg": 5}},
           "screens": {"monitor": {"module": "mon"}}}
    doc.update(over)
    return doc


def codes(issues):
    return [(i["code"], i["path"]) for i in issues]


def errors_of(doc):
    try:
        load_set(doc, root=ROOT)
    except SetSpecError as exc:
        return exc.issues
    return []


class TestShowSets(unittest.TestCase):
    def test_all_committed_sets_load_clean(self):
        for path in (EXAMPLE,) + SHOW_SETS:
            with self.subTest(path=path):
                spec = load_set(path, root=ROOT)
                self.assertEqual(spec["issues"], [], path)
                self.assertEqual(spec["schema"], set_spec.SCHEMA)
                a = set_anchors(spec)
                self.assertGreaterEqual(len(a["marks"]), 2)
                self.assertTrue(a["screens"])
                self.assertIn("monitor", a["look_targets"])
                self.assertIn("camera_main", a["look_targets"])

    def test_committed_sets_match_published_schema(self):
        import jsonschema
        schema = json.loads((ENGINE / "schemas/stage_set.schema.json").read_text(encoding="utf-8"))
        for path in (EXAMPLE,) + SHOW_SETS:
            doc = json.loads((ROOT / path).read_text(encoding="utf-8"))
            errs = list(jsonschema.Draft202012Validator(schema).iter_errors(doc))
            self.assertEqual([e.message for e in errs], [], path)

    def test_fan_review_set_layout(self):
        a = set_anchors(load_set(SHOW_SETS[0], root=ROOT))
        marks = a["marks"]
        self.assertEqual(list(marks), ["seat_left", "seat_center", "seat_right"])
        xs = [m["position"][0] for m in marks.values()]
        self.assertEqual(xs, sorted(xs))                       # same left-to-right order as the legacy cast
        self.assertTrue(all(m["seat"] == "stand" for m in marks.values()))
        # bench at standing height in front of the presenters, presenters on the riser
        desk = a["desk"]
        self.assertAlmostEqual(desk["top_z"], 1.11, places=3)
        for m in marks.values():
            self.assertLess(m["position"][1], desk["back_y"])
            self.assertAlmostEqual(m["position"][2], 0.15)
            self.assertLess(desk["back_y"] - m["position"][1], 0.4)   # within reach of a hand on the bench
        mon = a["screens"]["monitor"]
        self.assertTrue(mon["primary"])
        self.assertEqual(a["look_targets"]["monitor"], mon["center"])
        self.assertGreater(mon["normal"][1], 0)                # faces the audience side
        self.assertIn("demo", a["props"])
        self.assertIn("demo", a["look_targets"])
        self.assertTrue(a["practicals"])
        self.assertGreater(a["camera_zone"]["min"][1], max(m["position"][1] for m in marks.values()))

    def test_sports_set_layout(self):
        spec = load_set(SHOW_SETS[1], root=ROOT)
        a = set_anchors(spec)
        self.assertEqual(len(a["marks"]), 3)
        desk = a["desk"]
        self.assertAlmostEqual(desk["top_z"], 1.05, places=3)
        arc = desk["arc"]
        self.assertTrue(arc["concave_toward_camera"])
        for name, m in a["marks"].items():
            d = math.dist(m["position"][:2], arc["center"][:2])
            self.assertGreater(d, arc["radius_back"], name)        # behind the desk
            self.assertLess(d - arc["radius_back"], 0.45, name)     # close enough to stand at it
        replay = a["screens"]["replay"]
        self.assertTrue(replay["primary"])
        self.assertEqual(a["look_targets"]["monitor"], replay["center"])
        self.assertEqual(a["look_targets"]["replay"], replay["center"])
        # the replay screen sits to one side and faces the presenters/cameras
        self.assertLess(replay["center"][0], -3)
        self.assertGreater(replay["normal"][0], 0.5)
        self.assertGreater(replay["normal"][1], 0)
        self.assertGreaterEqual(len(a["screens"]), 4)               # replay + backdrop + secondary screens
        ids = {m["id"]: m for m in spec["modules"]}
        self.assertEqual(ids["anchor_desk"]["params"]["shape"], "curved")


class TestValidation(unittest.TestCase):
    def test_minimal_loads_and_normalizes(self):
        spec = load_set(minimal(), root=ROOT)
        mon = next(m for m in spec["modules"] if m["id"] == "mon")
        self.assertEqual(mon["rotation_deg"], [0.0, 0.0, -45.0])
        self.assertEqual(mon["params"]["size"], [1.6, 0.9])          # defaults filled
        self.assertEqual(mon["materials"]["housing"], "plastic")
        self.assertEqual(spec["marks"]["a"], {"position": [-0.8, 0.0, 0.0], "facing_deg": 0.0, "seat": "stand"})
        self.assertIs(load_set(spec), spec)                          # already normalized
        self.assertEqual(spec["camera_zone"], set_spec.DEFAULT_ZONE)

    def test_unknown_module_type_did_you_mean(self):
        doc = minimal()
        doc["modules"].append({"type": "led_wal", "id": "w"})
        issues = errors_of(doc)
        iss = next(i for i in issues if i["code"] == "E_SET_UNKNOWN_MODULE")
        self.assertEqual(iss["path"], "/modules/2/type")
        self.assertEqual(iss["did_you_mean"][0], "led_wall")
        self.assertEqual(iss["fix"], [{"op": "replace", "path": "/modules/2/type", "value": "led_wall"}])

    def test_missing_marks(self):
        for marks in (None, {}):
            doc = minimal()
            doc.pop("marks")
            if marks is not None:
                doc["marks"] = marks
            self.assertIn(("E_SET_NO_MARKS", "/marks"), codes(errors_of(doc)))

    def test_overlapping_marks(self):
        doc = minimal(marks={"a": {"position": [0, 0, 0]}, "b": {"position": [0.3, 0.1, 0]}})
        issues = errors_of(doc)
        self.assertIn(("E_SET_MARKS_OVERLAP", "/marks/b/position"), codes(issues))

    def test_bad_seat_and_position(self):
        doc = minimal(marks={"a": {"position": [0, 0, 0], "seat": "stnad"}, "b": {"position": "left"}})
        issues = errors_of(doc)
        seat = next(i for i in issues if i["path"] == "/marks/a/seat")
        self.assertEqual(seat["did_you_mean"], ["stand"])
        self.assertIn(("E_SET_BAD_VALUE", "/marks/b/position"), codes(issues))

    def test_unknown_material(self):
        doc = minimal(materials={"navy": {"preset": "painted_wall", "color": [0, 0, .1]}})
        doc["modules"][0]["material"] = "navvy"
        issues = errors_of(doc)
        iss = next(i for i in issues if i["code"] == "E_SET_UNKNOWN_MATERIAL")
        self.assertEqual(iss["path"], "/modules/0/material")
        self.assertIn("navy", iss["did_you_mean"])
        doc = minimal(materials={"x": {"preset": "epoxy_flor"}})
        iss = next(i for i in errors_of(doc) if i["code"] == "E_SET_UNKNOWN_MATERIAL")
        self.assertEqual((iss["path"], iss["did_you_mean"][0]), ("/materials/x/preset", "epoxy_floor"))

    def test_unknown_param_is_warning_with_suggestion(self):
        doc = minimal()
        doc["modules"][1]["sizee"] = [2, 1]
        spec = load_set(doc, root=ROOT)
        iss = next(i for i in spec["issues"] if i["code"] == "W_SET_UNKNOWN_PARAM")
        self.assertEqual(iss["severity"], "warning")
        self.assertEqual(iss["path"], "/modules/1/sizee")
        self.assertEqual(iss["did_you_mean"][0], "size")

    def test_bad_param_type_and_enum(self):
        doc = minimal()
        doc["modules"][1]["size"] = [1, "x"]
        doc["modules"][1]["mount"] = "flor"
        issues = errors_of(doc)
        self.assertIn(("E_SET_BAD_VALUE", "/modules/1/size"), codes(issues))
        mount = next(i for i in issues if i["path"] == "/modules/1/mount")
        self.assertEqual(mount["did_you_mean"], ["floor"])

    def test_screen_must_name_a_screen_module(self):
        doc = minimal(screens={"monitor": {"module": "floor"}})
        self.assertIn(("E_SET_UNKNOWN_SCREEN_MODULE", "/screens/monitor/module"), codes(errors_of(doc)))
        doc = minimal(screens={"monitor": {"module": "monn"}})
        iss = next(i for i in errors_of(doc) if i["code"] == "E_SET_UNKNOWN_SCREEN_MODULE")
        self.assertEqual(iss["did_you_mean"], ["mon"])

    def test_duplicate_ids_and_schema(self):
        doc = minimal(schema="starforge.stage_set/0")
        doc["modules"].append({"type": "floor", "id": "floor"})
        cs = codes(errors_of(doc))
        self.assertIn(("E_SET_DUPLICATE_ID", "/modules/2/id"), cs)
        self.assertIn(("E_SET_SCHEMA", "/schema"), cs)

    def test_image_paths(self):
        doc = minimal()
        doc["modules"].append({"type": "logo_plane", "id": "logo", "image": "C:/x.png"})
        self.assertIn(("E_SET_BAD_PATH", "/modules/2/image"), codes(errors_of(doc)))
        doc = minimal()
        doc["modules"].append({"type": "logo_plane", "id": "logo", "image": "../outside.png"})
        self.assertIn(("E_SET_BAD_PATH", "/modules/2/image"), codes(errors_of(doc)))
        doc = minimal()
        doc["modules"].append({"type": "logo_plane", "id": "logo", "image": "shows/none/missing.png"})
        spec = load_set(doc, root=ROOT)
        self.assertIn(("W_SET_IMAGE_MISSING", "/modules/2/image"), codes(spec["issues"]))

    def test_logo_height_from_png_aspect(self):
        doc = minimal()
        doc["modules"].append({"type": "logo_plane", "id": "logo", "image": "shows/demo_sports/branding/logo.png",
                               "size": [1.2, 0]})
        spec = load_set(doc, root=ROOT)
        logo = next(m for m in spec["modules"] if m["id"] == "logo")
        self.assertAlmostEqual(logo["params"]["size"][1], 0.9, places=3)   # 960x720

    def test_mark_on_riser_height_and_blocked(self):
        doc = minimal()
        doc["modules"].append({"type": "riser", "id": "riser", "position": [0, 0, 0], "size": [4, 2], "height": .15})
        doc["modules"].append({"type": "bench", "id": "bench", "position": [0.8, 0, .15], "width": 1, "depth": .6})
        spec = load_set(doc, root=ROOT)
        h = [i for i in spec["issues"] if i["code"] == "W_SET_MARK_HEIGHT"]
        self.assertEqual(len(h), 2)
        self.assertEqual(h[0]["fix"], [{"op": "replace", "path": "/marks/a/position/2", "value": 0.15}])
        self.assertIn(("W_SET_MARK_BLOCKED", "/marks/b/position"), codes(spec["issues"]))

    def test_aliases(self):
        doc = minimal()
        doc["modules"] += [{"type": "skyline", "id": "sky", "city": False}, {"type": "chair", "id": "chair"}]
        spec = load_set(doc, root=ROOT)
        mods = {m["id"]: m for m in spec["modules"]}
        self.assertEqual((mods["sky"]["type"], mods["sky"]["params"]["city"]), ("window", False))
        self.assertEqual((mods["chair"]["type"], mods["chair"]["params"]["back"]), ("stool", True))

    def test_colors_normalized(self):
        doc = minimal()
        doc["modules"].append({"type": "light_panel", "id": "p", "color": {"kelvin": 2700}})
        spec = load_set(doc, root=ROOT)
        c = next(m for m in spec["modules"] if m["id"] == "p")["params"]["color"]
        self.assertEqual(len(c), 3)
        self.assertAlmostEqual(max(c), 1.0)
        self.assertGreater(c[0], c[2])
        w = set_spec.kelvin_to_rgb(6500)
        self.assertLess(max(w) - min(w), .15)

    def test_validate_set_never_raises(self):
        self.assertTrue(validate_set({"schema": "nope"}))
        self.assertEqual(validate_set(EXAMPLE, root=ROOT), [])

    def test_missing_file(self):
        with self.assertRaises(SetSpecError) as ctx:
            load_set("shows/none/stage/set.json", root=ROOT)
        self.assertEqual(ctx.exception.issues[0]["code"], "E_SET_FILE")


class TestAnchorsGeometry(unittest.TestCase):
    def test_screen_geometry_follows_rotation(self):
        a = set_anchors(load_set(minimal(), root=ROOT))
        s = a["screens"]["monitor"]
        self.assertEqual(s["center"], [2.0, -1.0, 1.6])
        self.assertAlmostEqual(s["normal"][0], math.sin(math.radians(45)), places=5)
        self.assertAlmostEqual(s["normal"][1], math.cos(math.radians(45)), places=5)
        self.assertEqual(s["size"], [1.6, 0.9])
        self.assertIsNone(a["desk"])

    def test_led_wall_center_and_desk(self):
        doc = minimal()
        doc["modules"] += [{"type": "led_wall", "id": "wall", "position": [0, -3, .5], "size": [6, 2]},
                           {"type": "desk", "id": "desk", "position": [0, 1, 0], "shape": "straight", "width": 3,
                            "depth": .8, "height": 1.05}]
        doc["screens"]["wall"] = {"module": "wall"}
        doc["anchors"] = {"prop": [1, 1, 1.05]}
        a = set_anchors(load_set(doc, root=ROOT))
        self.assertEqual(a["screens"]["wall"]["center"], [0.0, -3.0, 1.5])
        self.assertEqual(a["desk"]["top_z"], 1.05)
        self.assertAlmostEqual(a["desk"]["front_y"], 1.4)
        self.assertAlmostEqual(a["desk"]["back_y"], 0.6)
        self.assertEqual(a["look_targets"]["desk"], [0.0, 1.0, 1.05])
        self.assertEqual(a["props"]["prop"]["position"], [1.0, 1.0, 1.05])
        self.assertTrue(a["screens"]["monitor"]["primary"])

    def test_rotation_matrix_matches_blender_xyz(self):
        # +Y rotated by yaw 90 (toward -X), and a 90 degree X tilt sends +Y to +Z
        m = {"position": [0, 0, 0], "rotation_deg": [0, 0, 90]}
        self.assertEqual([round(v, 6) for v in set_spec.dir_to_world(m, [0, 1, 0])], [-1.0, 0.0, 0.0])
        m = {"position": [0, 0, 0], "rotation_deg": [90, 0, 0]}
        self.assertEqual([round(v, 6) for v in set_spec.dir_to_world(m, [0, 1, 0])], [0.0, 0.0, 1.0])

    def test_practicals_default(self):
        doc = minimal()
        doc["modules"] += [{"type": "pendant", "id": "pend", "position": [0, 0, 4], "drop": 1.0},
                           {"type": "led_strip", "id": "strip", "position": [-1, 0, 0], "length": 2}]
        a = set_anchors(load_set(doc, root=ROOT))
        byid = {p["module"]: p for p in a["practicals"]}
        self.assertEqual(set(byid), {"pend", "strip"})
        self.assertLess(byid["pend"]["position"][2], 3.0)
        self.assertEqual(byid["strip"]["position"], [0.0, 0.0, 0.0])


class TestCatalogueAndSchema(unittest.TestCase):
    def test_issue_codes_catalogued_and_shaped(self):
        import jsonschema
        src = (ENGINE / "stage/set_spec.py").read_text(encoding="utf-8")
        found = set(re.findall(r"[\"']([EWI]_SET_[A-Z0-9_]+)[\"']", src))
        self.assertGreaterEqual(len(found), 10)
        self.assertEqual(sorted(found - set(CATALOGUE)), [])
        bad = minimal(schema="x", marks={"a": {"position": [0, 0, 0]}, "b": {"position": [0, 0.1, 0], "seat": "sit"}})
        bad["modules"] += [{"type": "chiar", "id": "c"}, {"type": "floor", "id": "floor", "extra": 1},
                           {"type": "logo_plane", "id": "l", "image": "/abs.png"}]
        bad["screens"] = {"s": {"module": "nope"}}
        issues = validate_set(bad, root=ROOT)
        self.assertGreaterEqual(len({i["code"] for i in issues}), 6)
        for i in issues:
            jsonschema.validate(i, ISSUE_SCHEMA)
            self.assertEqual(CATALOGUE[i["code"]]["severity"], i["severity"], i["code"])
            if i["auto_fixable"]:
                self.assertTrue(i.get("fix"))

    def test_committed_schema_is_current(self):
        import jsonschema
        committed = json.loads((ENGINE / "schemas/stage_set.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(committed, json.loads(json.dumps(set_spec.json_schema())),
                         "regenerate: starforge/schemas/stage_set.schema.json from set_spec.json_schema()")
        jsonschema.Draft202012Validator.check_schema(committed)
        self.assertEqual(committed["$id"], "starforge://schema/stage_set")
        for name, d in committed["$defs"].items():
            if name.startswith("module_"):
                missing = [k for k, v in d["properties"].items() if "description" not in v]
                self.assertEqual(missing, [], name)
        self.assertEqual(sorted(committed["$defs"]["module"]["properties"]["type"]["enum"]),
                         sorted(list(set_spec.MODULE_TYPES) + list(set_spec.TYPE_ALIASES)))

    def test_schema_rejects_bad_param_type(self):
        import jsonschema
        schema = json.loads((ENGINE / "schemas/stage_set.schema.json").read_text(encoding="utf-8"))
        doc = minimal()
        doc["modules"][1]["size"] = "big"
        self.assertTrue(list(jsonschema.Draft202012Validator(schema).iter_errors(doc)))


class TestGuards(unittest.TestCase):
    FORBIDDEN = ("ada", "bo reed", "cy marsh", "demo_show", "demo_sports")

    def test_no_show_or_presenter_names_in_stage_engine(self):
        stage = ENGINE / "stage"
        files = sorted(stage.glob("*.py")) + sorted(stage.rglob("*.json"))
        self.assertTrue(any(p.name == "set_spec.py" for p in files))
        for p in files:
            text = p.read_text(encoding="utf-8").lower()
            for word in self.FORBIDDEN:
                self.assertIsNone(re.search(rf"\b{word}\b", text), f"{word!r} in {p.relative_to(ENGINE)}")

    def test_pure_modules_do_not_import_bpy(self):
        code = ("import sys, starforge.stage, starforge.stage.set_spec as s; "
                "s.set_anchors(s.load_set(sys.argv[1])); "
                "print(any(m in sys.modules for m in ('bpy', 'mathutils', 'bmesh')))")
        r = subprocess.run([sys.executable, "-c", code, EXAMPLE], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "False")

    def test_package_lazy_helpers(self):
        import starforge.stage as stage
        self.assertTrue(stage.__version__)
        self.assertIs(stage.load_set, load_set)
        with self.assertRaises(AttributeError):
            stage.not_a_thing  # noqa: B018

    def test_set_inputs_not_mutated(self):
        doc = minimal()
        before = copy.deepcopy(doc)
        load_set(doc, root=ROOT)
        self.assertEqual(doc, before)


if __name__ == "__main__":
    unittest.main()
