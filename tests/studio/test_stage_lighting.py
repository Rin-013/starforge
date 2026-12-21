"""Stage lighting planner (starforge/stage/light_rig.py): presets, motivated geometry, moods, determinism."""
import json
import math
import random
import unittest
from pathlib import Path


from starforge.stage import light_rig as L  # noqa: E402

CAM = [0.0, 5.0, 1.6]
SOLO = [{"id": "s", "head": [0.0, 0.0, 1.65], "facing_deg": 0.0}]
PAIR = [{"id": "a", "head": [-0.9, 0.0, 1.62], "facing_deg": 0.0},
        {"id": "b", "head": [0.9, 0.0, 1.48], "facing_deg": 0.0}]
SET_LIGHTS = [
    {"kind": "backdrop", "name": "back", "center": [0, -3.4, 2.25], "size": [12, 4.5], "normal": [0, 1, 0]},
    {"kind": "screen", "name": "wall", "center": [0, -3.38, 2.6], "size": [3.0, 1.7], "normal": [0, 1, 0]},
    {"kind": "practical", "name": "pendant", "position": [2.6, -1.8, 3.2], "kelvin": 2700},
]
REQUIRED = ("broadcast_neutral", "late_night_warm", "newsroom_cool", "dramatic_verdict")


def by(plan, name):
    return next(l for l in plan["lights"] if l["name"] == name)


def horiz(v):
    return [v[0], v[1]]


def dot2(a, b):
    return a[0] * b[0] + a[1] * b[1]


def sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def illum(light):
    """Illuminance proxy at the aim point for same-type lights: energy / distance^2."""
    d = math.dist(light["location"], light["target"])
    return light["energy_w"] / (d * d)


class PresetTests(unittest.TestCase):
    def test_required_presets_exist_and_resolve(self):
        names = L.list_presets()
        for n in REQUIRED:
            self.assertIn(n, names)
        for n in names:
            p = L.get_preset(n)
            self.assertEqual(p["name"], n)
            for k in ("key", "fill", "rim", "kicker", "background", "bounce", "practical", "world", "render"):
                self.assertIn(k, p, f"{n} lacks {k}")
            self.assertTrue(0.25 <= p["fill"]["stops"] <= 5.0, n)
            for role in ("key", "fill", "rim"):
                self.assertTrue(1900 <= p[role]["kelvin"] <= 12000, (n, role))
            self.assertEqual(p["render"]["view_transform"], "AgX")
            self.assertTrue(p["render"]["look"].startswith("AgX"))
            self.assertIn("preview", p["render"]["tiers"])
            self.assertIn("final", p["render"]["tiers"])

    def test_presets_are_distinct_in_contrast_and_colour(self):
        stops = {n: L.get_preset(n)["fill"]["stops"] for n in REQUIRED}
        self.assertGreater(stops["dramatic_verdict"], stops["broadcast_neutral"])
        self.assertLess(stops["newsroom_cool"], stops["broadcast_neutral"])
        self.assertLess(L.get_preset("late_night_warm")["key"]["kelvin"], L.get_preset("newsroom_cool")["key"]["kelvin"])
        self.assertLess(L.get_preset("dramatic_verdict")["background"]["level"],
                        L.get_preset("broadcast_neutral")["background"]["level"])

    def test_extends_chain(self):
        child, parent = L.get_preset("chaos_overdrive"), L.get_preset("late_night_warm")
        self.assertEqual(child["bounce"], parent["bounce"])           # inherited
        self.assertNotEqual(child["key"]["kelvin"], parent["key"]["kelvin"])   # overridden

    def test_unknown_preset_and_bad_inputs(self):
        with self.assertRaises(L.LightPlanError):
            L.get_preset("no_such_preset")
        with self.assertRaises(L.LightPlanError):
            L.plan_lights("broadcast_neutral", subjects=[{"id": "x"}], camera=CAM)
        with self.assertRaises(L.LightPlanError):
            L.plan_lights("broadcast_neutral", subjects=SOLO + SOLO, camera=CAM)
        with self.assertRaises(L.LightPlanError):
            L.plan_lights("broadcast_neutral", subjects=SOLO, camera=[0, 1])

    def test_dict_preset_overrides_merge_over_named(self):
        p = L.get_preset({"extends": "broadcast_neutral", "fill": {"stops": 2.5}})
        self.assertEqual(p["fill"]["stops"], 2.5)
        self.assertEqual(p["key"]["kelvin"], L.get_preset("broadcast_neutral")["key"]["kelvin"])

    def test_kelvin_colours(self):
        warm, cool = L.kelvin_to_rgb(3000), L.kelvin_to_rgb(9000)
        self.assertGreater(warm[0], warm[2])
        self.assertGreater(cool[2], cool[0])
        self.assertAlmostEqual(max(warm), 1.0, places=6)
        self.assertEqual(L.resolve_color({"kelvin": 5600}), L.kelvin_to_rgb(5600))
        self.assertEqual(L.resolve_color([0.1, 0.2, 0.3, 1.0]), [0.1, 0.2, 0.3])


class GeometryTests(unittest.TestCase):
    def check_rig(self, plan, subj, camera, preset):
        P = L.get_preset(preset)
        h, sid = subj["head"], subj["id"]
        key, fill = by(plan, f"{sid}.key"), by(plan, f"{sid}.fill")
        ka = L.light_angles(key["location"], h, camera)
        # key 30-45 deg off the camera axis, on the camera side, above the eye line
        self.assertGreaterEqual(abs(ka["azimuth_deg"]), 30.0 - 1e-3, preset)
        self.assertLessEqual(abs(ka["azimuth_deg"]), 45.0 + 1e-3, preset)
        self.assertGreater(ka["elevation_deg"], 5.0)
        self.assertLessEqual(ka["elevation_deg"], 40.0 + 1e-3)
        self.assertGreater(dot2(horiz(sub(key["location"], h)), horiz(sub(camera, h))), 0.0)
        self.assertEqual(key["target"], [round(c, 5) for c in h])
        # fill on the other side of the camera axis, preset stops under the key
        fa = L.light_angles(fill["location"], h, camera)
        self.assertLess(fa["azimuth_deg"] * ka["azimuth_deg"], 0.0)
        self.assertGreater(dot2(horiz(sub(fill["location"], h)), horiz(sub(camera, h))), 0.0)
        self.assertEqual(key["type"], fill["type"])
        stops = math.log2(illum(key) / illum(fill))
        self.assertAlmostEqual(stops, P["fill"]["stops"], places=3)
        # rim behind the subject and above the head
        rim = by(plan, f"{sid}.rim")
        ra = L.light_angles(rim["location"], h, camera)
        self.assertGreaterEqual(abs(ra["azimuth_deg"]), L.RIM_MIN_BEHIND_DEG - 1e-3)
        self.assertLess(dot2(horiz(sub(rim["location"], h)), horiz(sub(camera, h))), 0.0)
        self.assertGreater(rim["location"][2], h[2])
        self.assertGreater(illum(rim), 0.0)
        for l in (key, fill, rim):
            self.assertEqual(l["subject"], sid)
        kick = [l for l in plan["lights"] if l["name"] == f"{sid}.kicker"]
        if P["kicker"]["ratio"] <= 0:
            self.assertEqual(kick, [], preset)
        if kick:
            self.assertLess(dot2(horiz(sub(kick[0]["location"], h)), horiz(sub(camera, h))), 0.0)
            kk = L.light_angles(kick[0]["location"], h, camera)
            self.assertGreater(kk["azimuth_deg"] * ka["azimuth_deg"], 0.0)   # kicker on the key side

    def test_every_preset_solo_and_pair(self):
        for preset in L.list_presets():
            for subjects in (SOLO, PAIR):
                plan = L.plan_lights(preset, subjects=subjects, camera=CAM, set_lights=SET_LIGHTS)
                for s in subjects:
                    self.check_rig(plan, s, CAM, preset)

    def test_random_configurations(self):
        rng = random.Random(7)
        for _ in range(60):
            preset = rng.choice(L.list_presets())
            subs = [{"id": f"p{i}", "head": [rng.uniform(-2.5, 2.5), rng.uniform(-0.8, 0.8), rng.uniform(1.1, 1.8)],
                     "facing_deg": rng.uniform(-40, 40)} for i in range(rng.randint(1, 3))]
            cam = [rng.uniform(-3, 3), rng.uniform(3.5, 8.0), rng.uniform(1.0, 2.6)]
            plan = L.plan_lights(preset, subjects=subs, camera=cam, set_lights=SET_LIGHTS)
            for s in subs:
                self.check_rig(plan, s, cam, preset)
            for l in plan["lights"]:
                self.assertIn(l["role"], L.LIGHT_ROLES)
                self.assertIn(l["type"], L.LIGHT_TYPES)
                self.assertGreaterEqual(l["energy_w"], 0.0)
                self.assertEqual(len(l["color"]), 3)

    def test_short_lighting_side(self):
        # subject turned toward +X (negative facing_deg) -> key on the side the face turns to (+X)
        s = [{"id": "s", "head": [0, 0, 1.6], "facing_deg": -20}]
        key = by(L.plan_lights("broadcast_neutral", subjects=s, camera=CAM), "s.key")
        self.assertGreater(key["location"][0], 0.0)
        s[0]["facing_deg"] = 20
        key = by(L.plan_lights("broadcast_neutral", subjects=s, camera=CAM), "s.key")
        self.assertLess(key["location"][0], 0.0)
        # broad lighting flips it; explicit camera_left/right are honoured
        broad = L.plan_lights({"extends": "broadcast_neutral", "key": {"side": "broad"}}, subjects=s, camera=CAM)
        self.assertGreater(by(broad, "s.key")["location"][0], 0.0)
        right = L.plan_lights({"extends": "broadcast_neutral", "key": {"side": "camera_right"}}, subjects=SOLO, camera=CAM)
        self.assertLess(by(right, "s.key")["location"][0], 0.0)     # camera at +Y: frame right is world -X

    def test_pair_facing_camera_keys_from_inside(self):
        # each presenter looks straight into the lens -> tie -> key from the inside of the pair (bookends)
        subs = [dict(s, facing_deg=math.degrees(math.atan2(CAM[1] - s["head"][1], CAM[0] - s["head"][0])) - 90.0)
                for s in PAIR]
        plan = L.plan_lights("broadcast_neutral", subjects=subs, camera=CAM)
        self.assertGreater(by(plan, "a.key")["location"][0], PAIR[0]["head"][0])
        self.assertLess(by(plan, "b.key")["location"][0], PAIR[1]["head"][0])
        # straight-ahead facing with an off-axis camera is short-lit (key on the side the face turns to)
        plan = L.plan_lights("broadcast_neutral", subjects=PAIR, camera=CAM)
        self.assertLess(by(plan, "a.key")["location"][0], PAIR[0]["head"][0])

    def test_clamps_out_of_range_preset_angles(self):
        p = {"extends": "broadcast_neutral", "key": {"azimuth_deg": 80, "elevation_deg": 70}, "fill": {"stops": 9}}
        plan = L.plan_lights(p, subjects=SOLO, camera=CAM)
        ka = L.light_angles(by(plan, "s.key")["location"], SOLO[0]["head"], CAM)
        self.assertAlmostEqual(abs(ka["azimuth_deg"]), 45.0, places=3)
        self.assertAlmostEqual(ka["elevation_deg"], 40.0, places=3)
        self.assertAlmostEqual(math.log2(illum(by(plan, "s.key")) / illum(by(plan, "s.fill"))), 5.0, places=3)

    def test_rim_never_behind_backdrop(self):
        tight = [{"kind": "backdrop", "center": [0, -0.7, 2.0], "size": [8, 4], "normal": [0, 1, 0]}]
        for preset in L.list_presets():
            plan = L.plan_lights(preset, subjects=SOLO, camera=CAM, set_lights=tight)
            self.assertTrue(any(l["role"] == "rim" for l in plan["lights"]))
            for l in plan["lights"]:
                if l["role"] in ("rim", "kicker"):
                    self.assertGreaterEqual(l["location"][1], -0.7 + L.BACKDROP_MARGIN_M - 1e-6, (preset, l["name"]))

    def test_set_lights_washes_bounce_practicals(self):
        plan = L.plan_lights("broadcast_neutral", subjects=PAIR, camera=CAM, set_lights=SET_LIGHTS)
        washes = [l for l in plan["lights"] if l["role"] == "background"]
        self.assertGreaterEqual(len(washes), 2)
        for w in washes:
            self.assertEqual(w["type"], "SPOT")
            self.assertAlmostEqual(w["target"][1], -3.4, places=4)     # aimed at the backdrop
            self.assertGreater(w["location"][1], -3.4)                  # hung in front of it
            self.assertGreater(w["location"][2], w["target"][2])
        bounce = by(plan, "bounce.wall")
        self.assertEqual(bounce["role"], "bounce")
        self.assertGreater(bounce["target"][1], bounce["location"][1])  # faces the stage (+Y)
        self.assertEqual([bounce["size"], bounce["size_y"]], [3.0, 1.7])
        prac = by(plan, "practical.pendant")
        self.assertEqual(prac["role"], "practical")
        self.assertEqual(prac["color"], [round(c, 5) for c in L.kelvin_to_rgb(2700)])
        self.assertEqual(plan["backdrop"]["center"], [0, -3.4, 2.25])
        stage = [l for l in plan["lights"] if l["name"] == "wash.stage"]
        self.assertEqual(len(stage), 1)
        self.assertGreater(stage[0]["location"][1], 0.0)                 # front wash hangs on the camera side
        self.assertEqual(plan["world"]["hdri"], L.HDRI_PATH)
        self.assertLess(plan["world"]["strength"], 0.3)

    def test_set_lights_from_anchors(self):
        anchors = {"screens": {"led": {"center": [0, -3, 2], "size": [4, 2], "normal": [0, 1, 0]}}}
        sl = L.set_lights_from_anchors(anchors, [{"name": "lamp", "position": [1, 1, 2]}])
        plan = L.plan_lights("newsroom_cool", subjects=SOLO, camera=CAM, set_lights=sl)
        self.assertTrue(any(l["name"] == "bounce.led" for l in plan["lights"]))
        self.assertTrue(any(l["name"] == "practical.lamp" for l in plan["lights"]))


class RenderAndMoodTests(unittest.TestCase):
    def test_render_tiers(self):
        plan = L.plan_lights("late_night_warm", subjects=SOLO, camera=CAM)
        pv, fi = L.render_settings(plan, "preview"), L.render_settings(plan, "final")
        self.assertGreater(fi["samples"], pv["samples"])
        self.assertFalse(pv["haze"]["enabled"])
        self.assertTrue(fi["haze"]["enabled"])
        self.assertFalse(pv["motion_blur"]["enabled"])
        self.assertTrue(fi["motion_blur"]["enabled"])
        self.assertTrue(fi["glare"]["enabled"])
        self.assertIn(fi["glare"]["type"], ("BLOOM", "FOG_GLOW"))
        self.assertEqual(fi["view_transform"], "AgX")
        self.assertIn("avatar_shading", fi)
        with self.assertRaises(L.LightPlanError):
            L.render_settings(plan, "ultra")

    def test_determinism(self):
        a = L.plan_lights("dramatic_verdict", subjects=PAIR, camera=CAM, set_lights=SET_LIGHTS)
        b = L.plan_lights("dramatic_verdict", subjects=PAIR, camera=CAM, set_lights=SET_LIGHTS)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        moods = [{"time": 1.0, "preset": "late_night_warm", "blend_s": 2.0}]
        self.assertEqual(json.dumps(L.mood_at(a, moods, 1.7), sort_keys=True),
                         json.dumps(L.mood_at(a, moods, 1.7), sort_keys=True))
        json.dumps(a)   # JSON-safe

    def test_mood_endpoints_and_blend(self):
        base = L.plan_lights("broadcast_neutral", subjects=PAIR, camera=CAM, set_lights=SET_LIGHTS)
        target = L.plan_lights("dramatic_verdict", subjects=PAIR, camera=CAM, set_lights=SET_LIGHTS)
        moods = [{"time": 2.0, "preset": "dramatic_verdict", "blend_s": 1.0}]
        before = L.mood_at(base, moods, 1.0)
        after = L.mood_at(base, moods, 3.5)
        self.assertEqual(before["preset"], "broadcast_neutral")
        self.assertEqual(json.dumps(before["lights"]), json.dumps(base["lights"]))
        self.assertEqual(after["preset"], "dramatic_verdict")
        self.assertEqual([l["name"] for l in after["lights"]], [l["name"] for l in target["lights"]])
        for x, y in zip(after["lights"], target["lights"]):
            self.assertAlmostEqual(x["energy_w"], y["energy_w"], places=3)
            for c1, c2 in zip(x["color"], y["color"]):
                self.assertAlmostEqual(c1, c2, places=3)
        mid = L.mood_at(base, moods, 2.5)
        self.assertIn(">", mid["preset"])
        ks = [by(p, "a.key")["energy_w"] for p in (base, mid, target)]
        self.assertTrue(min(ks[0], ks[2]) - 1e-6 <= ks[1] <= max(ks[0], ks[2]) + 1e-6)
        st = math.log2(illum(by(mid, "a.key")) / illum(by(mid, "a.fill")))
        self.assertTrue(1.5 < st < 3.0)
        self.assertGreater(mid["world"]["strength"], target["world"]["strength"])
        self.assertLess(mid["world"]["strength"], base["world"]["strength"])

    def test_mood_continuity(self):
        base = L.plan_lights("late_night_warm", subjects=SOLO, camera=CAM, set_lights=SET_LIGHTS)
        moods = [{"time": 0.5, "preset": "newsroom_cool", "blend_s": 1.5},
                 {"time": 1.2, "preset": "dramatic_verdict", "blend_s": 0.8}]   # interrupts the first blend
        prev = None
        for i in range(0, 161):
            t = i * 0.02
            plan = L.mood_at(base, moods, t)
            e = by(plan, "s.key")["energy_w"]
            if prev is not None:
                self.assertLess(abs(e - prev), 4.0, t)
            prev = e

    def test_mood_with_preset_name(self):
        params = L.mood_at("broadcast_neutral", [{"time": 0, "preset": "newsroom_cool", "blend_s": 0}], 0.0)
        self.assertEqual(params["key"]["kelvin"], L.get_preset("newsroom_cool")["key"]["kelvin"])
        plan = L.mood_at("broadcast_neutral", [], 3.0, subjects=SOLO, camera=CAM)
        self.assertEqual(plan["preset"], "broadcast_neutral")

    def test_blend_presets_endpoints(self):
        a = L.blend_presets("broadcast_neutral", "dramatic_verdict", 0.0)
        b = L.blend_presets("broadcast_neutral", "dramatic_verdict", 1.0)
        self.assertEqual(a["fill"]["stops"], L.get_preset("broadcast_neutral")["fill"]["stops"])
        self.assertEqual(b["fill"]["stops"], L.get_preset("dramatic_verdict")["fill"]["stops"])
        m = L.blend_presets("broadcast_neutral", "dramatic_verdict", 0.5)
        self.assertAlmostEqual(m["fill"]["stops"], (a["fill"]["stops"] + b["fill"]["stops"]) / 2)
        self.assertEqual(len(m["background"]["colors"]), 2)


if __name__ == "__main__":
    unittest.main()
