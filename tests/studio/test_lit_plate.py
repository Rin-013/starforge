"""Starforge motion-graphics lighting: brand colours survive, form is added, metal keeps its hue."""
import colorsys
import sys
import unittest
from pathlib import Path

import numpy as np


from starforge.broadcast.graphics import Graphics  # noqa: E402
from starforge.lighting import LightSet, apply_shine, light_sprite  # noqa: E402
from starforge.lighting.lit import linear_to_srgb, srgb_to_linear  # noqa: E402

NAVY, GOLD = (23, 40, 62), (197, 165, 106)


def panel(w=240, h=120, plate_w=50):
    """Navy panel with a gold plate on the left carrying dark cut-out text-like bars."""
    s = np.zeros((h, w, 4), np.uint8)
    s[...] = (*NAVY, 255)
    s[:, :plate_w, :3] = GOLD
    s[50:70, 12:38, :3] = NAVY          # 'lettering' inside the plate
    return s


class LightingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.L = LightSet.from_preset("broadcast_neutral")

    def test_srgb_roundtrip(self):
        x = np.linspace(0, 1, 257, dtype=np.float32)
        self.assertLess(np.abs(linear_to_srgb(srgb_to_linear(x)) - x).max(), 1e-5)

    def test_preset_lights_are_normalized_and_face_camera(self):
        flat = sum(c * max(0.0, float(d[2])) for d, c in zip(self.L.directions, self.L.colors))
        self.assertAlmostEqual(float(np.max(flat)), 1.0, places=4)
        for d in self.L.directions:
            self.assertAlmostEqual(float(np.linalg.norm(d)), 1.0, places=5)

    def test_flat_interior_keeps_exact_brand_colour(self):
        s = panel()
        lit = light_sprite(s, lights=self.L)
        self.assertTrue(np.array_equal(lit[..., 3], s[..., 3]), "alpha must be untouched")
        interior = lit[30:90, 120:200, :3].astype(int)
        self.assertLessEqual(np.abs(interior - np.array(NAVY)).max(), 1)

    def test_edges_get_form(self):
        s = panel()
        s[:, :, 3] = 0
        s[10:110, 60:230, 3] = 255     # an opaque card with transparent surround -> bevelled rim
        lit = light_sprite(s, lights=self.L, bevel_px=6)
        rim = np.abs(lit[10:16, 80:200, :3].astype(int) - s[10:16, 80:200, :3].astype(int)).mean()
        self.assertGreater(rim, 1.0, "bevel should change the rim")

    def test_metal_keeps_gold_hue(self):
        lit = light_sprite(panel(), lights=self.L)
        h0 = colorsys.rgb_to_hsv(*(np.array(GOLD) / 255))[0]
        px = lit[5:115, 3:47, :3].reshape(-1, 3) / 255.0
        hues = np.array([colorsys.rgb_to_hsv(*p)[0] for p in px if p.max() > 0.45])
        self.assertLess(np.abs(hues - h0).max(), 0.03)

    def test_no_halo_around_cutout_lettering(self):
        lit = light_sprite(panel(), lights=self.L)
        letter = lit[54:66, 16:34, :3].astype(int)
        self.assertLessEqual(np.abs(letter - np.array(NAVY)).max(), 2)

    def test_shine_offscreen_is_identity_and_onscreen_brightens_metal_only(self):
        lit, plate = light_sprite(panel(), lights=self.L, return_mask=True)
        self.assertTrue(np.array_equal(apply_shine(lit, plate, -2.0), lit))
        sh = apply_shine(lit, plate, 0.1)
        self.assertGreater(int(sh[:, :50, :3].astype(int).sum()), int(lit[:, :50, :3].astype(int).sum()))
        self.assertTrue(np.array_equal(sh[:, 60:, :3], lit[:, 60:, :3]))

    def test_deterministic(self):
        a = light_sprite(panel(), lights=self.L, sweep=0.4)
        b = light_sprite(panel(), lights=LightSet.from_preset("broadcast_neutral"), sweep=0.4)
        self.assertTrue(np.array_equal(a, b))

    def test_graphics_theme_switch(self):
        theme = {"lighting": {"preset": "broadcast_neutral", "sweep": True}}
        g, plain = Graphics(theme), Graphics({})
        spr = plain.lower_third("Name", "Role", "TAG")
        self.assertIs(plain.lit(spr), spr, "no lighting block -> sprite untouched")
        lit = g.lit(g.lower_third("Name", "Role", "TAG"))
        self.assertEqual(lit.shape, spr.shape)
        self.assertIs(g.lit(g.lower_third("Name", "Role", "TAG")), lit, "lit sprites are cached")
        mid = g.lit(g.lower_third("Name", "Role", "TAG"), local=0.25 + 0.45)
        self.assertFalse(np.array_equal(mid, lit), "sweep runs while the graphic enters")

    def test_all_presets_build(self):
        for p in ("broadcast_neutral", "dramatic_reveal", "chaos_overdrive", "warm_archival"):
            ls = LightSet.from_preset(p)
            self.assertGreaterEqual(len(ls.directions), 1)


if __name__ == "__main__":
    unittest.main()
