"""Procedural Blender materials for stage sets (bpy only; import inside Blender).

Every material is a node tree built from data (``set_spec.MATERIAL_PRESETS`` + per-set overrides); the
only images are project files (logos, screen content). Screens carry an Image Texture node named
``ScreenImage`` that can be swapped at render time with ``set_screen_image(mat, image)``.
"""
from __future__ import annotations

import math
from pathlib import Path

import bpy

from .set_spec import MATERIAL_PRESETS

SCREEN_IMAGE_NODE = "ScreenImage"
SCREEN_MAPPING_NODE = "ScreenMapping"
SCREEN_MIX_NODE = "ScreenImageMix"


# ------------------------------------------------------------------------------------ node helpers
class _NT:
    """Tiny node-tree builder."""

    def __init__(self, mat):
        self.mat = mat
        self.nt = mat.node_tree
        self.nodes, self.links = self.nt.nodes, self.nt.links
        self._x = -200

    def node(self, kind, **props):
        n = self.nodes.new(kind)
        n.location = (self._x, len(self.nodes) * -40)
        self._x -= 40
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def link(self, a, b):
        self.links.new(a, b)

    def value(self, v, label=None):
        n = self.node("ShaderNodeValue")
        n.outputs[0].default_value = v
        if label:
            n.name = n.label = label
        return n.outputs[0]

    def math(self, op, a, b=None, clamp=False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                self.link(v, n.inputs[i])
        return n.outputs[0]

    def vmath(self, op, a, b=None):
        n = self.node("ShaderNodeVectorMath", operation=op)
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (tuple, list)):
                n.inputs[i].default_value = v
            else:
                self.link(v, n.inputs[i])
        return n.outputs[0]

    def mix(self, fac, a, b, blend="MIX"):
        n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        fin = n.inputs[0]
        ain = next(s for s in n.inputs if s.name == "A" and s.type == "RGBA")
        bin_ = next(s for s in n.inputs if s.name == "B" and s.type == "RGBA")
        for sock, v in ((fin, fac), (ain, a), (bin_, b)):
            if isinstance(v, (int, float)):
                sock.default_value = v
            elif isinstance(v, (tuple, list)):
                sock.default_value = (*v[:3], 1.0)
            else:
                self.link(v, sock)
        return next(s for s in n.outputs if s.type == "RGBA")

    def rgb(self, c):
        n = self.node("ShaderNodeRGB")
        n.outputs[0].default_value = (*c[:3], 1.0)
        return n.outputs[0]

    def coord(self, kind="Object"):
        tc = self.nodes.get("_tc") or self.node("ShaderNodeTexCoord")
        tc.name = "_tc"
        return tc.outputs[kind]

    def noise(self, vec, scale, detail=3.0, rough=.5, dims="3D"):
        n = self.node("ShaderNodeTexNoise", noise_dimensions=dims)
        self.link(vec, n.inputs["Vector"])
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = rough
        return n.outputs["Fac"]

    def maprange(self, v, a, b, c, d):
        n = self.node("ShaderNodeMapRange", clamp=True)
        self.link(v, n.inputs["Value"])
        for name, val in (("From Min", a), ("From Max", b), ("To Min", c), ("To Max", d)):
            n.inputs[name].default_value = val
        return n.outputs["Result"]

    def bump(self, height, strength, distance=.02):
        n = self.node("ShaderNodeBump")
        n.inputs["Strength"].default_value = strength
        n.inputs["Distance"].default_value = distance
        self.link(height, n.inputs["Height"])
        return n.outputs["Normal"]


def _new_material(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    return mat, _NT(mat), bsdf


def _set(bsdf, name, value):
    if name in bsdf.inputs:
        sock = bsdf.inputs[name]
        if isinstance(value, (tuple, list)):
            sock.default_value = (*value[:3], 1.0) if len(sock.default_value) == 4 else tuple(value[:3])
        else:
            sock.default_value = value


def _blend(mat, alpha):
    if alpha < 1.0:
        for attr, val in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
            try:
                setattr(mat, attr, val)
            except (AttributeError, TypeError):
                pass


# --------------------------------------------------------------------------------------- presets
def _epoxy_floor(name, p):
    mat, b, bsdf = _new_material(name)
    co = b.coord("Object")
    sc = p.get("scale", 1.0)
    n_low = b.noise(co, .35 * sc, 2.0)
    col = b.mix(b.maprange(n_low, .3, .7, 0, 1), [c * .82 for c in p["color"]], [c * 1.18 for c in p["color"]])
    b.link(col, bsdf.inputs["Base Color"])
    n_r = b.noise(co, 1.2 * sc, 4.0, .6)
    r0, rv = p["roughness"], p.get("roughness_variation", .1)
    b.link(b.maprange(n_r, .35, .65, max(0.0, r0 - rv / 2), r0 + rv / 2), bsdf.inputs["Roughness"])
    if p.get("bump", 0):
        b.link(b.bump(b.noise(co, 40 * sc, 2.0), p["bump"], .01), bsdf.inputs["Normal"])
    _set(bsdf, "Coat Weight", .35)
    _set(bsdf, "Coat Roughness", .04)
    _set(bsdf, "Metallic", p.get("metallic", 0.0))
    return mat


def _painted(name, p):
    mat, b, bsdf = _new_material(name)
    co = b.coord("Object")
    sc = p.get("scale", 1.0)
    v = p.get("variation", .08)
    n = b.noise(co, .8 * sc, 3.0)
    col = b.mix(b.maprange(n, .3, .7, 0, 1), [c * (1 - v) for c in p["color"]], [c * (1 + v) for c in p["color"]])
    b.link(col, bsdf.inputs["Base Color"])
    _set(bsdf, "Roughness", p["roughness"])
    _set(bsdf, "Metallic", p.get("metallic", 0.0))
    if p.get("bump", 0):
        b.link(b.bump(b.noise(co, 60 * sc, 2.0), p["bump"] * 10, .002), bsdf.inputs["Normal"])
    if p.get("coat"):
        _set(bsdf, "Coat Weight", p["coat"])
    return mat


def _brushed(name, p):
    mat, b, bsdf = _new_material(name)
    co = b.coord("Object")
    sc = p.get("scale", 1.0)
    stretched = b.vmath("MULTIPLY", co, (2.0 * sc, 140.0 * sc, 140.0 * sc))
    n = b.noise(stretched, 1.0, 6.0, .7)
    r = p["roughness"]
    b.link(b.maprange(n, .3, .7, max(.02, r - .1), r + .1), bsdf.inputs["Roughness"])
    col = b.mix(b.maprange(n, .3, .7, 0, 1), [c * .9 for c in p["color"]], p["color"])
    b.link(col, bsdf.inputs["Base Color"])
    _set(bsdf, "Metallic", p.get("metallic", 1.0))
    _set(bsdf, "Anisotropic", .6)
    return mat


def _simple(name, p, *, metallic=0.0, rough_noise=True):
    mat, b, bsdf = _new_material(name)
    _set(bsdf, "Base Color", p["color"])
    _set(bsdf, "Metallic", p.get("metallic", metallic))
    if rough_noise:
        n = b.noise(b.coord("Object"), 8.0, 3.0)
        r = p["roughness"]
        b.link(b.maprange(n, .3, .7, max(.01, r * .8), r * 1.2), bsdf.inputs["Roughness"])
    else:
        _set(bsdf, "Roughness", p["roughness"])
    if p.get("coat"):
        _set(bsdf, "Coat Weight", p["coat"])
        _set(bsdf, "Coat Roughness", .03)
    if p.get("alpha", 1.0) < 1.0:
        _set(bsdf, "Alpha", p["alpha"])
        _blend(mat, p["alpha"])
    if p.get("emission") and p.get("strength"):
        _set(bsdf, "Emission Color", p["emission"])
        _set(bsdf, "Emission Strength", p["strength"])
    return mat


def _wood(name, p):
    mat, b, bsdf = _new_material(name)
    co = b.coord("Object")
    sc = p.get("scale", 1.0)
    w = b.node("ShaderNodeTexWave", wave_type="BANDS", bands_direction="X", wave_profile="SIN")
    b.link(b.vmath("MULTIPLY", co, (.15 * sc, 1.0 * sc, 1.0 * sc)), w.inputs["Vector"])
    w.inputs["Scale"].default_value = 3.0
    w.inputs["Distortion"].default_value = 7.0
    w.inputs["Detail"].default_value = 3.0
    grain = b.noise(b.vmath("MULTIPLY", co, (3.0 * sc, 60.0 * sc, 60.0 * sc)), 1.0, 4.0)
    t = b.math("MULTIPLY", w.outputs["Fac"], grain)
    col = b.mix(b.maprange(t, .1, .6, 0, 1), p["color2"], p["color"])
    b.link(col, bsdf.inputs["Base Color"])
    _set(bsdf, "Roughness", p["roughness"])
    _set(bsdf, "Coat Weight", .25)
    _set(bsdf, "Coat Roughness", .08)
    return mat


def _fabric(name, p):
    mat, b, bsdf = _new_material(name)
    co = b.coord("Object")
    n = b.noise(co, 220.0, 2.0)
    b.link(b.mix(b.maprange(n, .3, .7, 0, 1), [c * .85 for c in p["color"]], p["color"]), bsdf.inputs["Base Color"])
    _set(bsdf, "Roughness", p["roughness"])
    _set(bsdf, "Sheen Weight", p.get("sheen", .5))
    b.link(b.bump(n, .15, .002), bsdf.inputs["Normal"])
    return mat


def _concrete(name, p):
    mat, b, bsdf = _new_material(name)
    co = b.coord("Object")
    n = b.noise(co, 2.0 * p.get("scale", 1.0), 8.0, .65)
    v = p.get("variation", .2)
    b.link(b.mix(b.maprange(n, .3, .7, 0, 1), [c * (1 - v) for c in p["color"]], [c * (1 + v) for c in p["color"]]),
           bsdf.inputs["Base Color"])
    _set(bsdf, "Roughness", p["roughness"])
    b.link(b.bump(n, .2, .01), bsdf.inputs["Normal"])
    return mat


def _leaf(name, p):
    mat, b, bsdf = _new_material(name)
    info = b.node("ShaderNodeObjectInfo")
    v = p.get("variation", .3)
    col = b.mix(info.outputs["Random"], [c * (1 - v) for c in p["color"]], [c * (1 + v * 1.5) for c in p["color"]])
    b.link(col, bsdf.inputs["Base Color"])
    _set(bsdf, "Roughness", p["roughness"])
    _set(bsdf, "Subsurface Weight", .08)
    _set(bsdf, "Sheen Weight", .3)
    return mat


def _glass(name, p):
    mat, b, bsdf = _new_material(name)
    _set(bsdf, "Base Color", p["color"])
    _set(bsdf, "Roughness", p["roughness"])
    _set(bsdf, "Transmission Weight", 1.0)
    _set(bsdf, "Alpha", p.get("alpha", .15))
    _blend(mat, p.get("alpha", .15))
    return mat


def _emissive(name, p):
    mat, b, bsdf = _new_material(name)
    _set(bsdf, "Base Color", [min(1.0, c) * .8 for c in p["color"]])
    _set(bsdf, "Roughness", .4)
    _set(bsdf, "Emission Color", p.get("emission") or p["color"])
    _set(bsdf, "Emission Strength", p.get("strength", 5.0))
    return mat


BUILDERS = {
    "epoxy_floor": _epoxy_floor, "painted_wall": _painted, "brushed_metal": _brushed,
    "polished_metal": lambda n, p: _simple(n, p, metallic=1.0, rough_noise=False),
    "acrylic": lambda n, p: _simple(n, p, rough_noise=False), "plastic": _simple, "rubber": _simple,
    "wood": _wood, "fabric": _fabric, "concrete": _concrete, "leaf": _leaf, "glass": _glass, "emissive": _emissive,
}


# ---------------------------------------------------------------------------------------- screens
def _screen_content(b, params, aspect):
    """Procedural broadcast content in UV space -> colour socket."""
    uv = b.coord("UV")
    sep = b.node("ShaderNodeSeparateXYZ")
    b.link(uv, sep.inputs[0])
    u, v = sep.outputs["X"], sep.outputs["Y"]
    cols = params.get("colors") or [[.01, .03, .08], [0, .3, .42]]
    c0, c1 = cols[0], cols[1 % len(cols)]
    c2 = cols[2] if len(cols) > 2 else c1
    kind = params.get("content", "gradient")
    if kind == "black":
        return b.rgb([.002, .002, .003])
    # vertical gradient with a soft centre lift
    grad = b.math("POWER", v, 1.3)
    centre = b.math("SUBTRACT", 1.0, b.math("MULTIPLY", b.math("ABSOLUTE", b.math("SUBTRACT", u, .5)), 1.4), clamp=True)
    t = b.math("MULTIPLY", b.math("ADD", b.math("MULTIPLY", grad, .55), b.math("MULTIPLY", centre, .45)), 1.0)
    base = b.mix(t, c0, c1)
    if kind == "gradient":
        return base
    if kind == "brand":
        # diagonal light sweeps + a horizon glow line
        scaled = b.vmath("MULTIPLY", uv, (aspect, 1.0, 1.0))
        w = b.node("ShaderNodeTexWave", wave_type="BANDS", bands_direction="DIAGONAL", wave_profile="SAW")
        b.link(scaled, w.inputs["Vector"])
        w.inputs["Scale"].default_value = .55
        w.inputs["Distortion"].default_value = 0.0
        sweep = b.math("POWER", w.outputs["Fac"], 10.0)
        sweep = b.math("MULTIPLY", sweep, .55)
        out = b.mix(sweep, base, c2, blend="ADD")
        horizon = b.math("POWER", b.math("SUBTRACT", 1.0, b.math("MULTIPLY", b.math("ABSOLUTE", b.math("SUBTRACT", v, .32)), 9.0), clamp=True), 3.0)
        out = b.mix(b.math("MULTIPLY", horizon, .35), out, c2, blend="ADD")
        return out
    if kind == "grille":
        # concentric rings + radial spokes (a protective-grille motif), centred, fading toward the rim
        cc = params.get("content_center") or [.5, .5]
        k = 1.0 / max(.05, float(params.get("content_scale") or 1.0))
        cu = b.math("MULTIPLY", b.math("SUBTRACT", u, float(cc[0])), aspect * k)
        cv = b.math("MULTIPLY", b.math("SUBTRACT", v, float(cc[1])), k)
        rad = b.math("SQRT", b.math("ADD", b.math("MULTIPLY", cu, cu), b.math("MULTIPLY", cv, cv)))
        rings = b.math("POWER", b.math("MULTIPLY", b.math("ADD", b.math("COSINE", b.math("MULTIPLY", rad, 2 * math.pi * 8.0)), 1.0), .5), 40.0)
        ang = b.math("ARCTAN2", cv, cu)
        spokes = b.math("POWER", b.math("MULTIPLY", b.math("ADD", b.math("COSINE", b.math("MULTIPLY", ang, 16.0)), 1.0), .5), 160.0)
        spokes = b.math("MULTIPLY", spokes, b.math("GREATER_THAN", rad, .07))
        inside = b.math("SUBTRACT", 1.0, b.math("MULTIPLY", b.math("MAXIMUM", b.math("SUBTRACT", rad, .38), 0.0), 9.0), clamp=True)
        lines = b.math("MULTIPLY", b.math("MAXIMUM", rings, spokes), inside)
        out = b.mix(b.math("MULTIPLY", lines, .55), base, c2, blend="ADD")
        hub = b.math("SUBTRACT", 1.0, b.math("MULTIPLY", rad, 14.0), clamp=True)
        return b.mix(b.math("MULTIPLY", hub, .4), out, c2, blend="ADD")
    # data: horizontal bars of varying length (a leaderboard look)
    rows = b.math("FLOOR", b.math("MULTIPLY", v, 9.0))
    frac = b.math("FRACT", b.math("MULTIPLY", v, 9.0))
    band = b.math("MULTIPLY", b.math("GREATER_THAN", frac, .22), b.math("LESS_THAN", frac, .78))
    wn = b.node("ShaderNodeTexWhiteNoise", noise_dimensions="1D")
    b.link(rows, wn.inputs["W"])
    length = b.math("ADD", .25, b.math("MULTIPLY", wn.outputs["Value"], .6))
    inbar = b.math("MULTIPLY", band, b.math("LESS_THAN", b.math("SUBTRACT", u, .12), length))
    inbar = b.math("MULTIPLY", inbar, b.math("GREATER_THAN", u, .12))
    bar_col = b.mix(b.math("MULTIPLY", u, 1.0), c1, c2)
    out = b.mix(b.math("MULTIPLY", inbar, .9), base, bar_col)
    header = b.math("GREATER_THAN", v, .9)
    return b.mix(b.math("MULTIPLY", header, .7), out, c2)


def _led_mask(b, w, h, pitch_mm, cabinet_mm, depth):
    uv = b.coord("UV")
    sep = b.node("ShaderNodeSeparateXYZ")
    b.link(uv, sep.inputs[0])
    nx, ny = max(1.0, w * 1000.0 / pitch_mm), max(1.0, h * 1000.0 / pitch_mm)
    gx = b.math("MULTIPLY", b.math("ADD", b.math("COSINE", b.math("MULTIPLY", sep.outputs["X"], nx * 2 * math.pi)), 1.0), .5)
    gy = b.math("MULTIPLY", b.math("ADD", b.math("COSINE", b.math("MULTIPLY", sep.outputs["Y"], ny * 2 * math.pi)), 1.0), .5)
    dots = b.math("SQRT", b.math("MULTIPLY", gx, gy))
    mask = b.math("ADD", 1.0 - depth, b.math("MULTIPLY", dots, depth))
    if cabinet_mm > 0:
        cx, cy = w * 1000.0 / cabinet_mm, h * 1000.0 / cabinet_mm
        sx = b.math("ABSOLUTE", b.math("SUBTRACT", b.math("FRACT", b.math("MULTIPLY", sep.outputs["X"], cx)), .5))
        sy = b.math("ABSOLUTE", b.math("SUBTRACT", b.math("FRACT", b.math("MULTIPLY", sep.outputs["Y"], cy)), .5))
        edge = b.math("MAXIMUM", sx, sy)
        seam = b.math("SUBTRACT", 1.0, b.math("MULTIPLY", b.math("GREATER_THAN", edge, .493), .45))
        mask = b.math("MULTIPLY", mask, seam)
    return mask


def screen_material(name, params, *, size, kind="monitor", root=None, preset=None):
    """An emissive screen. ``kind``: led_wall (pixel grid, matte) or monitor (glossy glass)."""
    preset = preset or MATERIAL_PRESETS["led_wall" if kind == "led_wall" else "screen"]
    w, h = size
    aspect = w / h if h else 1.0
    mat, b, bsdf = _new_material(name)
    content = _screen_content(b, params, aspect)
    # swappable image: mix(procedural, image, alpha * ScreenImageMix)
    img = b.node("ShaderNodeTexImage", extension="CLIP")
    img.name = img.label = SCREEN_IMAGE_NODE
    mapping = b.node("ShaderNodeMapping", vector_type="POINT")
    mapping.name = mapping.label = SCREEN_MAPPING_NODE
    b.link(b.coord("UV"), mapping.inputs["Vector"])
    b.link(mapping.outputs["Vector"], img.inputs["Vector"])
    use = b.value(0.0, SCREEN_MIX_NODE)
    fac = b.math("MULTIPLY", img.outputs["Alpha"], use)
    content = b.mix(fac, content, img.outputs["Color"])
    if kind == "led_wall":
        mask = _led_mask(b, w, h, params.get("pixel_pitch_mm", preset.get("pixel_pitch_mm", 6.0)),
                         params.get("cabinet_mm", preset.get("cabinet_mm", 500.0)), preset.get("grid", .35))
        content = _mul_color(b, content, mask)
        # a real LED wall is a dark diffuse face with emitters on it: a diffuse layer (albedo ~0.06, the
        # black louvred face) lets stage light and actor shadows land on it; the emitters run at 0.7 so
        # the shadowed areas read instead of being flooded by emission.
        _set(bsdf, "Base Color", [.055, .058, .065])
        _set(bsdf, "Roughness", .62)
        _set(bsdf, "Specular IOR Level", .12)
    else:
        _set(bsdf, "Base Color", [.002, .002, .003])
        _set(bsdf, "Roughness", preset.get("glass_roughness", .06))
        _set(bsdf, "Coat Weight", .6)
        _set(bsdf, "Coat Roughness", .02)
    b.link(content, bsdf.inputs["Emission Color"])
    led_scale = float(preset.get("emission_scale", 0.7)) if kind == "led_wall" else 1.0
    _set(bsdf, "Emission Strength", float(params.get("brightness", 1.2)) * led_scale)
    mat["screen_aspect"] = aspect
    mat["screen_crop"] = [float(c) for c in (params.get("image_crop") or [0.0, 0.0, 1.0, 1.0])][:4]
    mat["screen_offset"] = [float(c) for c in (params.get("image_offset") or [0.0, 0.0])][:2]
    mat["screen_size"] = [float(w), float(h)]
    mat["screen_kind"] = kind
    image = params.get("image")
    if image and root is not None:
        path = Path(root) / image
        if path.is_file():
            set_screen_image(mat, bpy.data.images.load(str(path), check_existing=True), fit=params.get("fit", "cover"))
    return mat


def _mul_color(b, color, scalar):
    n = b.node("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    n.inputs[0].default_value = 1.0
    ain = next(s for s in n.inputs if s.name == "A" and s.type == "RGBA")
    bin_ = next(s for s in n.inputs if s.name == "B" and s.type == "RGBA")
    b.link(color, ain)
    b.link(scalar, bin_)
    return next(s for s in n.outputs if s.type == "RGBA")


def set_screen_image(mat, image, *, fit="cover"):
    """Show ``image`` (a bpy Image, or None to go back to procedural content) on a screen material."""
    nodes = mat.node_tree.nodes
    tex, mapping, use = nodes.get(SCREEN_IMAGE_NODE), nodes.get(SCREEN_MAPPING_NODE), nodes.get(SCREEN_MIX_NODE)
    if tex is None or mapping is None or use is None:
        raise ValueError(f"{mat.name} is not a stage screen material")
    tex.image = image
    use.outputs[0].default_value = 1.0 if image is not None else 0.0
    if image is None:
        return
    sa = float(mat.get("screen_aspect", 1.0))
    iw, ih = image.size[:]
    crop = [float(c) for c in (mat.get("screen_crop") or [0.0, 0.0, 1.0, 1.0])]
    if crop is None or len(crop) != 4 or not (crop[2] > crop[0] and crop[3] > crop[1]):
        crop = [0.0, 0.0, 1.0, 1.0]
    cw, ch = crop[2] - crop[0], crop[3] - crop[1]
    ia = (iw * cw) / (ih * ch) if ih and ch else sa
    sx = sy = 1.0
    if fit == "cover":
        if ia > sa:
            sx = sa / ia
        else:
            sy = ia / sa
    elif fit == "contain":
        if ia > sa:
            sy = ia / sa
        else:
            sx = sa / ia
    # screen UV -> crop-window UV (fit) -> image UV; image V runs bottom-up, crop top/bottom from the top
    u0, v0 = crop[0], 1.0 - crop[3]
    off = [float(c) for c in (mat.get("screen_offset") or [0.0, 0.0])][:2]
    if len(off) != 2:
        off = [0.0, 0.0]
    # image_offset moves the picture on the screen: image uv = (screen uv - offset) * scale + location
    mapping.inputs["Scale"].default_value = (sx * cw, sy * ch, 1.0)
    mapping.inputs["Location"].default_value = (u0 + (.5 - .5 * sx - off[0] * sx) * cw,
                                                v0 + (.5 - .5 * sy - off[1] * sy) * ch, 0.0)


def image_material(name, path, *, strength=1.0, alpha=True):
    """A plate showing a project image: emissive (strength > 0) or lit like print."""
    mat, b, bsdf = _new_material(name)
    img = b.node("ShaderNodeTexImage", extension="CLIP")
    img.image = bpy.data.images.load(str(path), check_existing=True)
    img.name = img.label = SCREEN_IMAGE_NODE
    b.link(b.coord("UV"), img.inputs["Vector"])
    b.link(img.outputs["Color"], bsdf.inputs["Base Color"])
    _set(bsdf, "Roughness", .35)
    if strength > 0:
        b.link(img.outputs["Color"], bsdf.inputs["Emission Color"])
        _set(bsdf, "Emission Strength", strength)
    if alpha and img.image.channels == 4:
        b.link(img.outputs["Alpha"], bsdf.inputs["Alpha"])
        _blend(mat, 0.5)
    return mat


def city_material(name, seed=7):
    """Dark building facades with a random scatter of lit windows."""
    mat, b, bsdf = _new_material(name)
    co = b.coord("Object")
    brick = b.node("ShaderNodeTexBrick", offset=0.0, squash=1.0)
    b.link(b.vmath("MULTIPLY", co, (1.0, 1.0, 1.6)), brick.inputs["Vector"])
    brick.inputs["Color1"].default_value = (1.0, .62, .3, 1)
    brick.inputs["Color2"].default_value = (0.0, 0.0, 0.0, 1)
    brick.inputs["Mortar"].default_value = (0.0, 0.0, 0.0, 1)
    brick.inputs["Scale"].default_value = 6.0
    brick.inputs["Mortar Size"].default_value = .04
    brick.inputs["Bias"].default_value = -.55
    brick.inputs["Brick Width"].default_value = .5
    brick.inputs["Row Height"].default_value = .25
    _set(bsdf, "Base Color", [.01, .012, .02])
    _set(bsdf, "Roughness", .6)
    b.link(brick.outputs["Color"], bsdf.inputs["Emission Color"])
    _set(bsdf, "Emission Strength", 2.0)
    return mat


def sky_material(name, top, horizon, brightness=1.0):
    mat, b, bsdf = _new_material(name)
    sep = b.node("ShaderNodeSeparateXYZ")
    b.link(b.coord("UV"), sep.inputs[0])
    col = b.mix(b.math("POWER", sep.outputs["Y"], .7), horizon, top)
    _set(bsdf, "Base Color", [0, 0, 0])
    b.link(col, bsdf.inputs["Emission Color"])
    _set(bsdf, "Emission Strength", brightness)
    return mat


# ----------------------------------------------------------------------------------------- library
class MaterialLibrary:
    """Resolves set material names (set ``materials`` entries or preset names) to cached bpy materials."""

    def __init__(self, spec: dict, root, *, prefix: str = ""):
        self.spec, self.root, self.prefix = spec, Path(root) if root else None, prefix
        self.cache: dict = {}

    def params(self, name: str) -> dict:
        if name in self.spec.get("materials", {}):
            return dict(self.spec["materials"][name])
        return {"preset": name, **MATERIAL_PRESETS[name]}

    def get(self, name: str, **overrides):
        key = (name, tuple(sorted((k, repr(v)) for k, v in overrides.items())))
        if key in self.cache:
            return self.cache[key]
        p = self.params(name)
        p.update(overrides)
        preset = p["preset"]
        label = f"{self.prefix}{name}" + (f" {len(self.cache)}" if overrides else "")
        if p.get("image") and self.root is not None and preset not in ("led_wall", "screen"):
            mat = image_material(label, self.root / p["image"], strength=p.get("strength", 0.0))
        elif preset in ("led_wall", "screen"):
            mat = screen_material(label, p, size=p.get("size", (1.6, .9)),
                                  kind="led_wall" if preset == "led_wall" else "monitor", root=self.root)
        else:
            mat = BUILDERS[preset](label, p)
        mat["stage_material"] = name
        self.cache[key] = mat
        return mat

    def emissive(self, color, strength, base=None):
        name = base or "emissive"
        p = self.params(name)
        if p["preset"] != "emissive":
            name = "emissive"
        return self.get(name, color=list(color), emission=list(color), strength=float(strength))
