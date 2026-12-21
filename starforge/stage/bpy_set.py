"""Build a stage set (``starforge.stage_set/1``) in Blender (bpy only; import inside Blender).

    from starforge.stage.bpy_set import build_set
    result = build_set(scene, "shows/<show>/stage/set.json", project_root)
    result["screen_materials"]["monitor"]   # swap its image with bpy_materials.set_screen_image

Every module becomes an Empty (named after the module id, carrying the module transform) inside a
collection named after the set, with one merged mesh child per module (one material slot per part) plus
separate children for screens and text. Geometry is procedural (bmesh) with real bevels so edges catch
light; polycount stays modest (a full set is a few hundred thousand triangles at most).
"""
from __future__ import annotations

import math
import os
import random
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

from . import set_spec
from .bpy_materials import MaterialLibrary, image_material, screen_material, sky_material, city_material

SHARP_ANGLE = math.radians(38)


# ---------------------------------------------------------------------------------- fonts
def _font_candidates() -> dict:
    win = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    dv = Path("/usr/share/fonts/truetype/dejavu")
    mac = Path("/System/Library/Fonts/Supplemental")
    return {
        "sans": [win / "arial.ttf", dv / "DejaVuSans.ttf", mac / "Arial.ttf"],
        "sans_bold": [win / "arialbd.ttf", dv / "DejaVuSans-Bold.ttf", mac / "Arial Bold.ttf"],
        "sans_black": [win / "ariblk.ttf", win / "arialbd.ttf", dv / "DejaVuSans-Bold.ttf", mac / "Arial Black.ttf"],
        "sans_bold_italic": [win / "arialbi.ttf", dv / "DejaVuSans-BoldOblique.ttf", mac / "Arial Bold Italic.ttf"],
        "condensed": [win / "bahnschrift.ttf", win / "arialnb.ttf", dv / "DejaVuSansCondensed-Bold.ttf"],
        "serif": [win / "georgiab.ttf", win / "timesbd.ttf", dv / "DejaVuSerif-Bold.ttf"],
        "mono": [win / "consolab.ttf", dv / "DejaVuSansMono-Bold.ttf"],
    }


_FONT_CACHE: dict = {}


def load_font(family: str):
    """A local system font for the family, or Blender's built-in font (None) when none is installed."""
    if family in _FONT_CACHE:
        return _FONT_CACHE[family]
    font = None
    for p in _font_candidates().get(family, []):
        if p.is_file():
            try:
                font = bpy.data.fonts.load(str(p), check_existing=True)
                break
            except RuntimeError:
                continue
    _FONT_CACHE[family] = font
    return font


# ------------------------------------------------------------------------------- mesh building
def _sharp_bevel(t, offset, segs):
    if offset <= 0:
        return
    edges = [e for e in t.edges if e.is_manifold and e.calc_face_angle(0.0) > .5]
    if not edges:
        return
    bmesh.ops.bevel(t, geom=edges, offset=offset, offset_type="OFFSET", segments=segs, profile=.5,
                    affect="EDGES", clamp_overlap=True)


class Acc:
    """Accumulates parts (temporary bmeshes) into one mesh with a material slot per part material."""

    def __init__(self, quality="preview"):
        self.bm = bmesh.new()
        self.uv = self.bm.loops.layers.uv.new("UVMap")
        self.mats: list = []
        self.bevel_segs = 3 if quality == "final" else 2

    def slot(self, mat):
        if mat not in self.mats:
            self.mats.append(mat)
        return self.mats.index(mat)

    def add(self, t, mat, *, bevel=0.0, xform=None, mat_top=None, recalc=True, uv=False, smooth=True):
        _sharp_bevel(t, bevel, self.bevel_segs)
        if recalc:
            bmesh.ops.recalc_face_normals(t, faces=t.faces[:])
        if xform is not None:
            t.transform(xform)
        t.normal_update()
        i = self.slot(mat)
        it = self.slot(mat_top) if mat_top is not None else i
        src_uv = t.loops.layers.uv.active if uv else None
        vmap = {v: self.bm.verts.new(v.co) for v in t.verts}
        for f in t.faces:
            try:
                nf = self.bm.faces.new([vmap[v] for v in f.verts])
            except ValueError:
                continue
            nf.material_index = it if (mat_top is not None and f.normal.z > .7) else i
            nf.smooth = smooth
            if src_uv is not None:
                for ln, lo in zip(nf.loops, f.loops):
                    ln[self.uv].uv = lo[src_uv].uv
        t.free()

    def empty(self):
        return len(self.bm.faces) == 0

    def finish(self, name, coll, parent):
        if self.empty():
            self.bm.free()
            return None
        mesh = bpy.data.meshes.new(name)
        self.bm.to_mesh(mesh)
        self.bm.free()
        for m in self.mats:
            mesh.materials.append(m)
        try:
            mesh.set_sharp_from_angle(angle=SHARP_ANGLE)
        except (AttributeError, TypeError):
            pass
        obj = bpy.data.objects.new(name, mesh)
        coll.objects.link(obj)
        obj.parent = parent
        return obj


def T():
    return bmesh.new()


def box(size, center=(0, 0, 0), nx=1, nz=1):
    """Axis-aligned box (optionally subdivided along X/Z for bending)."""
    t = T()
    bmesh.ops.create_cube(t, size=1.0)
    for v in t.verts:
        v.co = Vector((v.co.x * size[0] + center[0], v.co.y * size[1] + center[1], v.co.z * size[2] + center[2]))
    if nx > 1:
        ex = [e for e in t.edges if abs(e.verts[0].co.x - e.verts[1].co.x) > 1e-6]
        bmesh.ops.subdivide_edges(t, edges=ex, cuts=nx - 1, use_grid_fill=True)
    if nz > 1:
        ez = [e for e in t.edges if abs(e.verts[0].co.z - e.verts[1].co.z) > 1e-6]
        bmesh.ops.subdivide_edges(t, edges=ez, cuts=nz - 1, use_grid_fill=True)
    return t


def cyl(r, h, center=(0, 0, 0), segs=24, r2=None, axis="Z"):
    """Cylinder/cone along an axis, centred at ``center``."""
    t = T()
    rot = {"Z": Matrix.Identity(4), "X": Matrix.Rotation(math.pi / 2, 4, "Y"),
           "Y": Matrix.Rotation(-math.pi / 2, 4, "X")}[axis]
    bmesh.ops.create_cone(t, cap_ends=True, cap_tris=False, segments=segs, radius1=r,
                          radius2=r if r2 is None else r2, depth=h, matrix=Matrix.Translation(center) @ rot)
    return t


def sphere(r, center=(0, 0, 0), scale=(1, 1, 1), segs=16, rings=8):
    t = T()
    bmesh.ops.create_uvsphere(t, u_segments=segs, v_segments=rings, radius=r,
                              matrix=Matrix.Translation(center) @ Matrix.Diagonal((*scale, 1)))
    return t


def tube(p0, p1, r, segs=8):
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    if d.length < 1e-6:
        return T()
    rot = Vector((0, 0, 1)).rotation_difference(d.normalized()).to_matrix().to_4x4()
    t = T()
    bmesh.ops.create_cone(t, cap_ends=True, cap_tris=False, segments=segs, radius1=r, radius2=r, depth=d.length,
                          matrix=Matrix.Translation((p0 + p1) / 2) @ rot)
    return t


def torus(R, r, center=(0, 0, 0), axis="Y", seg=32, minor=6):
    """Torus ring whose hole points along ``axis``."""
    t = T()
    rings = []
    for i in range(seg):
        a = 2 * math.pi * i / seg
        ring = []
        for j in range(minor):
            b = 2 * math.pi * j / minor
            rr = R + r * math.cos(b)
            x, y, z = rr * math.cos(a), rr * math.sin(a), r * math.sin(b)   # hole along local Z
            ring.append(t.verts.new((x, y, z)))
        rings.append(ring)
    for i in range(seg):
        a, b = rings[i], rings[(i + 1) % seg]
        for j in range(minor):
            t.faces.new((a[j], b[j], b[(j + 1) % minor], a[(j + 1) % minor]))
    rot = {"Z": Matrix.Identity(4), "Y": Matrix.Rotation(math.pi / 2, 4, "X"),
           "X": Matrix.Rotation(math.pi / 2, 4, "Y")}[axis]
    t.transform(Matrix.Translation(center) @ rot)
    return t


def sweep(profile, frames, cap=True):
    """Sweep a closed 2D profile [(u, v)...] along frames [(P, f)] where a point is P + u*f + v*Z."""
    t = T()
    rings = []
    for P, f in frames:
        rings.append([t.verts.new((P[0] + u * f[0], P[1] + u * f[1], v)) for u, v in profile])
    n = len(profile)
    for i in range(len(rings) - 1):
        a, b = rings[i], rings[i + 1]
        for j in range(n):
            t.faces.new((a[j], a[(j + 1) % n], b[(j + 1) % n], b[j]))
    if cap:
        t.faces.new(rings[0])
        t.faces.new(list(reversed(rings[-1])))
    return t


def rounded_rect(u0, u1, v0, v1, r, segs=3):
    """Closed profile of a rectangle with rounded corners (counter-clockwise)."""
    r = max(0.0, min(r, (u1 - u0) / 2 - 1e-4, (v1 - v0) / 2 - 1e-4))
    if r <= 0:
        return [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    pts = []
    for cu, cv, a0 in ((u1 - r, v0 + r, -90), (u1 - r, v1 - r, 0), (u0 + r, v1 - r, 90), (u0 + r, v0 + r, 180)):
        for k in range(segs + 1):
            a = math.radians(a0 + 90 * k / segs)
            pts.append((cu + r * math.cos(a), cv + r * math.sin(a)))
    return pts


def plane(w, h, center=(0, 0, 0), nx=1, ny=1):
    """Vertical plane in XZ facing +Y with a 0..1 UV layer."""
    t = T()
    uvl = t.loops.layers.uv.new("UVMap")
    grid = [[t.verts.new((center[0] - w / 2 + w * i / nx, center[1], center[2] - h / 2 + h * j / ny))
             for j in range(ny + 1)] for i in range(nx + 1)]
    for i in range(nx):
        for j in range(ny):
            f = t.faces.new((grid[i][j], grid[i][j + 1], grid[i + 1][j + 1], grid[i + 1][j]))
            f.normal_update()
            if f.normal.y < 0:
                f.normal_flip()
            for loop in f.loops:
                co = loop.vert.co
                # the viewer (on +Y) sees local +X on their left, so u runs toward -X
                loop[uvl].uv = (((center[0] + w / 2) - co.x) / w, (co.z - (center[2] - h / 2)) / h)
    return t


def bend(t, R):
    """Bend local X into an arc of radius R (R > 0: ends come toward +Y; R < 0: ends go toward -Y)."""
    if not R:
        return t
    for v in t.verts:
        x, y, z = v.co
        a = x / R
        r = R - y
        v.co = Vector((r * math.sin(a), R - r * math.cos(a), z))
    return t


def arc_frames(radius, arc_deg, segs, *, center_side=1.0, a0=None, a1=None):
    """Frames along an arc through the local origin. center_side=+1: arc centre at (0, +R), u points toward
    the centre (+Y at the middle); -1: centre at (0, -R), u points away from it (+Y at the middle)."""
    R = abs(radius)
    a0 = -math.radians(arc_deg) / 2 if a0 is None else a0
    a1 = math.radians(arc_deg) / 2 if a1 is None else a1
    n = max(2, segs)
    frames = []
    for i in range(n + 1):
        a = a0 + (a1 - a0) * i / n
        if center_side > 0:
            P = (R * math.sin(a), R - R * math.cos(a))
            f = (-math.sin(a), math.cos(a))
        else:
            P = (R * math.sin(a), -R + R * math.cos(a))
            f = (math.sin(a), math.cos(a))
        frames.append((P, f))
    return frames


def line_frames(x0, x1, n=1):
    return [((x0 + (x1 - x0) * i / n, 0.0), (0.0, 1.0)) for i in range(n + 1)]


def _rot_z(deg):
    return Matrix.Rotation(math.radians(deg), 4, "Z")


# -------------------------------------------------------------------------------------- context
class Ctx:
    def __init__(self, scene, spec, root, coll, lib, quality):
        self.scene, self.spec, self.root, self.coll, self.lib, self.quality = scene, spec, root, coll, lib, quality
        self.screen_materials: dict = {}
        self.module_screens: dict = {}
        self.practical_objects: dict = {}
        self.warnings: list = []
        self.seg_scale = 1.5 if quality == "final" else 1.0

    def segs(self, n):
        return max(6, int(n * self.seg_scale))


class Mod:
    """Per-module build state."""

    def __init__(self, ctx: Ctx, mod: dict):
        self.ctx, self.mod, self.p = ctx, mod, mod["params"]
        self.empty = bpy.data.objects.new(mod["id"], None)
        self.empty.empty_display_size = .25
        ctx.coll.objects.link(self.empty)
        self.empty.location = mod["position"]
        self.empty.rotation_euler = [math.radians(a) for a in mod["rotation_deg"]]
        self.empty["stage_module"] = mod["type"]
        self.acc = Acc(ctx.quality)
        self.objects = [self.empty]

    def mat(self, part):
        return self.ctx.lib.get(self.mod["materials"][part])

    def add(self, t, part_or_mat, **kw):
        mat = self.mat(part_or_mat) if isinstance(part_or_mat, str) else part_or_mat
        if isinstance(kw.get("mat_top"), str):
            kw["mat_top"] = self.mat(kw["mat_top"])
        self.acc.add(t, mat, **kw)

    def emissive(self, color, strength):
        return self.ctx.lib.emissive(color, strength)

    def child_mesh(self, name, t, mat, *, uv=True, recalc=False):
        acc = Acc(self.ctx.quality)
        acc.add(t, mat, recalc=recalc, uv=uv, smooth=True)
        obj = acc.finish(f"{self.mod['id']}.{name}", self.ctx.coll, self.empty)
        if obj:
            self.objects.append(obj)
        return obj

    def text(self, name, body, *, size, family, mat, extrude=.0, bevel=.0, align="center", spacing=1.0,
             shear=0.0, location=(0, 0, 0), offset=0.0):
        curve = bpy.data.curves.new(f"{self.mod['id']}.{name}", "FONT")
        curve.body = body
        font = load_font(family)
        if font is not None:
            curve.font = font
        elif family != "builtin":
            self.ctx.warnings.append(f"font {family!r} not installed; using Blender's built-in font")
        curve.size = size
        curve.align_x = {"center": "CENTER", "left": "LEFT", "right": "RIGHT"}[align]
        curve.align_y = "CENTER"
        curve.space_character = spacing
        curve.extrude = extrude / 2
        curve.bevel_depth = bevel
        curve.bevel_resolution = 2 if bevel else 0
        curve.offset = offset
        curve.shear = shear
        curve.resolution_u = 6 if self.ctx.quality == "preview" else 12
        obj = bpy.data.objects.new(f"{self.mod['id']}.{name}", curve)
        self.ctx.coll.objects.link(obj)
        obj.parent = self.empty
        obj.location = location
        obj.rotation_euler = (math.pi / 2, 0, math.pi)   # faces +Y, reads left-to-right from the camera
        curve.materials.append(mat)
        self.objects.append(obj)
        return obj

    def finish(self):
        obj = self.acc.finish(f"{self.mod['id']}.mesh", self.ctx.coll, self.empty)
        if obj:
            self.objects.append(obj)
        return self.objects


# ------------------------------------------------------------------------------------- builders
def b_floor(m: Mod):
    p = m.p
    w, d = p["size"]
    th = p["thickness"]
    m.add(box((w, d, th), (0, 0, -th / 2)), "surface", bevel=.01)
    for i, inl in enumerate(p["inlays"] or []):
        mat = m.ctx.lib.get(inl.get("material", m.mod["materials"]["inlay"]))
        cx, cy = inl.get("center", [0, 0])
        shape = inl.get("shape", "ring")
        top, depth = .003, .02
        if shape == "ring":
            R, wd = inl.get("radius", 2.0), inl.get("width", .05)
            prof = [(R - wd / 2, -depth), (R + wd / 2, -depth), (R + wd / 2, top), (R - wd / 2, top)]
            a0, a1 = math.radians(inl.get("start_deg", 0)), math.radians(inl.get("end_deg", 360))
            n = m.ctx.segs(int(96 * abs(a1 - a0) / (2 * math.pi)) + 8)
            frames = [((cx, cy), (math.sin(a0 + (a1 - a0) * k / n), -math.cos(a0 + (a1 - a0) * k / n)))
                      for k in range(n + 1)]
            m.add(sweep(prof, frames, cap=abs(a1 - a0) < 2 * math.pi - 1e-3), mat, smooth=True)
        elif shape == "disc":
            m.add(cyl(inl.get("radius", 1.0), depth + top, (cx, cy, (top - depth) / 2), segs=m.ctx.segs(64)), mat)
        else:   # rect / line
            sw, sd = inl.get("size", [inl.get("width", .05), 4.0])
            t = box((sw, sd, depth + top), (0, 0, (top - depth) / 2))
            t.transform(Matrix.Translation((cx, cy, 0)) @ _rot_z(inl.get("angle_deg", 0)))
            m.add(t, mat)


def b_cyclorama(m: Mod):
    p = m.p
    R, H, c, th = p["radius"], p["height"], max(0.0, p["cove_radius"]), p["thickness"]
    prof = [(R - c - .02, -.02)] if c > 0 else [(R, -.02)]
    for k in range(1, 9 if c > 0 else 0):
        a = math.radians(90 * k / 8)
        prof.append((R - c + c * math.sin(a), c - c * math.cos(a)))
    prof += [(R, H), (R + th, H), (R + th, -.02)]
    prof = [(u, v) for u, v in prof]
    n = m.ctx.segs(p["segments"])
    half = math.radians(p["arc_deg"]) / 2
    frames = [((0.0, 0.0), (math.sin(-half + 2 * half * i / n), -math.cos(-half + 2 * half * i / n))) for i in range(n + 1)]
    m.add(sweep(prof, frames), "surface", smooth=True)
    if p["ribs"] > 0:
        rw, rd = p["rib_width"], p["rib_depth"]
        for i in range(p["ribs"]):
            a = -half + 2 * half * (i + .5) / p["ribs"]
            t = box((rw, rd, H - c - .05), (0, -(R - rd / 2), c + (H - c - .05) / 2))
            t.transform(Matrix.Rotation(a, 4, "Z"))
            m.add(t, "rib", bevel=.008)


def b_back_wall(m: Mod):
    p = m.p
    w, h = p["size"]
    th, R = p["thickness"], p["curve_radius"]
    cols, rows = max(1, int(p["panels"][0])), max(1, int(p["panels"][1]))
    nx = max(1, int(w / .25)) if R else 1
    m.add(bend(box((w, th, h), (0, -th / 2, h / 2), nx=nx), R), "wall", bevel=.01)
    gap, pd = p["panel_gap"], p["panel_depth"]
    pw, ph = (w - gap * (cols + 1)) / cols, (h - gap * (rows + 1)) / rows
    for i in range(cols):
        for j in range(rows):
            cx = -w / 2 + gap + pw / 2 + i * (pw + gap)
            cz = gap + ph / 2 + j * (ph + gap)
            t = box((pw, pd, ph), (cx, pd / 2, cz), nx=max(1, int(pw / .25)) if R else 1)
            _sharp_bevel(t, min(p["panel_bevel"], pd * .45), m.acc.bevel_segs)
            m.add(bend(t, R), "panel")


def b_led_wall(m: Mod):
    p, ctx = m.p, m.ctx
    w, h = p["size"]
    R, bz, dp = p["curve_radius"], p["bezel"], p["depth"]
    nx = max(1, int(w / .2)) if R else 1
    frame = m.mat("frame")
    # cabinet behind the screen + bezel frame
    m.add(bend(box((w + 2 * bz, dp, h + 2 * bz), (0, -dp / 2 - .004, h / 2), nx=nx), R), frame, bevel=.006)
    for z in (-bz / 2, h + bz / 2):
        m.add(bend(box((w + 2 * bz, .02, bz), (0, .006, z), nx=nx), R), frame, bevel=.004)
    for side in (-1, 1):
        x = side * (w / 2 + bz / 2)
        t = box((bz, .02, h + 2 * bz), (x, .006, h / 2))
        m.add(bend(t, R), frame, bevel=.004)
    if p["to_floor"] and m.mod["position"][2] > .01:
        zb = m.mod["position"][2]
        m.add(bend(box((w + 2 * bz, dp * 1.2, zb - bz), (0, -dp / 2, -(zb + bz) / 2), nx=nx), R), frame, bevel=.01)
    screen = screen_for_module(ctx, m.mod)
    mat = screen_material(f"{m.mod['id']} screen", screen, size=(w, h), kind="led_wall", root=ctx.root)
    t = bend(plane(w, h, (0, .001, h / 2), nx=nx), R)
    m.child_mesh("screen", t, mat)
    register_screen(ctx, m.mod, mat)


def b_monitor(m: Mod):
    p, ctx = m.p, m.ctx
    w, h = p["size"]
    bz, dp = p["bezel"], p["depth"]
    housing = m.mat("housing")
    m.add(box((w + 2 * bz, dp, h + 2 * bz), (0, -dp / 2, 0)), housing, bevel=min(.012, bz * .6))
    m.add(box((w * .6, dp * .6, h * .5), (0, -dp - dp * .3, 0)), housing, bevel=.01)
    mount = m.mat("mount")
    if p["mount"] == "wall":
        m.add(box((.3, .25, .3), (0, -dp - .17, 0)), mount, bevel=.01)
    elif p["mount"] == "floor":
        floor_z = -m.mod["position"][2]
        top = -h / 2
        m.add(cyl(.035, top - floor_z, (0, -dp - .06, (top + floor_z) / 2), segs=16), mount)
        m.add(cyl(.32, .03, (0, -dp - .06, -m.mod["position"][2] + .015), segs=32, r2=.3), mount, bevel=.005)
    elif p["mount"] == "ceiling":
        L = p["mount_length"]
        m.add(cyl(.03, L, (0, -dp - .04, h / 2 + L / 2), segs=12), mount)
        m.add(cyl(.09, .02, (0, -dp - .04, h / 2 + L), segs=24), mount)
    screen = screen_for_module(ctx, m.mod)
    mat = screen_material(f"{m.mod['id']} screen", screen, size=(w, h), kind="monitor", root=ctx.root)
    m.child_mesh("screen", plane(w, h, (0, .002, 0)), mat)
    register_screen(ctx, m.mod, mat)


def _desk_frames(p, segs):
    if p["shape"] == "curved" and p["radius"]:
        return arc_frames(p["radius"], p["arc_deg"], segs, center_side=1.0 if p["radius"] > 0 else -1.0)
    return line_frames(-p["width"] / 2, p["width"] / 2, 1)


def _desk_sub_frames(p, segs, t0, t1):
    """Frames covering the fraction [t0, t1] of the desk length."""
    if p["shape"] == "curved" and p["radius"]:
        half = math.radians(p["arc_deg"]) / 2
        a0, a1 = -half + 2 * half * t0, -half + 2 * half * t1
        n = max(2, int(segs * (t1 - t0)))
        return arc_frames(p["radius"], p["arc_deg"], n, center_side=1.0 if p["radius"] > 0 else -1.0, a0=a0, a1=a1)
    W = p["width"]
    return line_frames(-W / 2 + W * t0, -W / 2 + W * t1, 1)


def b_desk(m: Mod):
    p, ctx = m.p, m.ctx
    d, H, tt, oh = p["depth"], p["height"], p["top_thickness"], p["overhang"]
    kh, ki, bh = p["kick_height"], p["kick_inset"], p["band_height"]
    segs = ctx.segs(p["segments"])
    fr = _desk_frames(p, segs)
    # desktop (rounded edge profile)
    m.add(sweep(rounded_rect(-d / 2 - oh, d / 2 + oh, H - tt, H, tt * .45, 3), fr), "top")
    # core body (set back so the fascia panels read as separate pieces)
    m.add(sweep(rounded_rect(-d / 2 + .02, d / 2 - .03, kh, H - tt, .005, 1), fr), "kick")
    # kick base
    m.add(sweep(rounded_rect(-d / 2 + ki, d / 2 - ki, 0, kh + .01, .004, 1), fr), "kick")
    # fascia panels with reveals
    n = max(1, p["fascia_panels"])
    gap = .014
    length = (2 * abs(p["radius"]) * math.radians(p["arc_deg"]) / 2) if (p["shape"] == "curved" and p["radius"]) else p["width"]
    gfrac = gap / max(length, .1)
    top_f = H - tt - (bh + .012 if bh > 0 else 0.0)
    for i in range(n):
        t0, t1 = i / n + (gfrac / 2 if i else 0), (i + 1) / n - (gfrac / 2 if i < n - 1 else 0)
        prof = rounded_rect(d / 2 - .035, d / 2, kh + .01, top_f, .008, 2)
        m.add(sweep(prof, _desk_sub_frames(p, segs, t0, t1)), "front")
        # host-side back panels (plain)
        m.add(sweep(rounded_rect(-d / 2, -d / 2 + .025, kh + .01, H - tt, .004, 1),
                    _desk_sub_frames(p, segs, t0, t1)), "kick")
    cap = .03 / max(length, .1)
    for t0, t1 in ((0.0, cap), (1.0 - cap, 1.0)):
        m.add(sweep(rounded_rect(-d / 2 - .002, d / 2 + .002, kh + .01, H - tt, .01, 2), _desk_sub_frames(p, 2, t0, t1)),
              "front")
    if bh > 0:
        prof = [(d / 2 - .05, top_f + .004), (d / 2 - .012, top_f + .004), (d / 2 - .012, top_f + .004 + bh),
                (d / 2 - .05, top_f + .004 + bh)]
        m.add(sweep(prof, fr), "band", smooth=False)
    # thin metal trim at the base of the fascia
    m.add(sweep(rounded_rect(d / 2 - .04, d / 2 + .004, kh + .002, kh + .018, .003, 1), fr), "trim")
    if p["logo"] and ctx.root is not None and (Path(ctx.root) / p["logo"]).is_file():
        lw, lh = p["logo_size"]
        y = d / 2 + .004
        if p["shape"] == "curved" and p["radius"] > 0:   # concave front: clear the fascia at the plate edges
            y += (lw / 2 + .03) ** 2 / (2 * max(.5, p["radius"] - d / 2))
        zc = kh + (top_f - kh) / 2
        m.add(box((lw + .06, .02, lh + .06), (0, y + .006, zc)), "trim", bevel=.006)
        mat = image_material(f"{m.mod['id']} logo", Path(ctx.root) / p["logo"], strength=1.2)
        m.child_mesh("logo", plane(lw, lh, (0, y + .0175, zc)), mat)


def b_riser(m: Mod):
    p = m.p
    h = p["height"]
    lip = .035
    if p["shape"] == "round":
        r = p["radius"]
        m.add(cyl(r, h - lip, (0, 0, lip + (h - lip) / 2), segs=m.ctx.segs(96)), "side", bevel=.01, mat_top="surface")
        m.add(cyl(r - .05, lip, (0, 0, lip / 2), segs=m.ctx.segs(96)), "side")
        if p["edge_light"]:
            m.add(cyl(r - .035, .012, (0, 0, lip * .55), segs=m.ctx.segs(96)), "edge", smooth=True)
    else:
        w, d = p["size"]
        m.add(box((w, d, h - lip), (0, 0, lip + (h - lip) / 2)), "side", bevel=.01, mat_top="surface")
        m.add(box((w - .1, d - .1, lip), (0, 0, lip / 2)), "side")
        if p["edge_light"]:
            m.add(box((w - .07, d - .07, .012), (0, 0, lip * .55)), "edge")


def b_truss(m: Mod):
    p = m.p
    L, s, seg = p["length"], p["section"], max(.2, p["segment"])
    cr, lr = p["chord_radius"], p["lace_radius"]
    metal = m.mat("metal")
    hs = s / 2
    corners = [(-hs, -hs), (hs, -hs), (hs, hs), (-hs, hs)]
    for y, z in corners:
        m.add(tube((-L / 2, y, z), (L / 2, y, z), cr, 10), metal)
    n = max(1, int(round(L / seg)))
    xs = [-L / 2 + L * i / n for i in range(n + 1)]
    faces = [((-hs, -hs), (hs, -hs)), ((hs, -hs), (hs, hs)), ((hs, hs), (-hs, hs)), ((-hs, hs), (-hs, -hs))]
    for fi, (a, b) in enumerate(faces):
        for i in range(n):
            p0 = (xs[i], *(a if (i + fi) % 2 == 0 else b))
            p1 = (xs[i + 1], *(b if (i + fi) % 2 == 0 else a))
            m.add(tube(p0, p1, lr, 6), metal)
    for x in (xs[0], xs[-1]):
        m.add(box((.012, s + .06, s + .06), (x, 0, 0)), metal, bevel=.004)


def b_column(m: Mod):
    p = m.p
    H, bh, ch = p["height"], p["base_height"], p["cap_height"]
    if p["shape"] == "round":
        r = p["radius"]
        m.add(cyl(r, H - bh - ch, (0, 0, bh + (H - bh - ch) / 2), segs=m.ctx.segs(40)), "body")
        m.add(cyl(r + .03, bh, (0, 0, bh / 2), segs=m.ctx.segs(40)), "trim", bevel=.008)
        m.add(cyl(r + .03, ch, (0, 0, H - ch / 2), segs=m.ctx.segs(40)), "trim", bevel=.008)
        front = r
    else:
        w, d = p["size"]
        m.add(box((w, d, H - bh - ch), (0, 0, bh + (H - bh - ch) / 2)), "body", bevel=.012)
        m.add(box((w + .05, d + .05, bh), (0, 0, bh / 2)), "trim", bevel=.008)
        m.add(box((w + .05, d + .05, ch), (0, 0, H - ch / 2)), "trim", bevel=.008)
        front = d / 2
    if p["strip"]:
        sw = p["strip_width"]
        m.add(box((sw + .02, .02, H - bh - ch - .1), (0, front + .002, bh + (H - bh - ch) / 2)), "trim", bevel=.004)
        m.add(box((sw, .01, H - bh - ch - .14), (0, front + .014, bh + (H - bh - ch) / 2)), "strip")


def b_light_panel(m: Mod):
    p = m.p
    w, h = p["size"]
    dp = p["depth"]
    housing = m.mat("housing")
    m.add(box((w + .04, dp, h + .04), (0, -dp / 2, 0)), housing, bevel=.008)
    diff = m.emissive(p["color"], p["strength"])
    obj = m.child_mesh("diffuser", plane(w, h, (0, .002, 0)), diff)
    m.ctx.practical_objects.setdefault(m.mod["id"], []).append(obj)
    if p["yoke"]:
        top = h / 2 + .18
        for side in (-1, 1):
            x = side * (w / 2 + .05)
            m.add(tube((x, -dp / 2, 0), (x, -dp / 2, top), .012, 8), housing)
            m.add(cyl(.03, .03, (x - side * .015, -dp / 2, 0), segs=12, axis="X"), housing)
        m.add(tube((-w / 2 - .05, -dp / 2, top), (w / 2 + .05, -dp / 2, top), .012, 8), housing)
        m.add(tube((0, -dp / 2, top), (0, -dp / 2, top + .35), .01, 8), housing)


def b_pendant(m: Mod):
    p = m.p
    drop, D = p["drop"], p["shade_size"]
    r = D / 2
    m.add(cyl(.06, .03, (0, 0, -.015), segs=20), "shade", bevel=.004)
    m.add(tube((0, 0, -.02), (0, 0, -drop), .004, 6), "cord")
    zt = -drop
    if p["shade"] == "cone":
        hgt = D * .7
        m.add(cyl(r, hgt, (0, 0, zt - hgt / 2), segs=m.ctx.segs(32), r2=r * .18), "shade")
        zb = zt - hgt
    elif p["shade"] == "dome":
        t = sphere(r, (0, 0, zt - r * .1), scale=(1, 1, .7), segs=m.ctx.segs(32), rings=10)
        bmesh.ops.delete(t, geom=[v for v in t.verts if v.co.z < zt - r * .1 - 1e-4], context="VERTS")
        m.add(t, "shade", recalc=False)
        zb = zt - r * .1
    else:
        hgt = D * .9
        m.add(cyl(r, hgt, (0, 0, zt - hgt / 2), segs=m.ctx.segs(28)), "shade")
        zb = zt - hgt
    glow = m.emissive(p["color"], p["strength"])
    t = cyl(r * .92, .006, (0, 0, zb - .004), segs=m.ctx.segs(32))
    obj = m.child_mesh("glow", t, glow, uv=False, recalc=True)
    t2 = sphere(r * .22, (0, 0, zb + .02), segs=16, rings=8)
    m.acc.add(t2, glow)
    m.ctx.practical_objects.setdefault(m.mod["id"], []).append(obj)


def b_led_strip(m: Mod):
    p = m.p
    pts = p["points"] or [[0, 0, 0], [p["length"], 0, 0]]
    w, dp = p["width"], p["depth"]
    face = {"y": Vector((0, 1, 0)), "-y": Vector((0, -1, 0)), "z": Vector((0, 0, 1)), "-z": Vector((0, 0, -1))}[p["facing"]]
    glow = m.emissive(p["color"], p["strength"])
    acc = Acc(m.ctx.quality)
    for a, b in zip(pts[:-1], pts[1:]):
        a, b = Vector(a), Vector(b)
        tvec = (b - a)
        L = tvec.length
        if L < 1e-5:
            continue
        tx = tvec.normalized()
        n = face - face.dot(tx) * tx
        if n.length < 1e-4:
            n = Vector((0, 0, 1)) if abs(tx.z) < .9 else Vector((0, 1, 0))
        n.normalize()
        side = tx.cross(n)
        basis = Matrix((tx, n, side)).transposed().to_4x4()
        xf = Matrix.Translation((a + b) / 2) @ basis
        if p["channel"]:
            m.add(box((L, dp, w + .01), (0, -dp / 2, 0)), "channel", xform=xf, bevel=.002)
        acc.add(box((L, .003, w), (0, .0015 if p["channel"] else 0, 0)), glow, xform=xf)
    obj = acc.finish(f"{m.mod['id']}.glow", m.ctx.coll, m.empty)
    if obj:
        m.objects.append(obj)
        m.ctx.practical_objects.setdefault(m.mod["id"], []).append(obj)


def b_signage(m: Mod):
    p = m.p
    mat = m.mat("letters")
    if p["face_glow"] > 0:
        mat = m.ctx.lib.get(m.mod["materials"]["letters"], emission=[1.0, 1.0, 1.0], strength=float(p["face_glow"]))
    shear = math.tan(math.radians(p["italic_deg"])) if p["italic_deg"] else 0.0
    m.text("letters", p["text"], size=p["size"], family=p["font"], mat=mat, extrude=p["extrude"], bevel=p["bevel"],
           align=p["align"], spacing=p["spacing"], shear=shear)
    if p["backlight"] > 0:
        halo = m.emissive(p["backlight_color"], p["backlight"])
        m.text("halo", p["text"], size=p["size"], family=p["font"], mat=halo, align=p["align"],
               spacing=p["spacing"], shear=shear, location=(0, -p["extrude"] / 2 - p["bevel"] - .025, 0),
               offset=p["size"] * .012)


def b_logo_plane(m: Mod):
    p, ctx = m.p, m.ctx
    w, h = p["size"]
    h = h or w
    path = Path(ctx.root) / p["image"] if ctx.root is not None else None
    if p["frame"] > 0:
        f = p["frame"]
        m.add(box((w + 2 * f, .03, h + 2 * f), (0, -.016, 0)), "frame", bevel=min(.01, f * .4))
    if p["backing"]:
        m.add(box((w + .1, .08, h + .1), (0, -.06, 0)), "backing", bevel=.01)
    if path is None or not path.is_file():
        ctx.warnings.append(f"{m.mod['id']}: image {p['image']!r} not found")
        return
    screen = screen_for_module(ctx, m.mod)
    if screen.get("_registered"):
        mat = screen_material(f"{m.mod['id']} screen", {**screen, "image": screen.get("image") or p["image"]},
                              size=(w, h), kind="monitor", root=ctx.root)
        register_screen(ctx, m.mod, mat)
    else:
        mat = image_material(f"{m.mod['id']} image", path, strength=p["strength"])
    m.child_mesh("image", plane(w, h, (0, .002, 0)), mat)


def b_window(m: Mod):
    p, ctx = m.p, m.ctx
    w, h = p["size"]
    fw, dp = p["frame"], p["depth"]
    cols, rows = max(1, int(p["mullions"][0])), max(1, int(p["mullions"][1]))
    frame = m.mat("frame")
    for x in [-w / 2 + w * i / cols for i in range(cols + 1)]:
        m.add(box((fw, dp, h + fw), (x, 0, 0)), frame, bevel=.006)
    for z in [-h / 2 + h * j / rows for j in range(rows + 1)]:
        m.add(box((w + fw, dp, fw), (0, 0, z)), frame, bevel=.006)
    sky = sky_material(f"{m.mod['id']} sky", p["colors"][0], p["colors"][-1], p["brightness"])
    obj = m.child_mesh("sky", plane(w * 1.6, h * 1.4, (0, -1.2, 0)), sky)
    if obj:
        screen = screen_for_module(ctx, m.mod)
        if screen.get("_registered"):
            register_screen(ctx, m.mod, sky)
    if p["city"]:
        rng = random.Random(p["seed"])
        city = city_material(f"{m.mod['id']} city", p["seed"])
        acc = Acc(ctx.quality)
        x = -w * .8
        while x < w * .8:
            bw = rng.uniform(.25, .7)
            bh = rng.uniform(.15, .75) * h
            yb = rng.uniform(-1.0, -.4)
            acc.add(box((bw, .1, bh), (x + bw / 2, yb, -h / 2 - .2 + bh / 2)), city)
            x += bw + rng.uniform(.0, .12)
        o = acc.finish(f"{m.mod['id']}.city", ctx.coll, m.empty)
        if o:
            m.objects.append(o)


def _leaf_strip(t, base, height, width, lean, yaw, twist, segs=6, bend_amt=.25):
    """A tapered leaf blade as a strip of quads."""
    rows = []
    for i in range(segs + 1):
        s = i / segs
        wd = width * (1 - s) ** .7 * (0.6 + 0.4 * math.sin(math.pi * min(1, s * 1.4)))
        out = lean * s + bend_amt * s * s
        z = height * s * (1 - .15 * s * lean)
        ang = yaw + twist * s
        cx, cy = base[0] + out * math.cos(yaw), base[1] + out * math.sin(yaw)
        dx, dy = -math.sin(ang) * wd / 2, math.cos(ang) * wd / 2
        rows.append((t.verts.new((cx - dx, cy - dy, base[2] + z)), t.verts.new((cx + dx, cy + dy, base[2] + z))))
    for i in range(segs):
        a, b = rows[i], rows[i + 1]
        t.faces.new((a[0], a[1], b[1], b[0]))


def b_plant(m: Mod):
    p = m.p
    rng = random.Random(p["seed"])
    pr, ph = p["pot_radius"], p["pot_height"]
    m.add(cyl(pr, ph, (0, 0, ph / 2), segs=m.ctx.segs(32), r2=pr * 1.12), "pot", bevel=.01)
    m.add(cyl(pr * 1.02, .03, (0, 0, ph - .012), segs=m.ctx.segs(32)), "soil")
    leaf = m.mat("leaf")
    H = max(.2, p["height"] - ph)
    acc = Acc(m.ctx.quality)
    for i in range(p["leaves"]):
        t = T()
        yaw = rng.uniform(0, 2 * math.pi)
        r0 = rng.uniform(0, pr * .6)
        base = (r0 * math.cos(yaw), r0 * math.sin(yaw), ph - .02)
        if p["style"] == "snake":
            _leaf_strip(t, base, H * rng.uniform(.6, 1.0), rng.uniform(.05, .08), rng.uniform(.02, .12), yaw,
                        rng.uniform(-.8, .8), 6, .05)
        elif p["style"] == "grass":
            _leaf_strip(t, base, H * rng.uniform(.5, 1.0), rng.uniform(.015, .03), rng.uniform(.1, .5), yaw,
                        rng.uniform(-.4, .4), 7, rng.uniform(.1, .4))
        else:
            _leaf_strip(t, base, H * rng.uniform(.4, .9), rng.uniform(.12, .2), rng.uniform(.2, .5), yaw,
                        rng.uniform(-.3, .3), 6, rng.uniform(.1, .3))
        acc.add(t, leaf, recalc=False)
    o = acc.finish(f"{m.mod['id']}.leaves", m.ctx.coll, m.empty)
    if o:
        m.objects.append(o)


def fan_model(m: Mod, H, center=(0, 0, 0), spin=0.0, *, wall=False, blades=4, rot=0.0, rotor=False):
    """A stylised fan facing +Y. H = overall height (desk fan) or cage diameter (wall fan)."""
    cx, cy, cz = center
    xf = Matrix.Translation(center) @ _rot_z(rot)
    if wall:
        Rc = H / 2
        hub_z = 0.0
        m.add(box((.18 * H, .25 * H, .18 * H), (0, -.3 * H, 0)), "metal", xform=xf, bevel=.01)
        m.add(cyl(.12 * H, .25 * H, (0, -.12 * H, 0), segs=24, axis="Y"), "body", xform=xf, bevel=.01)
        rings = [Rc, Rc * .8, Rc * .55, Rc * .3]
        spokes = 24
    else:
        Rc = .33 * H
        hub_z = .62 * H
        m.add(cyl(.3 * H, .05 * H, (0, 0, .025 * H), segs=32, r2=.26 * H), "blade", xform=xf, bevel=.006 * H)
        m.add(tube((0, -.02 * H, .05 * H), (0, -.02 * H, .52 * H), .03 * H, 12), "metal", xform=xf)
        m.add(cyl(.11 * H, .22 * H, (0, -.1 * H, hub_z), segs=24, axis="Y"), "blade", xform=xf, bevel=.01 * H)
        m.add(sphere(.11 * H, (0, -.21 * H, hub_z), scale=(1, .6, 1), segs=20, rings=10), "blade", xform=xf)
        rings = [Rc, Rc * .66, Rc * .33]
        spokes = 12
    yf = .07 * H if not wall else .1 * H
    for r in rings:
        dome = (1 - (r / Rc) ** 2) * .04 * H
        m.add(torus(r, .006 * H if not wall else .004 * H, (0, yf + dome, hub_z), "Y", 32 if r > Rc * .5 else 20, 5),
              "metal", xform=xf, recalc=False)
    m.add(torus(Rc, .007 * H if not wall else .005 * H, (0, yf - .09 * H, hub_z), "Y", 32, 5), "metal",
          xform=xf, recalc=False)
    for k in range(spokes):
        a = 2 * math.pi * k / spokes
        d = Vector((math.cos(a), 0, math.sin(a)))
        p0 = Vector((0, yf + .04 * H, hub_z)) + d * .05 * H
        p1 = Vector((0, yf, hub_z)) + d * Rc
        m.add(tube(p0, p1, .003 * H if not wall else .0025 * H, 5), "metal", xform=xf)
        if k % 2 == 0:
            m.add(tube(p1, Vector((0, yf - .09 * H, hub_z)) + d * Rc, .003 * H, 5), "metal", xform=xf)
    hub = Vector((0, yf - .045 * H, hub_z))
    racc = Acc(m.ctx.quality) if rotor else None
    for k in range(blades):
        a = math.radians(spin) + 2 * math.pi * k / blades
        bl = sphere(1.0, (0, 0, 0), scale=(.085 * H if not wall else .11 * H, .007 * H, .13 * H if not wall else .19 * H),
                    segs=16, rings=8)
        off = .15 * H if not wall else .24 * H
        bl.transform(Matrix.Translation((math.sin(a) * off, 0.0, math.cos(a) * off))
                     @ Matrix.Rotation(-a, 4, "Y") @ Matrix.Rotation(math.radians(18), 4, "Z"))
        if racc is not None:       # rotor parts are built around the hub so the rotor object spins about it
            racc.add(bl, m.mat("accent"), recalc=False)
        else:
            m.add(bl, "accent", xform=xf @ Matrix.Translation(hub), recalc=False)
    cap = cyl(.05 * H, .03 * H, (0, .095 * H, 0), segs=20, axis="Y")
    if racc is not None:
        racc.add(cap, m.mat("accent"), bevel=.004 * H)
        obj = racc.finish(f"{m.mod['id']}.rotor", m.ctx.coll, m.empty)
        if obj:
            obj.matrix_parent_inverse.identity()
            obj.location = xf @ hub
            obj["stage_rotor"] = True
            m.objects.append(obj)
    else:
        m.add(cap, "accent", xform=xf @ Matrix.Translation(hub), bevel=.004 * H)


def b_set_dressing(m: Mod):
    p = m.p
    kind = p["kind"]
    W, D, H = p["size"]
    rng = random.Random(p["seed"])
    if kind == "shelf":
        th = .03
        for x in (-W / 2 + th / 2, W / 2 - th / 2):
            m.add(box((th, D, H), (x, 0, H / 2)), "body", bevel=.005)
        m.add(box((W, .015, H), (0, -D / 2 + .0075, H / 2)), "body")
        n = max(1, p["shelves"])
        levels = [.08 + (H - .12) * i / n for i in range(n + 1)]
        for z in levels:
            m.add(box((W - 2 * th, D - .015, th), (0, .0075, z)), "body", bevel=.004)
        items = p["items"]
        for li, z in enumerate(levels[:-1]):
            gap_h = levels[li + 1] - z - th
            x = -W / 2 + th + .05
            while x < W / 2 - th - .1:
                kind_i = items if items != "mixed" else rng.choice(["fan", "fan", "boxes", "trophies"])
                if kind_i == "none":
                    break
                if kind_i == "fan":
                    fh = min(p["fan_size"], gap_h * .9)
                    fan_model(m, fh, (x + fh * .33, 0, z + th / 2), rng.uniform(0, 90), rot=rng.uniform(-25, 25))
                    x += fh * .75 + .04
                elif kind_i == "boxes":
                    bw = rng.uniform(.1, .22)
                    bh = min(gap_h * .8, rng.uniform(.1, .3))
                    m.add(box((bw, D * .6, bh), (x + bw / 2, 0, z + th / 2 + bh / 2)),
                          rng.choice(["body", "accent", "blade"]), bevel=.006)
                    x += bw + .03
                else:
                    th_h = min(gap_h * .85, rng.uniform(.18, .3))
                    m.add(cyl(.04, .03, (x + .05, 0, z + th / 2 + .015), segs=16), "accent")
                    m.add(cyl(.012, th_h * .45, (x + .05, 0, z + th / 2 + .03 + th_h * .22), segs=10), "accent")
                    m.add(cyl(.06, th_h * .4, (x + .05, 0, z + th / 2 + th_h * .75), segs=20, r2=.025), "accent")
                    x += .14
    elif kind == "fan":
        fan_model(m, p["fan_size"], (0, 0, 0), p["spin_deg"], rotor=True)   # animatable rotor (desk props)
    elif kind == "wall_fan":
        fan_model(m, W, (0, 0, 0), p["spin_deg"], wall=True, blades=3)
    elif kind == "crate":
        m.add(box((W, D, H), (0, 0, H / 2)), "body", bevel=.01)
        for z in (H * .3, H * .7):
            m.add(box((W + .01, D + .01, .04), (0, 0, z)), "metal", bevel=.004)
    elif kind == "pedestal":
        m.add(box((W, D, H), (0, 0, H / 2)), "body", bevel=.012)
        m.add(box((W + .03, D + .03, .03), (0, 0, H - .015)), "accent", bevel=.006)
        m.add(box((W - .04, .006, .015), (0, D / 2 + .003, H - .05)), "glow")
    elif kind == "trophy":
        m.add(box((W * .7, D * .7, H * .2), (0, 0, H * .1)), "body", bevel=.008)
        m.add(cyl(W * .08, H * .3, (0, 0, H * .35), segs=16), "accent")
        m.add(cyl(W * .13, H * .45, (0, 0, H * .72), segs=28, r2=W * .36), "accent", bevel=.004)
        for s in (-1, 1):
            m.add(torus(H * .1, W * .025, (s * W * .3, 0, H * .78), "Y", 16, 6), "accent", recalc=False)
    elif kind == "speaker":
        m.add(box((W, D, H), (0, 0, H / 2)), "body", bevel=.01)
        for z, r in ((H * .3, W * .35), (H * .75, W * .15)):
            m.add(cyl(r, .02, (0, D / 2 + .005, z), segs=28, axis="Y"), "blade", bevel=.004)
    elif kind == "dial":
        # rotary speed control: sloped housing, face plate, knob with pointer, tick marks + labels
        labels = [str(x) for x in (p.get("labels") or ["OFF", "1", "2", "3"])] or ["OFF"]
        setting = min(max(int(p.get("setting", 0)), 0), len(labels) - 1)
        m.add(box((W, D, H * .25), (0, 0, H * .125)), "body", bevel=.008)
        m.add(box((W * .96, D * .8, H * .8), (0, -D * .08, H * .6)), "body", bevel=.012)
        fy = D * .32 + .004                      # front face plane (+Y)
        cz = H * .55
        R = min(W, H) * .2
        m.add(box((W * .86, .006, H * .62), (0, fy, cz + H * .02)), "blade", bevel=.003)
        span = math.radians(150)
        angs = [(-span / 2 + span * i / max(1, len(labels) - 1)) if len(labels) > 1 else 0.0
                for i in range(len(labels))]
        for i, a in enumerate(angs):   # a: clockwise from straight up, seen from the front (+Y)
            d = Vector((-math.sin(a), 0, math.cos(a)))   # -X is the viewer's right when facing -Y
            c = Vector((0, fy + .006, cz)) + d * (R * 1.35)
            m.add(box((.006, .004, R * .32), tuple(c)), "glow" if i == setting else "accent",
                  xform=Matrix.Translation(c) @ Matrix.Rotation(-a, 4, "Y") @ Matrix.Translation(-c))
            lc = Vector((0, fy + .004, cz)) + d * (R * 1.95)
            m.text(f"label{i}", labels[i], size=R * .42, family="sans_bold", mat=m.mat("glow" if i == setting else "accent"),
                   extrude=.002, location=tuple(lc))
        m.add(cyl(R, .04, (0, fy + .02, cz), segs=m.ctx.segs(40), axis="Y"), "accent", bevel=.004)
        m.add(cyl(R * .82, .02, (0, fy + .045, cz), segs=m.ctx.segs(40), axis="Y"), "metal", bevel=.003)
        # pointer: its own object, origin on the knob axis, so a dial event can turn it (rotation about Y)
        pacc = Acc(m.ctx.quality)
        pacc.add(box((R * .14, .01, R * .8), (0, 0, R * .45)), m.mat("glow"))
        pobj = pacc.finish(f"{m.mod['id']}.pointer", m.ctx.coll, m.empty)
        if pobj:
            pobj.matrix_parent_inverse.identity()
            pobj.location = (0, fy + .057, cz)
            pobj.rotation_euler = (0.0, -angs[setting], 0.0)
            pobj["stage_dial_angles"] = [float(x) for x in angs]
            m.objects.append(pobj)
    elif kind == "turntable":
        r = W / 2
        m.add(cyl(r, H * .7, (0, 0, H * .35), segs=m.ctx.segs(48)), "body", bevel=.006)
        m.add(cyl(r * .96, H * .3, (0, 0, H * .7 + H * .15), segs=m.ctx.segs(48)), "accent", bevel=.004)
        m.add(torus(r * 1.0, .006, (0, 0, H * .7), "Z", m.ctx.segs(64), 6), "glow", recalc=False)


def b_stool(m: Mod):
    p = m.p
    sh, sr, br = p["seat_height"], p["seat_radius"], p["base_radius"]
    m.add(cyl(sr, .07, (0, 0, sh - .035), segs=m.ctx.segs(32)), "seat", bevel=.02)
    m.add(cyl(.025, sh - .1, (0, 0, (sh - .07) / 2 + .02), segs=16), "metal")
    m.add(cyl(br, .03, (0, 0, .015), segs=m.ctx.segs(32), r2=br * .85), "metal", bevel=.006)
    m.add(torus(sr * .95, .01, (0, 0, sh * .38), "Z", 32, 6), "metal", recalc=False)
    for k in range(3):
        a = 2 * math.pi * k / 3
        m.add(tube((0, 0, sh * .38), (math.cos(a) * sr * .95, math.sin(a) * sr * .95, sh * .38), .007, 6), "metal")
    if p["back"]:
        m.add(sweep(rounded_rect(-.015, .015, sh + .12, sh + .4, .01, 2),
                    arc_frames(sr, 140, 16, center_side=1.0)), "seat")
        for s in (-1, 1):
            m.add(tube((s * sr * .6, -sr * .75, sh), (s * sr * .6, -sr * .8, sh + .2), .008, 6), "metal")


def b_bench(m: Mod):
    p = m.p
    W, D, H, tt = p["width"], p["depth"], p["height"], p["top_thickness"]
    m.add(box((W, D, tt), (0, 0, H - tt / 2)), "top", bevel=.008)
    leg = .045
    frame = m.mat("frame")
    for x in (-W / 2 + .08, W / 2 - .08):
        for y in (-D / 2 + .06, D / 2 - .08):
            m.add(box((leg, leg, H - tt), (x, y, (H - tt) / 2)), frame, bevel=.004)
        m.add(box((leg * .7, D - .12, leg * .7), (x, -.01, .14)), frame, bevel=.003)
    m.add(box((W - .16, leg * .7, leg * .8), (0, -D / 2 + .06, H - tt - leg * .4)), frame, bevel=.003)
    if p["shelf"]:
        m.add(box((W - .2, D - .16, .025), (0, -.01, .2)), "top", bevel=.004)
    band_z = H - tt - .05
    if p["front_panel"]:
        n = max(1, int(round(W / 1.5)))
        pw = (W - .02 - .012 * (n - 1)) / n
        ph = H - tt - .1                        # panels run from the kick rail up to the underside of the top
        for i in range(n):
            x = -W / 2 + .01 + pw / 2 + i * (pw + .012)
            m.add(box((pw, .03, ph), (x, D / 2 - .03, .1 + ph / 2)), "front", bevel=.008)
        # recessed dark inner panel behind the front (closes the seams so nothing shows through)
        m.add(box((W - .1, .012, H - tt - .06), (0, D / 2 - .06, .06 + (H - tt - .06) / 2)), "front")
        m.add(box((W - .1, .05, .1), (0, D / 2 - .05, .05)), frame, bevel=.004)
        m.add(box((W - .02, .016, .012), (0, D / 2 - .016, .105)), frame, bevel=.002)
    if p["band"]:
        m.add(box((W - .1, .012, .018), (0, D / 2 - .012, band_z)), "band")
    if p["label"]:
        lab = m.ctx.lib.emissive([1.0, .95, .88], 3.0)
        m.text("label", p["label"], size=p["label_size"], family=p["label_font"], mat=lab, extrude=.004,
               location=(0, D / 2 - .01, band_z - .09), spacing=1.15)


BUILDERS = {
    "floor": b_floor, "cyclorama": b_cyclorama, "back_wall": b_back_wall, "led_wall": b_led_wall,
    "monitor": b_monitor, "desk": b_desk, "riser": b_riser, "truss": b_truss, "column": b_column,
    "light_panel": b_light_panel, "pendant": b_pendant, "led_strip": b_led_strip, "signage": b_signage,
    "logo_plane": b_logo_plane, "window": b_window, "plant": b_plant, "set_dressing": b_set_dressing,
    "stool": b_stool, "bench": b_bench,
}


# -------------------------------------------------------------------------------------- screens
def screen_for_module(ctx: Ctx, mod: dict) -> dict:
    """Screen params for a module: module params overridden by the set's ``screens`` entry."""
    params = {k: mod["params"].get(k) for k in set_spec.SCREEN_PARAMS if k in mod["params"]}
    for name, s in ctx.spec["screens"].items():
        if s["module"] == mod["id"]:
            params.update({k: v for k, v in s.items() if k in set_spec.SCREEN_PARAMS})
            params["_registered"] = name
            break
    params.setdefault("content", "gradient")
    params.setdefault("colors", [[.01, .03, .08], [0, .3, .42]])
    params.setdefault("brightness", 1.2)
    params.setdefault("fit", "cover")
    return params


def register_screen(ctx: Ctx, mod: dict, mat):
    ctx.module_screens[mod["id"]] = mat
    for name, s in ctx.spec["screens"].items():
        if s["module"] == mod["id"]:
            ctx.screen_materials[name] = mat
            mat["stage_screen"] = name


# ---------------------------------------------------------------------------------------- entry
def build_set(scene, spec, root, *, quality="preview") -> dict:
    """Build every visible module into a collection named after the set. Returns ``set_anchors(spec)`` plus
    ``screen_materials`` {screen: Material}, ``practical_objects`` {module id: [Object]}, ``collection``,
    ``objects`` {module id: [Object]} and ``warnings``."""
    root = Path(root) if root is not None else set_spec.project_root()
    spec = set_spec.load_set(spec, root=root)
    coll = bpy.data.collections.new(spec["id"])
    scene.collection.children.link(coll)
    lib = MaterialLibrary(spec, root, prefix=f"{spec['id']}:")
    ctx = Ctx(scene, spec, root, coll, lib, quality)
    objects = {}
    for mod in spec["modules"]:
        if not mod["visible"]:
            continue
        m = Mod(ctx, mod)
        BUILDERS[mod["type"]](m)
        objects[mod["id"]] = m.finish()
        if mod["id"] in spec["practicals"]:
            ctx.practical_objects.setdefault(mod["id"], [])
            for o in objects[mod["id"]]:
                if o.type in ("MESH", "FONT") and o not in ctx.practical_objects[mod["id"]] and \
                        mod["type"] not in ("pendant", "light_panel", "led_strip"):
                    ctx.practical_objects[mod["id"]].append(o)
    anchors = set_spec.set_anchors(spec)
    anchors["screen_materials"] = dict(ctx.screen_materials)
    anchors["practical_objects"] = {k: v for k, v in ctx.practical_objects.items() if k in spec["practicals"]}
    anchors["collection"] = coll
    anchors["objects"] = objects
    anchors["warnings"] = sorted(set(ctx.warnings))
    return anchors
