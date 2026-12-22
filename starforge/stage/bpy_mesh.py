"""Mesh building for stage sets: the accumulator a module is built in and the shapes it is built from."""
from __future__ import annotations

import math

import bmesh
import bpy
from mathutils import Matrix, Vector

SHARP_ANGLE = math.radians(38)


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
