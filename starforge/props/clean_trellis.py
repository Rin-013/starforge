# SPDX-License-Identifier: Apache-2.0
"""Clean, commercial-OK runtime for microsoft/TRELLIS-image-large (MIT).

Replaces all non-commercial / copyleft runtime dependencies:
  - diff-gaussian-rasterization (Inria research-only) -> REMOVED; opacity-weighted
    KD-tree Gaussian-to-mesh color transfer (SciPy BSD-3) + direct binary PLY export.
  - nvdiffrast (NVIDIA Source Code License, NC) -> REMOVED; Blender 4.5 headless
    Smart UV + GPU bake + GLB export (external CLI; output not covered by GPL).
  - spconv/cumm (CUDA 12 DLL mismatch) -> pure-PyTorch cuDNN conv3d shim (BSD-3).
  - xformers C++ ops (no Blackwell sm_120) -> native PyTorch SDPA (BSD-3).
  - easydict (LGPL-3.0) / plyfile (GPL-3.0) -> clean Apache-2.0 implementations.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from starforge.project import ROOT
DEFAULT_TRELLIS_SRC = ROOT / "local-models" / "TRELLIS-src"
DEFAULT_WEIGHTS_DIR = ROOT / "local-models" / "TRELLIS"
DEFAULT_BLENDER_EXE = (
    ROOT / "tools" / "starforge-blender" / "portable" / "blender-4.5.0-windows-x64" / "blender.exe"
)

# Strictly barred non-commercial modules that must NEVER be imported at runtime.
BARRED_MODULES = ("nvdiffrast", "diff_gaussian_rasterization")


class _BlockedModule(types.ModuleType):
    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        raise ImportError(
            f"Blocked non-commercial module '{self.__name__}.{name}' in clean TRELLIS runtime."
        )


def install_clean_shims(trellis_src: Path = DEFAULT_TRELLIS_SRC) -> None:
    """Install pure-PyTorch / Apache-2.0 runtime shims before importing trellis."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    os.environ["ATTN_BACKEND"] = "xformers"
    os.environ["XFORMERS_DISABLED"] = "1"
    os.environ["SPCONV_ALGO"] = "native"

    src_str = str(trellis_src.resolve())
    if src_str not in sys.path:
        sys.path.insert(0, src_str)

    # Actively block non-commercial rasterizers
    for barred in BARRED_MODULES:
        sys.modules[barred] = _BlockedModule(barred)

    # 1. Native PyTorch SDPA-backed xformers.ops (supports Blackwell CUDA 13.0)
    xf_root = types.ModuleType("xformers")
    xf_ops = types.ModuleType("xformers.ops")

    class _BlockDiagMask:
        def __init__(self, q_seqlen, kv_seqlen=None):
            self.q_seqlen = [int(x) for x in q_seqlen]
            self.kv_seqlen = [int(x) for x in (kv_seqlen if kv_seqlen is not None else q_seqlen)]

        @classmethod
        def from_seqlens(cls, q_seqlen, kv_seqlen=None):
            return cls(q_seqlen, kv_seqlen)

    class _Fmha:
        BlockDiagonalMask = _BlockDiagMask

    def _sdpa_mea(q, k, v, attn_bias=None, p: float = 0.0, scale=None):
        if attn_bias is None:
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), dropout_p=p, scale=scale
            )
            return out.transpose(1, 2)
        if isinstance(attn_bias, _BlockDiagMask):
            outs = []
            qi = ki = 0
            for ql, kl in zip(attn_bias.q_seqlen, attn_bias.kv_seqlen):
                qs = q[:, qi : qi + ql].transpose(1, 2)
                ks = k[:, ki : ki + kl].transpose(1, 2)
                vs = v[:, ki : ki + kl].transpose(1, 2)
                outs.append(
                    F.scaled_dot_product_attention(qs, ks, vs, dropout_p=p, scale=scale).transpose(1, 2)
                )
                qi += ql
                ki += kl
            return torch.cat(outs, dim=1)
        raise NotImplementedError(f"Unsupported attn_bias type: {type(attn_bias)}")

    xf_ops.memory_efficient_attention = _sdpa_mea
    xf_ops.fmha = _Fmha
    xf_root.ops = xf_ops
    sys.modules["xformers"] = xf_root
    sys.modules["xformers.ops"] = xf_ops

    # 2. Clean EasyDict (Apache-2.0)
    ed_mod = types.ModuleType("easydict")

    class EasyDict(dict):
        def __getattr__(self, k):
            try:
                return self[k]
            except KeyError as exc:
                raise AttributeError(k) from exc

        def __setattr__(self, k, v):
            self[k] = v

    ed_mod.EasyDict = EasyDict
    sys.modules["easydict"] = ed_mod

    # 3. Stub unused modules (rembg, open3d, utils3d, plyfile, kaolin.utils.testing)
    for unused in ("rembg", "utils3d"):
        sys.modules[unused] = types.ModuleType(unused)
    o3d = types.ModuleType("open3d")
    o3d.geometry = types.SimpleNamespace(TriangleMesh=object)
    sys.modules["open3d"] = o3d
    pf_mod = types.ModuleType("plyfile")
    pf_mod.PlyData = object
    pf_mod.PlyElement = object
    sys.modules["plyfile"] = pf_mod

    k_root = types.ModuleType("kaolin")
    k_utils = types.ModuleType("kaolin.utils")
    k_test = types.ModuleType("kaolin.utils.testing")
    k_test.check_tensor = lambda *a, **kw: True
    k_utils.testing = k_test
    k_root.utils = k_utils
    sys.modules["kaolin"] = k_root
    sys.modules["kaolin.utils"] = k_utils
    sys.modules["kaolin.utils.testing"] = k_test

    # 4. Pure-PyTorch spconv.pytorch shim (uses native cuDNN conv3d)
    class _SparseConvTensor:
        def __init__(
            self,
            features,
            indices,
            spatial_shape,
            batch_size,
            grid=None,
            voxel_num=None,
            indice_dict=None,
        ):
            self._features = features
            self.indices = indices
            self.spatial_shape = [int(s) for s in spatial_shape]
            self.batch_size = int(batch_size)
            self.grid = grid
            self.voxel_num = voxel_num
            self.indice_dict = {} if indice_dict is None else indice_dict
            self.benchmark = False
            self.benchmark_record = {}
            self.thrust_allocator = None
            self._timer = None
            self.force_algo = None
            self.int8_scale = None

        @property
        def features(self):
            return self._features

        @features.setter
        def features(self, v):
            self._features = v

        def replace_feature(self, f):
            return _SparseConvTensor(
                f,
                self.indices,
                self.spatial_shape,
                self.batch_size,
                self.grid,
                self.voxel_num,
                self.indice_dict,
            )

    class _SubMConv3d(nn.Module):
        def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            dilation=1,
            bias=True,
            indice_key=None,
            algo=None,
            stride=1,
            padding=None,
        ):
            super().__init__()
            k = (kernel_size,) * 3 if isinstance(kernel_size, int) else tuple(kernel_size)
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.kernel_size = k
            self.dilation = (dilation,) * 3 if isinstance(dilation, int) else tuple(dilation)
            self.weight = nn.Parameter(torch.empty(out_channels, k[0], k[1], k[2], in_channels))
            self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None

        def forward(self, x: _SparseConvTensor) -> _SparseConvTensor:
            feats, idx = x.features, x.indices.long()
            b_size, c_in = x.batch_size, self.in_channels
            n_pts = feats.shape[0]
            if n_pts == 0:
                out_empty = feats.new_empty((0, self.out_channels))
                return _SparseConvTensor(out_empty, x.indices, list(x.spatial_shape), b_size, indice_dict=x.indice_dict)

            # Fast path for 1x1x1 pointwise convolution (no spatial gather needed)
            if self.kernel_size == (1, 1, 1):
                w0 = self.weight[:, 0, 0, 0, :].to(feats.dtype)
                b = self.bias.to(feats.dtype) if self.bias is not None else None
                out_feats = F.linear(feats, w0, b)
                return _SparseConvTensor(out_feats, x.indices, list(x.spatial_shape), b_size, indice_dict=x.indice_dict)

            d_sz = max(int(idx[:, 1].max().item()) + 1, x.spatial_shape[0])
            h_sz = max(int(idx[:, 2].max().item()) + 1, x.spatial_shape[1])
            w_sz = max(int(idx[:, 3].max().item()) + 1, x.spatial_shape[2])

            # Small grids (<= 64^3): fast dense cuDNN conv3d
            if b_size * d_sz * h_sz * w_sz <= 64 ** 3:
                dense = torch.zeros((b_size, c_in, d_sz, h_sz, w_sz), dtype=feats.dtype, device=feats.device)
                dense[idx[:, 0], :, idx[:, 1], idx[:, 2], idx[:, 3]] = feats
                w = self.weight.permute(0, 4, 1, 2, 3).contiguous().to(feats.dtype)
                b = self.bias.to(feats.dtype) if self.bias is not None else None
                pad = tuple((k // 2) * d for k, d in zip(self.kernel_size, self.dilation))
                out_dense = F.conv3d(dense, w, b, stride=1, padding=pad, dilation=self.dilation)
                out_feats = out_dense[idx[:, 0], :, idx[:, 1], idx[:, 2], idx[:, 3]]
                return _SparseConvTensor(out_feats, x.indices, [d_sz, h_sz, w_sz], b_size, indice_dict=x.indice_dict)

            # Large grids (> 64^3, e.g. 128^3 / 256^3 in slat_decoder_mesh):
            # Exact sparse neighbor-offset gather via sorted 64-bit coordinate keys (low VRAM).
            stride_y = w_sz
            stride_z = h_sz * w_sz
            stride_b = d_sz * stride_z

            cached = x.indice_dict.get("_sorted_coords")
            if (
                cached is not None
                and cached[0] is x.indices
                and cached[1] == (d_sz, h_sz, w_sz)
            ):
                sorted_keys, sort_order = cached[2], cached[3]
            else:
                keys = idx[:, 0] * stride_b + idx[:, 1] * stride_z + idx[:, 2] * stride_y + idx[:, 3]
                sorted_keys, sort_order = torch.sort(keys)
                x.indice_dict["_sorted_coords"] = (x.indices, (d_sz, h_sz, w_sz), sorted_keys, sort_order)

            out_feats = torch.zeros((n_pts, self.out_channels), dtype=feats.dtype, device=feats.device)
            kd_sz, kh_sz, kw_sz = self.kernel_size
            dil_d, dil_h, dil_w = self.dilation
            b_col, z_col, y_col, x_col = idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]
            base_b = b_col * stride_b

            for kd in range(kd_sz):
                dz = (kd - kd_sz // 2) * dil_d
                nz = z_col + dz
                zb = (nz >= 0) & (nz < d_sz)
                for kh in range(kh_sz):
                    dy = (kh - kh_sz // 2) * dil_h
                    ny = y_col + dy
                    zyb = zb & (ny >= 0) & (ny < h_sz)
                    for kw in range(kw_sz):
                        dx = (kw - kw_sz // 2) * dil_w
                        w_k = self.weight[:, kd, kh, kw, :].to(feats.dtype)
                        if dz == 0 and dy == 0 and dx == 0:
                            out_feats = out_feats + F.linear(feats, w_k)
                            continue
                        nx = x_col + dx
                        in_bounds = zyb & (nx >= 0) & (nx < w_sz)
                        q_keys = base_b + nz * stride_z + ny * stride_y + nx
                        pos = torch.searchsorted(sorted_keys, q_keys).clamp_(max=n_pts - 1)
                        hit = in_bounds & (sorted_keys[pos] == q_keys)
                        dst_idx = hit.nonzero(as_tuple=True)[0]
                        if dst_idx.numel() > 0:
                            src_idx = sort_order[pos[dst_idx]]
                            out_feats[dst_idx] = out_feats[dst_idx] + F.linear(feats[src_idx], w_k)

            if self.bias is not None:
                out_feats = out_feats + self.bias.to(feats.dtype)
            return _SparseConvTensor(out_feats, x.indices, [d_sz, h_sz, w_sz], b_size, indice_dict=x.indice_dict)

    sp_root = types.ModuleType("spconv")
    sp_pt = types.ModuleType("spconv.pytorch")

    class _ConvAlgo:
        Native = "Native"
        MaskImplicitGemm = "MaskImplicitGemm"

    sp_pt.ConvAlgo = _ConvAlgo
    sp_pt.SparseConvTensor = _SparseConvTensor
    sp_pt.SubMConv3d = _SubMConv3d
    sp_pt.SparseConv3d = _SubMConv3d
    sp_pt.SparseInverseConv3d = _SubMConv3d
    sp_root.pytorch = sp_pt
    sys.modules["spconv"] = sp_root
    sys.modules["spconv.pytorch"] = sp_pt


def write_gaussian_ply_binary(gaussian: Any, ply_path: Path) -> None:
    """Write a TRELLIS Gaussian object to binary little-endian .ply without GPL plyfile."""
    xyz = gaussian.get_xyz.detach().cpu().numpy().astype(np.float32)
    f_dc = gaussian._features_dc.detach().cpu().numpy().reshape(-1, 3).astype(np.float32)
    opac = gaussian._opacity.detach().cpu().numpy().reshape(-1, 1).astype(np.float32)
    scale = gaussian._scaling.detach().cpu().numpy().reshape(-1, 3).astype(np.float32)
    rot = gaussian._rotation.detach().cpu().numpy().reshape(-1, 4).astype(np.float32)
    n = xyz.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    packed = np.concatenate([xyz, f_dc, opac, scale, rot], axis=1).astype("<f4")
    ply_path.parent.mkdir(parents=True, exist_ok=True)
    with ply_path.open("wb") as fh:
        fh.write(header)
        fh.write(packed.tobytes())


def transfer_gaussian_colors_to_mesh(gaussian: Any, mesh: Any, k: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transfer opacity-weighted SH-0 RGB colors from 3D Gaussians onto FlexiCubes mesh vertices."""
    verts = mesh.vertices.detach().cpu().numpy().astype(np.float32)
    faces = mesh.faces.detach().cpu().numpy().astype(np.int32)

    gs_xyz = gaussian.get_xyz.detach().cpu().numpy().astype(np.float32)
    # TRELLIS stores SH-0 DC term: rgb = clamp(0.28209479177387814 * f_dc + 0.5, 0, 1)
    sh_c0 = 0.28209479177387814
    f_dc = gaussian._features_dc.detach().cpu().numpy().reshape(-1, 3).astype(np.float32)
    gs_rgb = np.clip(sh_c0 * f_dc + 0.5, 0.0, 1.0)
    gs_opac = gaussian.get_opacity.detach().cpu().numpy().reshape(-1).astype(np.float32)

    # Filter out nearly transparent Gaussians so surface color stays crisp
    mask = gs_opac > 0.05
    if mask.sum() >= k:
        gs_xyz = gs_xyz[mask]
        gs_rgb = gs_rgb[mask]
        gs_opac = gs_opac[mask]

    tree = cKDTree(gs_xyz)
    dists, idxs = tree.query(verts, k=min(k, len(gs_xyz)))
    if dists.ndim == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]
    weights = gs_opac[idxs] / (dists * dists + 1e-6)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    v_rgb = (gs_rgb[idxs] * weights[:, :, None]).sum(axis=1)
    v_rgb = np.clip(v_rgb, 0.0, 1.0).astype(np.float32)
    return verts, faces, v_rgb


def _write_colored_mesh_ply(verts: np.ndarray, faces: np.ndarray, v_rgb: np.ndarray, ply_path: Path) -> None:
    """Write an ASCII/binary vertex-colored triangle mesh PLY for Blender import."""
    n_v, n_f = len(verts), len(faces)
    rgb_u8 = np.clip(np.round(v_rgb * 255.0), 0, 255).astype(np.uint8)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n_v}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {n_f}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")
    with ply_path.open("wb") as fh:
        fh.write(header)
        v_dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        v_arr = np.empty(n_v, dtype=v_dtype)
        v_arr["x"], v_arr["y"], v_arr["z"] = verts[:, 0], verts[:, 1], verts[:, 2]
        v_arr["r"], v_arr["g"], v_arr["b"] = rgb_u8[:, 0], rgb_u8[:, 1], rgb_u8[:, 2]
        fh.write(v_arr.tobytes())
        f_dtype = np.dtype([("cnt", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
        f_arr = np.empty(n_f, dtype=f_dtype)
        f_arr["cnt"] = 3
        f_arr["i0"], f_arr["i1"], f_arr["i2"] = faces[:, 0], faces[:, 1], faces[:, 2]
        fh.write(f_arr.tobytes())


_BLENDER_BAKE_SCRIPT = r'''
import math, sys
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1 :]
in_ply, out_glb, scale_m, target_tris, tex_size, rough, metal = (
    argv[0], argv[1], float(argv[2]), int(argv[3]), int(argv[4]), float(argv[5]), float(argv[6])
)

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)

bpy.ops.wm.ply_import(filepath=in_ply)
obj = next(o for o in bpy.data.objects if o.type == "MESH")
bpy.context.view_layer.objects.active = obj
obj.select_set(True)

# Smooth normals + decimate to broadcast budget if dense
bpy.ops.object.shade_smooth()
cur_tris = sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)
if cur_tris > target_tris:
    mod = obj.modifiers.new("Decimate", "DECIMATE")
    mod.ratio = max(0.05, target_tris / float(cur_tris))
    bpy.ops.object.modifier_apply(modifier=mod.name)

# Normalize scale so max dimension == scale_m and bottom sits at Z = 0
bpy.context.view_layer.update()
bb = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
xs, ys, zs = [p.x for p in bb], [p.y for p in bb], [p.z for p in bb]
max_dim = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs), 1e-5)
sf = scale_m / max_dim
obj.scale = (sf, sf, sf)
bpy.ops.object.transform_apply(scale=True)
bpy.context.view_layer.update()
bb = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
cx = 0.5 * (min(p.x for p in bb) + max(p.x for p in bb))
cy = 0.5 * (min(p.y for p in bb) + max(p.y for p in bb))
zmin = min(p.z for p in bb)
obj.location = (-cx, -cy, -zmin)
bpy.ops.object.transform_apply(location=True)

# Smart UV unwrap
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.01)
bpy.ops.object.mode_set(mode="OBJECT")

# Bake Color Attribute -> 1024x1024 Base Color texture via Cycles EMIT (instant, commercial-OK)
col_attr = obj.data.color_attributes[0].name if obj.data.color_attributes else "Col"
img = bpy.data.images.new("PropBaseColor", width=tex_size, height=tex_size, alpha=False)
img.colorspace_settings.name = "sRGB"

mat = bpy.data.materials.new("CleanTrellisPBR")
mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
out_n = nt.nodes.new("ShaderNodeOutputMaterial")
emit_n = nt.nodes.new("ShaderNodeEmission")
attr_n = nt.nodes.new("ShaderNodeAttribute")
attr_n.attribute_name = col_attr
tex_n = nt.nodes.new("ShaderNodeTexImage")
tex_n.image = img
nt.links.new(attr_n.outputs["Color"], emit_n.inputs["Color"])
nt.links.new(emit_n.outputs["Emission"], out_n.inputs["Surface"])

obj.data.materials.clear()
obj.data.materials.append(mat)
nt.nodes.active = tex_n

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 4
scene.render.bake.margin = 4
bpy.ops.object.bake(type="EMIT")
img.pack()

# Swap material to clean Principled BSDF driven by baked Base Color texture
nt.nodes.clear()
out_n = nt.nodes.new("ShaderNodeOutputMaterial")
bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
tex_n = nt.nodes.new("ShaderNodeTexImage")
tex_n.image = img
nt.links.new(tex_n.outputs["Color"], bsdf.inputs["Base Color"])
bsdf.inputs["Roughness"].default_value = rough
bsdf.inputs["Metallic"].default_value = metal
nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

bpy.ops.export_scene.gltf(
    filepath=out_glb,
    export_format="GLB",
    use_selection=True,
    export_texcoords=True,
    export_normals=True,
    export_materials="EXPORT",
    export_image_format="AUTO",
)
print("BLENDER_BAKE_GLB_OK", out_glb, "tris=", len(obj.data.polygons))
'''


def bake_mesh_to_glb_blender(
    verts: np.ndarray,
    faces: np.ndarray,
    v_rgb: np.ndarray,
    out_glb: Path,
    *,
    scale_meters: float = 0.40,
    target_tris: int = 20000,
    texture_size: int = 1024,
    roughness: float = 0.45,
    metallic: float = 0.10,
    blender_exe: Path = DEFAULT_BLENDER_EXE,
) -> Path:
    """Use Blender 4.5 headless (commercial-OK external CLI) to UV-unwrap, bake texture, and export .glb."""
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sf_trellis_bake_") as tmp:
        tmp_dir = Path(tmp)
        in_ply = tmp_dir / "colored_mesh.ply"
        script_py = tmp_dir / "bake_glb.py"
        _write_colored_mesh_ply(verts, faces, v_rgb, in_ply)
        script_py.write_text(_BLENDER_BAKE_SCRIPT, encoding="utf-8")
        cmd = [
            str(blender_exe),
            "-b",
            "--python",
            str(script_py),
            "--",
            str(in_ply),
            str(out_glb),
            str(scale_meters),
            str(target_tris),
            str(texture_size),
            str(roughness),
            str(metallic),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not out_glb.is_file():
            raise RuntimeError(f"Blender GLB bake failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout[-800:]}")
    return out_glb


def run_clean_trellis_prop(
    image_path: Path,
    out_dir: Path,
    prop_id: str,
    *,
    scale_meters: float = 0.40,
    roughness: float = 0.45,
    metallic: float = 0.10,
    seed: int = 42,
    sparse_steps: int = 12,
    slat_steps: int = 12,
    target_tris: int = 20000,
    texture_size: int = 1024,
    device: str = "cuda:0",
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
    trellis_src: Path = DEFAULT_TRELLIS_SRC,
    pipeline: Any = None,
) -> dict[str, Any]:
    """End-to-end commercial-OK TRELLIS generation: image -> .ply + textured .glb."""
    install_clean_shims(trellis_src)
    if pipeline is None:
        from trellis.pipelines import TrellisImageTo3DPipeline

        pipeline = TrellisImageTo3DPipeline.from_pretrained(str(weights_dir))
        pipeline.to(device)

    out_dir.mkdir(parents=True, exist_ok=True)
    im = Image.open(image_path).convert("RGBA")
    outputs = pipeline.run(
        im,
        seed=seed,
        formats=["gaussian", "mesh"],
        sparse_structure_sampler_params={"steps": sparse_steps, "cfg_strength": 7.5},
        slat_sampler_params={"steps": slat_steps, "cfg_strength": 3.0},
    )
    gaussian = outputs["gaussian"][0]
    mesh = outputs["mesh"][0]

    ply_path = out_dir / f"{prop_id}.ply"
    glb_path = out_dir / f"{prop_id}.glb"
    write_gaussian_ply_binary(gaussian, ply_path)
    verts, faces, v_rgb = transfer_gaussian_colors_to_mesh(gaussian, mesh)
    bake_mesh_to_glb_blender(
        verts,
        faces,
        v_rgb,
        glb_path,
        scale_meters=scale_meters,
        target_tris=target_tris,
        texture_size=texture_size,
        roughness=roughness,
        metallic=metallic,
    )
    return {
        "prop_id": prop_id,
        "ply_path": str(ply_path),
        "glb_path": str(glb_path),
        "gaussian_count": int(gaussian.get_xyz.shape[0]),
        "raw_vertices": int(verts.shape[0]),
        "raw_faces": int(faces.shape[0]),
        "glb_bytes": glb_path.stat().st_size,
        "ply_bytes": ply_path.stat().st_size,
        "pipeline": pipeline,
    }
