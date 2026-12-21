"""Blender side of stage lighting (import only inside Blender 4.5).

* :func:`apply_lights` builds/updates the lights of a ``light_rig.plan_lights`` plan in one collection
  (idempotent: lights are matched by plan name, so a per-frame mood plan can update and keyframe them),
  plus the HDRI world.
* :func:`apply_render_settings` sets EEVEE Next quality (raytracing/screen trace, shadows, fast GI/AO,
  light threshold, volumetric haze), AgX colour management, film filter, motion blur and the compositor
  Glare (bloom / fog glow) that makes practicals and LED walls bloom.
* :func:`prepare_avatar_materials` turns glTF-imported VRM materials into lit materials. VRM 0.x MToon
  materials arrive through the glTF importer as ``KHR_materials_unlit`` (emission + light-path mix), which
  ignores every light in the scene; without this step the rig cannot model faces at all.
"""
from __future__ import annotations

import math
from pathlib import Path

import bpy
from mathutils import Vector

from starforge.stage import light_rig

from starforge.project import ROOT
WORLD_NAME = "Stage world"


# ----------------------------------------------------------------------------------- helpers
def _set(obj, attr: str, value) -> bool:
    """Set an RNA property if this Blender build has it; never raises (API drift between 4.x builds)."""
    if obj is None or not hasattr(obj, attr):
        return False
    try:
        setattr(obj, attr, value)
        return True
    except (TypeError, ValueError, AttributeError):
        try:                                  # enum given as int/float, e.g. resolution_scale
            setattr(obj, attr, str(int(value)))
            return True
        except Exception:
            return False


def _aim(obj, target) -> None:
    d = Vector(target) - obj.location
    if d.length < 1e-6:
        d = Vector((0.0, 0.0, -1.0))
    obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def _collection(scene, name: str):
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
    if coll.name not in [c.name for c in scene.collection.children]:
        scene.collection.children.link(coll)
    return coll


def _node(nt, idname: str, name: str, location=(0, 0)):
    n = nt.nodes.get(name)
    if n is None or n.bl_idname != idname:
        if n is not None:
            nt.nodes.remove(n)
        n = nt.nodes.new(idname)
        n.name = n.label = name
        n.location = location
    return n


# ----------------------------------------------------------------------------------- lights
def _configure_light(data, spec: dict) -> None:
    data.energy = float(spec["energy_w"])
    data.color = tuple(float(c) for c in spec["color"][:3])
    _set(data, "use_shadow", bool(spec.get("use_shadow", True)))
    _set(data, "volume_factor", float(spec.get("volume_factor", 1.0)))   # how much it lights the haze
    if spec.get("role") == "key" or str(spec.get("name", "")).endswith(".top"):
        # crisp, accurate contact shadows from the shadow-casting lights (hands on the desk, body pools)
        _set(data, "use_shadow_jitter", True)
        _set(data, "shadow_jitter_overblur", 4.0)
        _set(data, "shadow_maximum_resolution", 0.0008)
    t = spec["type"]
    if t == "AREA":
        data.shape = spec.get("shape") or "RECTANGLE"
        data.size = max(0.01, float(spec.get("size") or 0.5))
        _set(data, "size_y", max(0.01, float(spec.get("size_y") or spec.get("size") or 0.5)))
        _set(data, "spread", math.radians(min(180.0, max(1.0, float(spec.get("spread_deg") or 180.0)))))
    elif t in ("SPOT", "POINT"):
        data.shadow_soft_size = max(0.0, float(spec.get("shadow_soft_size") or 0.05))
        if t == "SPOT":
            data.spot_size = math.radians(min(180.0, max(1.0, float(spec.get("spot_size_deg") or 45.0))))
            data.spot_blend = min(1.0, max(0.0, float(spec.get("spot_blend") or 0.0)))
            _set(data, "show_cone", False)
    elif t == "SUN":
        _set(data, "angle", math.radians(max(0.05, float(spec.get("shadow_soft_size") or 1.0))))


def apply_lights(scene, plan: dict, *, collection_name: str = "Stage lights", root=None,
                 subject_objects: dict | None = None, frame: int | None = None, world: bool = True) -> dict:
    """Create or update every light of ``plan`` in ``collection_name``; returns ``{plan name: object}``.

    * Lights are matched by plan name (``obj["sf_light"]``); lights of the collection that the plan no
      longer has are kept at energy 0, so keyframed mood changes stay continuous.
    * ``frame``: also keyframe energy/colour/transform, the world strength and the view exposure at that
      frame (call once per cue sample with ``light_rig.mood_at`` plans, in increasing frame order).
    * ``subject_objects`` ``{subject_id: [objects]}``: ``plan["render"]["light_linking"]`` (a list of roles,
      default ``[]``: one rig lights characters and set together, per the stage pass order; ``true`` =
      ``["key", "fill", "rim", "kicker"]``) makes those per-subject lights light only that subject's
      objects (EEVEE light linking). Opt-in only.
    * ``world``: also build/update the HDRI world from ``plan["world"]``.
    """
    coll = _collection(scene, collection_name)
    existing = {o.get("sf_light", o.name): o for o in coll.objects if o.type == "LIGHT"}
    last_frame = coll.get("sf_last_frame")
    out = {}
    for spec in plan["lights"]:
        name = spec["name"]
        obj = existing.pop(name, None)
        if obj is not None and obj.data.type != spec["type"]:
            obj.data.type = spec["type"]
        created = obj is None
        if created:
            data = bpy.data.lights.new(f"SF {name}", spec["type"])
            obj = bpy.data.objects.new(f"SF {name}", data)
            coll.objects.link(obj)
            obj["sf_light"] = name
        _configure_light(obj.data, spec)
        if created and frame is not None and last_frame is not None and last_frame < frame:
            # a light that appears mid-sequence (e.g. a kicker fading in) is dark at the previous key
            e = obj.data.energy
            obj.data.energy = 0.0
            obj.data.keyframe_insert("energy", frame=last_frame)
            obj.data.energy = e
        obj["sf_role"] = spec["role"]
        obj["sf_subject"] = spec.get("subject") or ""
        obj.location = Vector(spec["location"])
        _aim(obj, spec["target"])
        if frame is not None:
            obj.data.keyframe_insert("energy", frame=frame)
            obj.data.keyframe_insert("color", frame=frame)
            obj.keyframe_insert("location", frame=frame)
            obj.keyframe_insert("rotation_euler", frame=frame)
        out[name] = obj
    for name, obj in existing.items():       # no longer in the plan: fade out, keep for animation
        obj.data.energy = 0.0
        if frame is not None:
            obj.data.keyframe_insert("energy", frame=frame)
    apply_flags(scene, plan.get("flags") or [], collection_name=f"{collection_name} flags")
    roles = plan.get("render", {}).get("light_linking", [])
    if roles is True:
        roles = ["key", "fill", "rim", "kicker"]
    _link_subject_lights(out, plan, subject_objects or {}, set(roles or ()))
    if world:
        apply_world(scene, plan["world"], root=root, frame=frame)
    if frame is not None:
        coll["sf_last_frame"] = int(frame)
        if "exposure" in plan.get("render", {}):         # mood cues also move the exposure
            scene.view_settings.exposure = float(plan["render"]["exposure"])
            scene.view_settings.keyframe_insert("exposure", frame=frame)
    return out


def _flag_material():
    mat = bpy.data.materials.get("SF flag black")
    if mat is None:
        mat = bpy.data.materials.new("SF flag black")
        mat.use_nodes = True
        bsdf = next((n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.004, 0.004, 0.004, 1.0)
            bsdf.inputs["Roughness"].default_value = 1.0
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.0
    return mat


def apply_flags(scene, flags: list, *, collection_name: str = "Stage lights flags") -> dict:
    """Negative fill: black cards (``plan["flags"]``: ``{name, location, target, size}``) that cut light
    but are never seen - invisible to the camera, reflections and refraction; they only block light
    (shadow rays). Idempotent by name."""
    if not flags:
        return {}
    coll = _collection(scene, collection_name)
    existing = {o.get("sf_flag", o.name): o for o in coll.objects}
    out = {}
    for f in flags:
        obj = existing.get(f["name"])
        if obj is None:
            mesh = bpy.data.meshes.new(f"SF flag {f['name']}")
            w, h = (float(v) for v in f.get("size", [0.8, 1.5]))
            mesh.from_pydata([(-w / 2, -h / 2, 0), (w / 2, -h / 2, 0), (w / 2, h / 2, 0), (-w / 2, h / 2, 0)], [],
                             [(0, 1, 2, 3)])
            mesh.materials.append(_flag_material())
            obj = bpy.data.objects.new(f"SF flag {f['name']}", mesh)
            coll.objects.link(obj)
            obj["sf_flag"] = f["name"]
            for attr in ("visible_camera", "visible_glossy", "visible_transmission", "visible_volume_scatter"):
                _set(obj, attr, False)
            _set(obj, "visible_shadow", True)
            _set(obj, "visible_diffuse", True)
        obj.location = Vector(f["location"])
        d = Vector(f["target"]) - obj.location
        if d.length > 1e-6:
            # the card faces the head (its local +Z toward the subject), long side vertical
            obj.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
        out[f["name"]] = obj
    return out


def _link_subject_lights(objs: dict, plan: dict, subject_objects: dict, roles: set) -> None:
    for spec in plan["lights"]:
        obj = objs[spec["name"]]
        if not hasattr(obj, "light_linking"):
            return
        sid = spec.get("subject")
        if not sid or spec["role"] not in roles or sid not in subject_objects:
            obj.light_linking.receiver_collection = None
            continue
        cname = f"SF light link {sid}"
        coll = bpy.data.collections.get(cname) or bpy.data.collections.new(cname)
        for o in subject_objects[sid]:
            if o.name not in coll.objects:
                coll.objects.link(o)
        obj.light_linking.receiver_collection = coll


def apply_world(scene, world_spec: dict, *, root=None, frame: int | None = None):
    """Low-strength HDRI (rotated, tinted) as the world; plain colour when the HDRI is missing."""
    root = Path(root) if root else ROOT
    world = scene.world if (scene.world and scene.world.name == WORLD_NAME) else bpy.data.worlds.get(WORLD_NAME)
    if world is None:
        world = bpy.data.worlds.new(WORLD_NAME)
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    out = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputWorld"), None) or \
        _node(nt, "ShaderNodeOutputWorld", "World Output", (600, 0))
    bg = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBackground"), None) or \
        _node(nt, "ShaderNodeBackground", "Background", (400, 0))
    tint = _node(nt, "ShaderNodeMix", "SF tint", (200, 0))
    tint.data_type = "RGBA"
    tint.blend_type = "MULTIPLY"
    tint.inputs[0].default_value = 1.0
    col = tuple(world_spec.get("color", [1, 1, 1])[:3]) + (1.0,)
    tint.inputs[7].default_value = col                       # B (RGBA)
    hdri = world_spec.get("hdri")
    path = (root / hdri) if hdri else None
    if path is not None and path.is_file():
        coord = _node(nt, "ShaderNodeTexCoord", "SF coord", (-600, 0))
        mapping = _node(nt, "ShaderNodeMapping", "SF mapping", (-400, 0))
        env = _node(nt, "ShaderNodeTexEnvironment", "SF hdri", (-200, 0))
        img = bpy.data.images.get(path.name)
        if img is None or Path(bpy.path.abspath(img.filepath)).resolve() != path.resolve():
            img = bpy.data.images.load(str(path), check_existing=True)
        env.image = img
        mapping.inputs["Rotation"].default_value[2] = math.radians(float(world_spec.get("rotation_deg", 0.0)))
        nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], tint.inputs[6])   # A (RGBA)
    else:
        tint.inputs[6].default_value = (0.05, 0.055, 0.065, 1.0)
    nt.links.new(tint.outputs[2], bg.inputs["Color"])        # Result (RGBA)
    bg.inputs["Strength"].default_value = float(world_spec.get("strength", 0.07))
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    if frame is not None:
        bg.inputs["Strength"].keyframe_insert("default_value", frame=frame)
    return world


# ----------------------------------------------------------------------------------- render settings
def _apply_haze(scene, haze: dict) -> None:
    world = scene.world or apply_world(scene, {"hdri": None, "strength": 0.05})
    world.use_nodes = True
    nt = world.node_tree
    out = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputWorld"), None)
    if out is None:
        return
    for link in list(out.inputs["Volume"].links):
        nt.links.remove(link)
    if not haze.get("enabled"):
        return
    vol = _node(nt, "ShaderNodeVolumeScatter", "SF haze", (400, -200))
    vol.inputs["Density"].default_value = float(haze.get("density", 0.004))
    vol.inputs["Anisotropy"].default_value = float(haze.get("anisotropy", 0.55))
    vol.inputs["Color"].default_value = tuple(haze.get("color", [1, 1, 1])[:3]) + (1.0,)
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])


def _apply_glare(scene, glare: dict) -> None:
    scene.use_nodes = True
    nt = scene.node_tree
    rl = next((n for n in nt.nodes if n.bl_idname == "CompositorNodeRLayers"), None) or \
        _node(nt, "CompositorNodeRLayers", "Render Layers", (-300, 0))
    comp = next((n for n in nt.nodes if n.bl_idname == "CompositorNodeComposite"), None) or \
        _node(nt, "CompositorNodeComposite", "Composite", (400, 0))
    for link in list(comp.inputs["Image"].links):
        nt.links.remove(link)
    if not glare.get("enabled", True):
        nt.links.new(rl.outputs["Image"], comp.inputs["Image"])
        return
    g = _node(nt, "CompositorNodeGlare", "SF glare", (100, 0))
    _set(g, "glare_type", str(glare.get("type", "BLOOM")).upper())
    _set(g, "quality", str(glare.get("quality", "MEDIUM")).upper())
    sockets = {"Threshold": "threshold", "Smoothness": "smoothness", "Strength": "strength",
               "Size": "size", "Saturation": "saturation"}
    for sock, key in sockets.items():
        if key in glare and sock in g.inputs:
            g.inputs[sock].default_value = float(glare[key])
    if "Threshold" not in g.inputs:            # pre-4.4 builds: properties instead of sockets
        _set(g, "threshold", float(glare.get("threshold", 1.0)))
        _set(g, "mix", float(glare.get("strength", 0.2)) * 2.0 - 1.0)
    nt.links.new(rl.outputs["Image"], g.inputs["Image"])
    nt.links.new(g.outputs["Image"], comp.inputs["Image"])
    viewer = next((n for n in nt.nodes if n.bl_idname == "CompositorNodeViewer"), None)
    if viewer is not None:
        nt.links.new(g.outputs["Image"], viewer.inputs["Image"])


def apply_render_settings(scene, render: dict, quality: str = "preview") -> dict:
    """Apply a plan's ``render`` block for ``quality`` (preview | final). Returns the flattened settings."""
    r = light_rig.render_settings(render, quality)
    scene.render.engine = r.get("engine", "BLENDER_EEVEE_NEXT")
    ee = scene.eevee
    _set(ee, "taa_render_samples", int(r["samples"]))
    _set(ee, "use_raytracing", bool(r.get("raytracing", True)))
    _set(ee, "ray_tracing_method", r.get("ray_tracing_method", "SCREEN"))
    rto = getattr(ee, "ray_tracing_options", None)
    _set(rto, "resolution_scale", str(int(r.get("resolution_scale", 2))))
    _set(rto, "trace_max_roughness", float(r.get("trace_max_roughness", 0.45)))
    _set(rto, "screen_trace_quality", float(r.get("screen_trace_quality", 0.25)))
    _set(rto, "screen_trace_thickness", float(r.get("screen_trace_thickness", 0.25)))
    _set(rto, "use_denoise", bool(r.get("denoise", True)))
    _set(ee, "use_fast_gi", bool(r.get("fast_gi", True)))
    _set(ee, "fast_gi_method", r.get("fast_gi_method", "GLOBAL_ILLUMINATION"))
    _set(ee, "fast_gi_distance", float(r.get("ao_distance", 0.8)))
    _set(ee, "gtao_distance", float(r.get("ao_distance", 0.8)))
    _set(ee, "gi_diffuse_bounces", int(r.get("gi_diffuse_bounces", 2)))
    _set(ee, "use_shadows", bool(r.get("shadows", True)))
    _set(ee, "shadow_ray_count", int(r.get("shadow_rays", 1)))
    _set(ee, "shadow_step_count", int(r.get("shadow_steps", 6)))
    _set(ee, "shadow_resolution_scale", float(r.get("shadow_resolution_scale", 1.0)))
    _set(ee, "light_threshold", float(r.get("light_threshold", 0.01)))
    _set(ee, "clamp_surface_indirect", float(r.get("clamp_surface_indirect", 10.0)))
    haze = r.get("haze", {})
    _set(ee, "use_volumetric_shadows", bool(haze.get("enabled")))
    _set(ee, "volumetric_samples", int(r.get("volumetric_samples", 32)))
    _set(ee, "volumetric_end", float(haze.get("end_m", 40.0)))
    _apply_haze(scene, haze)

    vs = scene.view_settings
    scene.display_settings.display_device = "sRGB"
    _set(vs, "view_transform", r.get("view_transform", "AgX"))
    if not _set(vs, "look", r.get("look", "None")):
        _set(vs, "look", "None")
    vs.exposure = float(r.get("exposure", 0.0))
    vs.gamma = float(r.get("gamma", 1.0))
    scene.render.filter_size = float(r.get("filter_size", 1.5))
    mb = r.get("motion_blur", {})
    scene.render.use_motion_blur = bool(mb.get("enabled"))
    _set(scene.render, "motion_blur_shutter", float(mb.get("shutter", 0.5)))
    # START keeps the shutter wholly inside [f, f + shutter] so motion blur never straddles a hard camera cut
    _set(scene.render, "motion_blur_position", str(mb.get("position", "START")))
    scene.render.film_transparent = bool(r.get("film_transparent", False))
    _apply_glare(scene, r.get("glare", {}))
    return r


# ----------------------------------------------------------------------------------- avatar materials
def _find_base_texture(mat):
    """(image node or None, base colour) of a glTF-imported material (unlit or principled)."""
    nt = mat.node_tree
    for n in nt.nodes:
        if n.bl_idname == "ShaderNodeEmission" and n.inputs["Color"].links:
            src = n.inputs["Color"].links[0].from_node
            if src.bl_idname == "ShaderNodeTexImage":
                return src, tuple(n.inputs["Color"].default_value)
        if n.bl_idname == "ShaderNodeBsdfPrincipled" and n.inputs["Base Color"].links:
            src = n.inputs["Base Color"].links[0].from_node
            if src.bl_idname == "ShaderNodeTexImage":
                return src, tuple(n.inputs["Base Color"].default_value)
    for n in nt.nodes:
        if n.bl_idname == "ShaderNodeEmission":
            return None, tuple(n.inputs["Color"].default_value)
        if n.bl_idname == "ShaderNodeBsdfPrincipled":
            return None, tuple(n.inputs["Base Color"].default_value)
    return None, (0.8, 0.8, 0.8, 1.0)


def _is_unlit(mat) -> bool:
    nt = mat.node_tree
    kinds = {n.bl_idname for n in nt.nodes}
    return "ShaderNodeEmission" in kinds and "ShaderNodeBsdfPrincipled" not in kinds and \
        "ShaderNodeBsdfDiffuse" not in kinds


def _uses_alpha(mat, tex) -> bool:
    if tex is None:
        return False
    return any(l.from_socket.name == "Alpha" for l in mat.node_tree.links if l.from_node == tex)


def prepare_avatar_materials(objects, shading: dict | None = None) -> list:
    """Make glTF/VRM avatar materials respond to stage lights. ``shading`` is
    ``plan["render"]["avatar_shading"]``: ``mode`` = ``soft_toon`` (MToon-like: Lambert light colour and
    intensity with a compressed range plus an ambient floor, no specular), ``principled`` (Principled BSDF,
    rough, low specular, small emission floor) or ``keep``. Only unlit (``KHR_materials_unlit``) materials
    are rebuilt unless ``force`` is set. Returns the materials changed. Idempotent."""
    s = dict(shading or {})
    mode = s.get("mode", "soft_toon")
    if mode == "keep":
        return []
    done, seen = [], set()
    for obj in objects:
        if obj.type != "MESH":
            continue
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or mat.name in seen or not mat.use_nodes:
                continue
            seen.add(mat.name)
            if mat.get("sf_avatar_shading") == mode:
                continue
            if not (_is_unlit(mat) or s.get("force")):
                continue
            _rebuild_avatar_material(mat, mode, s)
            mat["sf_avatar_shading"] = mode
            done.append(mat)
    return done


def _rebuild_avatar_material(mat, mode: str, s: dict) -> None:
    nt = mat.node_tree
    tex, base = _find_base_texture(mat)
    alpha = _uses_alpha(mat, tex)
    keep = {tex} | ({n for n in nt.nodes if n.bl_idname in ("ShaderNodeMapping", "ShaderNodeUVMap", "ShaderNodeTexCoord")}
                    if tex else set())
    for n in list(nt.nodes):
        if n not in keep:
            nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)
    L = nt.links.new

    def color_src():
        if tex is not None:
            return tex.outputs["Color"]
        rgb = nt.nodes.new("ShaderNodeRGB")
        rgb.outputs[0].default_value = base
        return rgb.outputs[0]

    floor = float(s.get("ambient_floor", 0.05))
    if mode == "principled":
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (300, 100)
        L(color_src(), bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = float(s.get("roughness", 0.6))
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = float(s.get("specular", 0.2))
        em = nt.nodes.new("ShaderNodeEmission")
        em.location = (300, -250)
        L(color_src(), em.inputs["Color"])
        em.inputs["Strength"].default_value = floor
        add = nt.nodes.new("ShaderNodeAddShader")
        add.location = (650, 0)
        L(bsdf.outputs["BSDF"], add.inputs[0])
        L(em.outputs["Emission"], add.inputs[1])
        surface = add.outputs[0]
    else:
        # soft toon: irr = ShaderToRGB(white Lambert); lum = BW(irr); hue = irr / lum
        # light = hue * lum^light_gamma   (compressed Lambert: keeps the light colour and the key/fill
        #                                    modelling but softens it the way MToon shading does)
        # colour = tex * light + tex * ambient_floor   (emission, so the result is exactly what we built)
        dif = nt.nodes.new("ShaderNodeBsdfDiffuse")
        dif.location = (-400, 300)
        dif.inputs["Color"].default_value = (1, 1, 1, 1)
        s2r = nt.nodes.new("ShaderNodeShaderToRGB")
        s2r.location = (-200, 300)
        L(dif.outputs["BSDF"], s2r.inputs["Shader"])
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        bw.location = (0, 380)
        L(s2r.outputs["Color"], bw.inputs["Color"])
        lum_safe = nt.nodes.new("ShaderNodeMath")
        lum_safe.operation = "MAXIMUM"
        lum_safe.inputs[1].default_value = 1e-4
        lum_safe.location = (150, 380)
        L(bw.outputs["Val"], lum_safe.inputs[0])
        hue = nt.nodes.new("ShaderNodeMix")
        hue.data_type = "RGBA"
        hue.blend_type = "DIVIDE"
        hue.inputs[0].default_value = 1.0
        hue.location = (300, 300)
        L(s2r.outputs["Color"], hue.inputs[6])
        L(lum_safe.outputs[0], hue.inputs[7])
        powr = nt.nodes.new("ShaderNodeMath")
        powr.operation = "POWER"
        powr.inputs[1].default_value = float(s.get("light_gamma", 0.8))
        powr.location = (300, 480)
        L(lum_safe.outputs[0], powr.inputs[0])
        boost = float(s.get("bright_gamma_boost", 0.0) or 0.0)
        if boost > 0:
            # bright albedo (a white-painted face) clips on the lit side and its shading flattens: its light
            # falls off more steeply (exponent light_gamma + boost * (albedo - threshold) / (1 - threshold)),
            # so the terminator and the cheek/nose planes read on it as they do on a mid-tone face
            thr = min(0.95, float(s.get("bright_threshold", 0.45)))
            tbw = nt.nodes.new("ShaderNodeRGBToBW")
            tbw.location = (-200, 600)
            L(color_src(), tbw.inputs["Color"])
            over = nt.nodes.new("ShaderNodeMath")
            over.operation = "SUBTRACT"
            over.use_clamp = True
            over.inputs[1].default_value = thr
            over.location = (0, 600)
            L(tbw.outputs["Val"], over.inputs[0])
            expo = nt.nodes.new("ShaderNodeMath")
            expo.operation = "MULTIPLY_ADD"
            expo.inputs[1].default_value = boost / (1.0 - thr)
            expo.inputs[2].default_value = float(s.get("light_gamma", 0.8))
            expo.location = (150, 600)
            L(over.outputs[0], expo.inputs[0])
            L(expo.outputs[0], powr.inputs[1])
        light = nt.nodes.new("ShaderNodeMix")
        light.data_type = "RGBA"
        light.blend_type = "MULTIPLY"
        light.inputs[0].default_value = 1.0
        light.location = (750, 350)
        L(hue.outputs[2], light.inputs[6])
        L(powr.outputs[0], light.inputs[7])
        lit = nt.nodes.new("ShaderNodeMix")
        lit.data_type = "RGBA"
        lit.blend_type = "MULTIPLY"
        lit.inputs[0].default_value = 1.0
        lit.location = (900, 250)
        L(color_src(), lit.inputs[6])
        L(light.outputs[2], lit.inputs[7])
        amb = nt.nodes.new("ShaderNodeMix")
        amb.data_type = "RGBA"
        amb.blend_type = "ADD"
        amb.inputs[0].default_value = floor
        amb.location = (1050, 250)
        L(lit.outputs[2], amb.inputs[6])
        L(color_src(), amb.inputs[7])
        em = nt.nodes.new("ShaderNodeEmission")
        em.location = (1200, 250)
        L(amb.outputs[2], em.inputs["Color"])
        em.inputs["Strength"].default_value = 1.0
        surface = em.outputs["Emission"]
        # grazing layer: a black-based Principled with sheen + low specular so rim/kicker lights
        # catch silhouettes (MToon's rim term, but driven by the real back lights)
        sheen_w, spec = float(s.get("sheen", 0.0)), float(s.get("specular", 0.0))
        if sheen_w > 0 or spec > 0:
            gl = nt.nodes.new("ShaderNodeBsdfPrincipled")
            gl.location = (1200, -100)
            gl.inputs["Base Color"].default_value = (0, 0, 0, 1)
            gl.inputs["Roughness"].default_value = float(s.get("roughness", 0.5))
            if "Specular IOR Level" in gl.inputs:
                gl.inputs["Specular IOR Level"].default_value = spec
            if "Sheen Weight" in gl.inputs and sheen_w > 0:
                gl.inputs["Sheen Weight"].default_value = sheen_w
                gl.inputs["Sheen Roughness"].default_value = float(s.get("sheen_roughness", 0.35))
                L(color_src(), gl.inputs["Sheen Tint"])
            add = nt.nodes.new("ShaderNodeAddShader")
            add.location = (1400, 150)
            L(surface, add.inputs[0])
            L(gl.outputs["BSDF"], add.inputs[1])
            surface = add.outputs[0]
        out.location = (1600, 250)
    if alpha:
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.location = (out.location[0] - 200, out.location[1])
        L(tex.outputs["Alpha"], mix.inputs[0])
        L(tr.outputs["BSDF"], mix.inputs[1])
        L(surface, mix.inputs[2])
        surface = mix.outputs[0]
    L(surface, out.inputs["Surface"])
    _set(mat, "surface_render_method", "DITHERED")
