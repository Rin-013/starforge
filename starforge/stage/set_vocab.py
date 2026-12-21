"""The words a stage set is written in: module types, their parameters, materials and top-level keys."""
from __future__ import annotations

from typing import Any

SCHEMA = "starforge.stage_set/1"
SOURCE = "starforge.stage.set_spec"
MIN_MARK_SPACING = 0.55          # metres between standing marks (shoulder width plus margin)
SEATS = ("stand", "stool", "desk")
FONTS = ("builtin", "sans", "sans_bold", "sans_black", "sans_bold_italic", "condensed", "serif", "mono")
SCREEN_TYPES = ("monitor", "led_wall", "window", "logo_plane")
PRACTICAL_TYPES = ("pendant", "light_panel", "led_strip")
SCREEN_CONTENT = ("brand", "grille", "data", "gradient", "black", "image")
FITS = ("cover", "contain", "stretch")


# ------------------------------------------------------------------------------------- parameters
class P:
    """One module parameter: default, kind and a one-line description (exported to the JSON schema)."""

    __slots__ = ("default", "kind", "doc", "choices")

    def __init__(self, default: Any, kind: str, doc: str, choices: tuple = ()):
        self.default, self.kind, self.doc, self.choices = default, kind, doc, tuple(choices)


def _col(r, g, b):
    return [r, g, b]


SCREEN_PARAMS = {
    "content": P("gradient", "enum", "Procedural content when no image is shown.", SCREEN_CONTENT),
    "colors": P([_col(.01, .03, .08), _col(0, .3, .42)], "colors", "Content palette (2+ colours)."),
    "image": P(None, "path", "Project-relative image shown on the screen (swappable at render time)."),
    "fit": P("cover", "enum", "How the image fills the screen.", FITS),
    "image_crop": P([0.0, 0.0, 1.0, 1.0], "list", "Image region shown, [left, top, right, bottom] fractions of the "
                                                  "image (e.g. drop a tagline that would sit behind a presenter)."),
    "image_offset": P([0.0, 0.0], "vec2", "Shift of the shown image on the screen, [right, up] in fractions of "
                                          "the screen (e.g. lift a logo's date line above the presenters' heads)."),
    "content_center": P([0.5, 0.5], "vec2", "Centre (u, v from the bottom-left) of centred procedural content "
                                            "(grille), so a graphic can sit off a presenter's head."),
    "content_scale": P(1.0, "num", "Size multiplier of centred procedural content (grille)."),
    "brightness": P(1.2, "num", "Emission multiplier of the screen content."),
}

MODULE_TYPES: dict[str, dict] = {
    "floor": {
        "doc": "Studio floor slab; origin at its centre, top surface at the module z.",
        "parts": {"surface": "epoxy_floor", "inlay": "polished_metal"},
        "params": {
            "size": P([24.0, 20.0], "vec2", "Width (X) and depth (Y) in metres."),
            "thickness": P(0.1, "num", "Slab thickness below the top surface."),
            "inlays": P([], "list", "Floor graphics: {shape: ring|disc|rect|line, center:[x,y], radius, width, "
                                     "size:[w,d], angle_deg, material}."),
        }},
    "cyclorama": {
        "doc": "Curved wall with a floor cove; origin at the arc centre on the floor, wall at -Y.",
        "parts": {"surface": "painted_wall", "rib": "painted_wall"},
        "params": {
            "radius": P(7.0, "num", "Arc radius."), "arc_deg": P(140.0, "num", "Arc span, centred on -Y."),
            "height": P(5.0, "num", "Wall height."), "cove_radius": P(0.5, "num", "Floor cove radius (0 = none)."),
            "thickness": P(0.1, "num", "Wall thickness."),
            "ribs": P(0, "int", "Vertical ribs on the inner face (0 = none)."),
            "rib_width": P(0.12, "num", "Rib width."), "rib_depth": P(0.08, "num", "Rib depth."),
            "segments": P(64, "int", "Arc segments."),
        }},
    "back_wall": {
        "doc": "Layered wall of raised, bevelled panels; origin bottom centre, face toward +Y. The 'wall' "
               "part shows in the gaps (make it emissive for light lines).",
        "parts": {"wall": "painted_wall", "panel": "painted_wall"},
        "params": {
            "size": P([8.0, 4.0], "vec2", "Width and height."), "thickness": P(0.15, "num", "Base thickness."),
            "panels": P([4, 2], "vec2", "Panel columns and rows."), "panel_gap": P(0.03, "num", "Gap between panels."),
            "panel_depth": P(0.05, "num", "How far panels stand off the base."),
            "panel_bevel": P(0.012, "num", "Panel edge bevel."),
            "curve_radius": P(0.0, "num", "Plan curvature radius (0 = flat; positive = ends come toward +Y)."),
        }},
    "led_wall": {
        "doc": "LED video wall; origin at the bottom centre of the screen surface, screen faces +Y.",
        "parts": {"frame": "brushed_metal"},
        "params": {
            "size": P([6.0, 2.5], "vec2", "Screen width and height."),
            "curve_radius": P(0.0, "num", "Plan curvature radius (0 = flat; positive = ends come toward +Y)."),
            "bezel": P(0.05, "num", "Frame border."), "depth": P(0.15, "num", "Cabinet depth."),
            "pixel_pitch_mm": P(6.0, "num", "LED pixel pitch for the subtle pixel grid."),
            "cabinet_mm": P(500.0, "num", "LED cabinet size (faint seams)."),
            "to_floor": P(False, "bool", "Add a plinth from the screen bottom to the floor."),
            "segments": P(48, "int", "Segments when curved."),
            **{k: P(v.default if k != "content" else "brand", v.kind, v.doc, v.choices) for k, v in SCREEN_PARAMS.items()},
        }},
    "monitor": {
        "doc": "Flat display; origin at the screen centre, screen faces +Y.",
        "parts": {"housing": "plastic", "mount": "brushed_metal"},
        "params": {
            "size": P([1.6, 0.9], "vec2", "Screen width and height."), "bezel": P(0.025, "num", "Bezel width."),
            "depth": P(0.06, "num", "Housing depth."),
            "mount": P("none", "enum", "Support: wall bracket, floor stand, ceiling drop or none.",
                       ("none", "wall", "floor", "ceiling")),
            "mount_length": P(1.0, "num", "Ceiling drop length (floor stands reach the floor)."),
            **SCREEN_PARAMS,
        }},
    "desk": {
        "doc": "Anchor desk; origin at the middle of the desk on the floor, presenters stand at local -Y, "
               "front (camera side) at +Y.",
        "parts": {"top": "acrylic", "front": "painted_wall", "kick": "plastic", "band": "emissive",
                  "trim": "polished_metal"},
        "params": {
            "shape": P("curved", "enum", "Plan shape.", ("curved", "straight")),
            "width": P(4.0, "num", "Width of a straight desk."),
            "radius": P(3.6, "num", "Centre-line radius of a curved desk; positive = ends toward the camera."),
            "arc_deg": P(70.0, "num", "Arc span of a curved desk."),
            "depth": P(0.7, "num", "Front-to-back depth."), "height": P(1.05, "num", "Top surface height."),
            "top_thickness": P(0.05, "num", "Desktop thickness."), "overhang": P(0.05, "num", "Top overhang."),
            "kick_height": P(0.12, "num", "Recessed base height."), "kick_inset": P(0.1, "num", "Base recess."),
            "band_height": P(0.025, "num", "Emissive band height under the top (0 = none)."),
            "fascia_panels": P(5, "int", "Vertical front panels (reveals between them)."),
            "logo": P(None, "path", "Project-relative image on the front centre."),
            "logo_size": P([0.9, 0.5], "vec2", "Logo plate width and height."),
            "segments": P(48, "int", "Segments when curved."),
        }},
    "riser": {
        "doc": "Low platform; origin bottom centre, the top is at module z + height.",
        "parts": {"surface": "epoxy_floor", "side": "brushed_metal", "edge": "emissive"},
        "params": {
            "shape": P("rect", "enum", "Plan shape.", ("rect", "round")),
            "size": P([4.0, 2.0], "vec2", "Rect width and depth."), "radius": P(2.0, "num", "Round radius."),
            "height": P(0.15, "num", "Platform height."), "edge_light": P(True, "bool", "Emissive edge strip."),
        }},
    "truss": {
        "doc": "Box truss along local X; origin at its centre.",
        "parts": {"metal": "brushed_metal"},
        "params": {
            "length": P(8.0, "num", "Length along X."), "section": P(0.3, "num", "Square section size."),
            "segment": P(0.5, "num", "Lacing segment length."), "chord_radius": P(0.024, "num", "Chord tube radius."),
            "lace_radius": P(0.01, "num", "Diagonal tube radius."),
        }},
    "column": {
        "doc": "Architectural column with base and cap; origin bottom centre.",
        "parts": {"body": "painted_wall", "trim": "brushed_metal", "strip": "emissive"},
        "params": {
            "shape": P("square", "enum", "Section.", ("square", "round")),
            "size": P([0.5, 0.5], "vec2", "Square section."), "radius": P(0.25, "num", "Round radius."),
            "height": P(4.0, "num", "Height."), "base_height": P(0.08, "num", "Base trim height."),
            "cap_height": P(0.08, "num", "Cap trim height."), "strip": P(False, "bool", "Vertical LED strip on the +Y face."),
            "strip_width": P(0.03, "num", "LED strip width."),
        }},
    "light_panel": {
        "doc": "Visible soft LED panel fixture; origin at its centre, light faces +Y (rotate to aim).",
        "parts": {"housing": "plastic"},
        "params": {
            "size": P([1.2, 0.6], "vec2", "Width and height."), "depth": P(0.06, "num", "Housing depth."),
            "strength": P(6.0, "num", "Emission strength of the diffuser."),
            "color": P({"kelvin": 4300}, "color", "Diffuser colour."), "yoke": P(True, "bool", "Add a hanging yoke."),
        }},
    "pendant": {
        "doc": "Hanging pendant lamp; origin at the ceiling attach point, hangs down by 'drop'.",
        "parts": {"shade": "polished_metal", "cord": "rubber"},
        "params": {
            "drop": P(1.2, "num", "Cord length."), "shade": P("cone", "enum", "Shade shape.", ("cone", "dome", "cylinder")),
            "shade_size": P(0.35, "num", "Shade diameter."), "strength": P(15.0, "num", "Bulb emission strength."),
            "color": P({"kelvin": 2700}, "color", "Bulb colour."),
        }},
    "led_strip": {
        "doc": "Emissive LED strip in an aluminium channel; origin at its start, runs along local X "
               "(or through local 'points').",
        "parts": {"channel": "brushed_metal"},
        "params": {
            "length": P(2.0, "num", "Length along local X."), "width": P(0.03, "num", "Strip width."),
            "depth": P(0.012, "num", "Channel depth."), "points": P(None, "points", "Local polyline [[x,y,z],...]."),
            "strength": P(8.0, "num", "Emission strength."), "color": P(_col(0, .8, .9), "color", "Strip colour."),
            "channel": P(True, "bool", "Add the channel housing."),
            "facing": P("y", "enum", "Which local axis the lit face points along.", ("y", "z", "-z", "-y")),
        }},
    "signage": {
        "doc": "Extruded, bevelled 3D text; origin at the text centre, letters face +Y.",
        "parts": {"letters": "polished_metal"},
        "params": {
            "text": P("SIGN", "str", "Text (\\n for new lines)."), "font": P("sans_bold", "enum", "Font family.", FONTS),
            "size": P(0.5, "num", "Font size (about cap height x 1.4)."), "extrude": P(0.04, "num", "Letter depth."),
            "bevel": P(0.006, "num", "Edge bevel."), "align": P("center", "enum", "Alignment.", ("center", "left", "right")),
            "spacing": P(1.0, "num", "Letter spacing factor."), "italic_deg": P(0.0, "num", "Shear (fake italic)."),
            "backlight": P(0.0, "num", "Halo glow strength behind the letters (0 = none)."),
            "backlight_color": P(_col(1, .6, .2), "color", "Halo colour."),
            "face_glow": P(0.0, "num", "Emission of the letters themselves (0 = none)."),
        }},
    "logo_plane": {
        "doc": "Image plate (logo, poster); origin at its centre, faces +Y.",
        "parts": {"frame": "brushed_metal", "backing": "painted_wall"},
        "params": {
            "image": P(None, "path", "Project-relative image (required)."),
            "size": P([1.0, 0.0], "vec2", "Width and height (height 0 = from the image aspect)."),
            "strength": P(1.0, "num", "Emission strength (0 = lit like paper)."),
            "frame": P(0.0, "num", "Frame border width (0 = none)."), "backing": P(False, "bool", "Add a backing box."),
            "fit": P("stretch", "enum", "Image fit.", FITS),
        }},
    "window": {
        "doc": "Window with mullions and a procedural night skyline; origin at its centre, faces +Y.",
        "parts": {"frame": "brushed_metal"},
        "params": {
            "size": P([4.0, 2.5], "vec2", "Width and height."), "mullions": P([4, 2], "vec2", "Columns and rows."),
            "frame": P(0.06, "num", "Frame width."), "depth": P(0.12, "num", "Frame depth."),
            "city": P(True, "bool", "Procedural skyline behind the glass."), "seed": P(7, "int", "Skyline seed."),
            "colors": P([_col(.005, .01, .03), _col(.05, .08, .16)], "colors", "Sky top and horizon colours."),
            "brightness": P(1.0, "num", "Sky emission multiplier."),
        }},
    "plant": {
        "doc": "Potted plant (simple procedural); origin bottom centre.",
        "parts": {"pot": "plastic", "leaf": "leaf", "soil": "rubber"},
        "params": {
            "style": P("snake", "enum", "Leaf style.", ("snake", "leafy", "grass")),
            "height": P(1.2, "num", "Overall height."), "pot_radius": P(0.2, "num", "Pot radius."),
            "pot_height": P(0.4, "num", "Pot height."), "leaves": P(14, "int", "Leaf count."), "seed": P(1, "int", "Seed."),
        }},
    "set_dressing": {
        "doc": "Simple procedural dressing (shelf with items, desk fan, wall fan, crate, pedestal, trophy, "
               "speaker, turntable, dial: a rotary control box whose knob points at one of 'labels' by "
               "'setting'); origin bottom centre (wall_fan: the fan centre, mounted on a wall behind it).",
        "parts": {"body": "wood", "metal": "brushed_metal", "accent": "polished_metal", "blade": "plastic",
                  "glow": "emissive"},
        "params": {
            "kind": P("shelf", "enum", "What to build.",
                      ("shelf", "fan", "wall_fan", "crate", "pedestal", "trophy", "speaker", "turntable", "dial")),
            "size": P([1.2, 0.35, 2.0], "vec3", "Bounding width, depth, height."),
            "shelves": P(4, "int", "Shelf count (shelf)."),
            "items": P("mixed", "enum", "Shelf items.", ("fan", "boxes", "trophies", "mixed", "none")),
            "fan_size": P(0.3, "num", "Desk-fan height for fan items."), "seed": P(3, "int", "Seed."),
            "spin_deg": P(0.0, "num", "Blade rotation in degrees (fan kinds)."),
            "labels": P(["OFF", "1", "2", "3"], "list", "Dial positions, left to right over the top (dial)."),
            "setting": P(0, "int", "Index into labels the dial knob points at (dial)."),
        }},
    "stool": {
        "doc": "Bar stool; origin bottom centre.",
        "parts": {"seat": "fabric", "metal": "polished_metal"},
        "params": {
            "seat_height": P(0.76, "num", "Seat height."), "seat_radius": P(0.2, "num", "Seat radius."),
            "base_radius": P(0.26, "num", "Base radius."), "back": P(False, "bool", "Add a backrest."),
        }},
    "bench": {
        "doc": "Demonstration bench (standing height); origin at the middle on the floor, presenters at -Y.",
        "parts": {"top": "wood", "frame": "brushed_metal", "front": "painted_wall", "band": "emissive"},
        "params": {
            "width": P(4.0, "num", "Width."), "depth": P(0.7, "num", "Depth."), "height": P(0.96, "num", "Top height."),
            "top_thickness": P(0.05, "num", "Top thickness."), "shelf": P(True, "bool", "Lower shelf."),
            "front_panel": P(True, "bool", "Closed front (camera side)."), "band": P(True, "bool", "Emissive band."),
            "label": P("", "str", "Text on the front band."), "label_size": P(0.07, "num", "Label size."),
            "label_font": P("sans_bold", "enum", "Label font.", FONTS),
        }},
}
TYPE_ALIASES = {"skyline": ("window", {"city": True}), "chair": ("stool", {"back": True})}
COMMON_KEYS = {
    "type": "Module type.", "id": "Unique module id.", "position": "[x,y,z] of the module origin (world).",
    "rotation_deg": "XYZ Euler degrees, or a number = yaw about Z.", "material": "Material of the main part.",
    "materials": "{part: material} overrides.", "visible": "false skips the module.", "tags": "Free labels.",
    "notes": "Free text.", "params": "Type parameters (may also be given at the top level of the module).",
}
_ALL_TYPES = sorted(list(MODULE_TYPES) + list(TYPE_ALIASES))

# ------------------------------------------------------------------------------------- materials
MATERIAL_PRESETS: dict[str, dict] = {
    "epoxy_floor": {"color": _col(.02, .028, .045), "roughness": .16, "roughness_variation": .12, "scale": 1.0,
                    "bump": .015, "tile": 0.0},
    "painted_wall": {"color": _col(.03, .05, .08), "roughness": .62, "variation": .08, "scale": 1.0, "bump": .01},
    "brushed_metal": {"color": _col(.55, .56, .58), "roughness": .32, "metallic": 1.0, "scale": 1.0},
    "polished_metal": {"color": _col(.8, .8, .82), "roughness": .1, "metallic": 1.0},
    "acrylic": {"color": _col(.9, .9, .92), "roughness": .05, "coat": 1.0, "alpha": 1.0},
    "plastic": {"color": _col(.02, .02, .025), "roughness": .35},
    "rubber": {"color": _col(.01, .01, .01), "roughness": .85},
    "wood": {"color": _col(.22, .11, .05), "color2": _col(.12, .055, .025), "roughness": .42, "scale": 1.0},
    "fabric": {"color": _col(.08, .08, .1), "roughness": .95, "sheen": .6},
    "concrete": {"color": _col(.12, .12, .12), "roughness": .8, "variation": .2, "scale": 1.0},
    "leaf": {"color": _col(.04, .16, .04), "roughness": .5, "variation": .3},
    "glass": {"color": _col(.9, .95, 1.0), "roughness": .02, "alpha": .15},
    "emissive": {"color": _col(1, 1, 1), "strength": 5.0},
    "led_wall": {"pixel_pitch_mm": 6.0, "cabinet_mm": 500.0, "grid": .35},
    "screen": {"glass_roughness": .06},
}
COMMON_MATERIAL_KEYS = ("preset", "notes")

# ------------------------------------------------------------------------------------ top level
TOP_KEYS = {
    "schema": "Always 'starforge.stage_set/1'.",
    "id": "Set id (used for the Blender collection).",
    "title": "Human title.",
    "description": "What the set is for.",
    "modules": "Typed parametric building blocks.",
    "marks": "{name: {position:[x,y,z], facing_deg, seat: stand|stool|desk}}; dict order = left to right.",
    "screens": "{name: {module: <id of a monitor/led_wall/window/logo_plane>, primary?, image?, fit?, content?, "
               "brightness?}}.",
    "practicals": "Module ids that are practical light sources (default: every pendant/light_panel/led_strip).",
    "camera_zone": "{min:[x,y,z], max:[x,y,z]} where cameras may stand.",
    "camera_main": "[x,y,z] of the main (centre) camera position.",
    "lighting_preset": "Default light preset name.",
    "materials": "{name: {preset, ...overrides}} named materials modules refer to.",
    "anchors": "{name: {position:[x,y,z], surface?: module id}} prop/demo anchors.",
    "look_targets": "{name: [x,y,z]} extra gaze/camera targets.",
    "notes": "Free text.",
}
DEFAULT_ZONE = {"min": [-6.0, 1.0, 0.3], "max": [6.0, 10.0, 3.5]}
