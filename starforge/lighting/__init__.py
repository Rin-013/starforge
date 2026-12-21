"""2.5D physically based lighting for motion graphics (Principled BRDF + Kelvin studio rigs)."""
from .lit import (  # noqa: F401
    Material,
    METAL_GOLD,
    SATIN_NAVY,
    MATTE_WHITE,
    LightSet,
    height_from_alpha,
    normals_from_height,
    shade,
    light_sprite,
    tonemap,
    soft_clip,
    shine_band,
    apply_shine,
    bloom,
)
