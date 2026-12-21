"""Theme-driven broadcast graphics (show-agnostic; the show passes its theme).

``Graphics`` is imported lazily, so the pure ``face_safe`` module (numpy only) imports without PIL, e.g. inside
the stage renderer's Blender Python.
"""


def __getattr__(name):
    if name == "Graphics":
        from .graphics import Graphics
        return Graphics
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
