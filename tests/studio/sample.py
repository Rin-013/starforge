"""Builds the sample project: the committed text files of ``project/`` plus the binary files, made here from numbers
(speech-like tones, tiny VRM files, a logo, a font, a clip), so the repository holds no media."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import struct
import wave
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parent / "project"
RATE = 16000
BONES = ("hips", "spine", "chest", "upperChest", "neck", "head",
         *(f"{s}{b}" for s in ("left", "right") for b in ("Shoulder", "UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot", "Toes")),
         *(f"{s}{f}{p}" for s in ("left", "right") for f in ("Thumb", "Index", "Middle", "Ring", "Little")
           for p in ("Proximal", "Intermediate", "Distal")))
MOUTH = ("a", "i", "u", "e", "o", "blink")
FACE = MOUTH + ("joy", "angry", "sorrow", "fun", "blink_l", "blink_r")
VRM1 = {"a": "aa", "i": "ih", "u": "ou", "e": "ee", "o": "oh", "joy": "happy", "sorrow": "sad", "fun": "relaxed",
        "blink_l": "blinkLeft", "blink_r": "blinkRight"}


def vrm_bytes(title: str, shapes: tuple[str, ...], *, spring: bool = False, version: int = 0) -> bytes:
    """A GLB with only its JSON chunk: the humanoid bones, one face mesh and one morph target per expression."""
    nodes = [{"name": b} for b in BONES] + [{"name": "Face", "mesh": 0}]
    doc = {"asset": {"version": "2.0", "generator": "starforge tests"}, "nodes": nodes,
           "meshes": [{"name": "Face", "primitives": [{"attributes": {}, "targets": [{} for _ in shapes]}]}]}
    if version == 0:
        doc["extensions"] = {"VRM": {
            "meta": {"title": title, "author": "Starforge tests", "allowedUserName": "Everyone", "commercialUssageName": "Allow",
                     "licenseName": "CC0"},
            "humanoid": {"humanBones": [{"bone": b, "node": i} for i, b in enumerate(BONES)]},
            "firstPerson": {"lookAtTypeName": "Bone"},
            "blendShapeMaster": {"blendShapeGroups": [
                {"name": s, "presetName": s, "binds": [{"mesh": 0, "index": i, "weight": 100}]} for i, s in enumerate(shapes)]},
            "secondaryAnimation": {"boneGroups": [{"comment": "hair", "bones": [BONES.index("head")]}] if spring else []}}}
    else:
        rename = {f"{s}Thumb{a}": f"{s}Thumb{b}" for s in ("left", "right") for a, b in (("Proximal", "Metacarpal"), ("Intermediate", "Proximal"))}
        doc["extensions"] = {"VRMC_vrm": {
            "specVersion": "1.0",
            "meta": {"name": title, "authors": ["Starforge tests"], "commercialUsage": "corporation", "avatarPermission": "everyone",
                     "licenseUrl": "https://creativecommons.org/publicdomain/zero/1.0/"},
            "humanoid": {"humanBones": {rename.get(b, b): {"node": i} for i, b in enumerate(BONES)}},
            "lookAt": {"type": "bone"},
            "expressions": {"preset": {VRM1.get(s, s): {"morphTargetBinds": [{"node": len(BONES), "index": i, "weight": 1.0}]}
                                       for i, s in enumerate(shapes)}}}}
    js = json.dumps(doc).encode("utf-8")
    js += b" " * (-len(js) % 4)
    return struct.pack("<4sIIII", b"glTF", 2, 20 + len(js), len(js), 0x4E4F534A) + js


def write_vrm(path: Path, raw: bytes, version: str) -> None:
    """The VRM and the sidecar the conformance check would write beside it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    path.with_suffix(".capabilities.json").write_text(json.dumps(
        {"schema": "starforge.avatar/1", "vrm_sha256": hashlib.sha256(raw).hexdigest(), "vrm_version": version, "licence": "CC0",
         "commercial_ok": True, "status": "approved", "provenance": {"note": "made by the tests"}}), encoding="utf-8")


def speech(seconds: float, seed: int = 0) -> np.ndarray:
    """Vowel-like syllables with short pauses: a buzz at speaking pitch through three moving formants."""
    n = int(round(seconds * RATE))
    t = np.arange(n) / RATE
    out = np.zeros(n)
    vowels = ((730, 1090, 2440), (270, 2290, 3010), (300, 870, 2240), (530, 1840, 2480), (570, 840, 2410))
    rng = np.random.default_rng(seed)
    end = 0.05
    for k in range(int(seconds * 8)):
        a = end + (0.32 if k % 5 == 4 else 0.02)      # uneven syllables, a breath after every fifth
        b = end = a + rng.uniform(0.12, 0.34)
        if b > seconds - 0.05:
            break
        inside = (t >= a) & (t < b)
        x = t[inside]
        pitch = 118 + 9 * math.sin(k + seed)
        voice = sum(np.sin(2 * np.pi * pitch * h * x) * sum(math.exp(-((pitch * h - f) / 130) ** 2) / (1 + i) for i, f in
                                                            enumerate(vowels[(k * 2 + seed) % 5])) for h in range(1, 28))
        out[inside] = voice * np.sin(np.pi * (x - a) / (b - a)) ** 0.5
    return (out / (np.abs(out).max() or 1.0) * 0.5).astype(np.float32)


def write_wav(path: Path, samples: np.ndarray, rate: int = RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((samples * 32767).astype("<i2").tobytes())


def build(root: Path) -> None:
    shutil.copytree(SOURCE, root)
    vrm = root / "shared_assets" / "avatars"
    for name, shapes, spring in (("ada_body", MOUTH, False), ("bo_body", MOUTH, False), ("cy_body", FACE, True), ("spare_body", MOUTH, False)):
        write_vrm(vrm / "vrm" / f"{name}.vrm", vrm_bytes(name, shapes, spring=spring), "0.x")
    write_vrm(vrm / "vrm_v2" / "cy_body_vrm1_roundtrip.vrm", vrm_bytes("cy_body", FACE, version=1), "1.0")
    write_wav(root / "fixtures" / "lipsync_speech.wav",
              speech(json.loads((root / "fixtures" / "lipsync_speech.json").read_text(encoding="utf-8"))["duration"]))
    timeline = json.loads((root / "fixtures" / "timeline_v3.json").read_text(encoding="utf-8"))
    for i, line in enumerate(timeline["lines"][:6]):   # the lines whose recorded takes the tests reuse
        write_wav(root / line["audio_path"], speech(line["duration"], i))
    shutil.copyfile(root / "fixtures/timeline_v3.json", (root / timeline["mix"]).with_name("timeline.json"))   # as the TTS build does
    beat = speech(10.0)[::8]
    write_wav(root / timeline["mix"], np.resize(beat, int(timeline["duration"] * RATE / 8)), RATE // 8)
    from PIL import Image, ImageDraw, ImageFont
    logo = Image.new("RGBA", (256, 192), (0, 0, 0, 0))
    ImageDraw.Draw(logo).polygon([(16, 16), (240, 16), (240, 110), (128, 180), (16, 110)], fill=(197, 165, 106, 255))
    (root / "shows/demo_sports/branding").mkdir(parents=True)
    logo.save(root / "shows/demo_sports/branding/logo.png")
    (root / "tools/fonts").mkdir(parents=True)
    (root / "tools/fonts/demo.ttf").write_bytes(ImageFont.load_default(20).font_bytes)
    program = root / "shows/demo_sports/segments/replay_demo/program.json"
    program.parent.mkdir(parents=True)
    shutil.copyfile(root / "fixtures/replay_program.json", program)
    from starforge.project import ENGINE
    from starforge.replay.fixtures import make_clip
    (root / "stage").mkdir()
    shutil.copyfile(ENGINE / "stage/sets/example_talk_show.json", root / "stage/example_talk_show.json")
    clip = root / "shows/demo_sports/clips/incoming/demo/clip.mp4"
    clip.parent.mkdir(parents=True)
    make_clip(clip, frames=540, fps=30, size=(64, 36))
