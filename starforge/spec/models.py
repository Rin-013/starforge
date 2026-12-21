"""Pydantic v2 models for the documents an agent reads and writes.

* :class:`Scene`        ``starforge.scene/1``   one scene/segment: cast, lines, markers, performance tracks
* :class:`Issue`        ``starforge.issue/1``   one machine-readable validation problem (+ JSON Patch fix)
* :class:`Visemes`      ``starforge.visemes/1`` per-line lip-sync channels (interface I6)
* :class:`AvatarSidecar` ``starforge.avatar/1`` ``<stem>.capabilities.json`` beside a VRM (interface I5)

Rules for these models (they ARE the tool docs an LLM reads, via the exported JSON Schemas):
every field has a description; unknown keys are rejected (``extra="forbid"``) so typos surface as
``E_SCHEMA_UNKNOWN_FIELD`` with a did-you-mean; legacy fields that have no first-class home ride in
``x_legacy`` passthrough bags so imports from older formats round-trip losslessly. Nothing here
names a show or presenter: those exist only as registry data.
"""
from __future__ import annotations

import math
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import (AfterValidator, BaseModel, ConfigDict, Discriminator, Field, PlainValidator, StrictInt,
                      StrictStr, Tag, WithJsonSchema, model_validator)
from pydantic_core import PydanticCustomError

from . import timeref as _tr

SCENE_SCHEMA = "starforge.scene/1"
ISSUE_SCHEMA = "starforge.issue/1"
VISEMES_SCHEMA = "starforge.visemes/1"
AVATAR_SCHEMA = "starforge.avatar/1"

# --------------------------------------------------------------------------------------------
# shared field types
# --------------------------------------------------------------------------------------------
ID_PATTERN = "^" + _tr.ID_PATTERN + "$"
SCENE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$"
ACTOR_GROUPS = ("*listeners", "*all", "*speaker")


def _check_id(kind: str):
    def check(v: str) -> str:
        if not _tr.ID_RE.match(v):
            raise PydanticCustomError(
                "id_format", "{kind} id '{got}' must match {pattern}: letters, digits and '_' only "
                "(no '+', '-', '.', ':' or spaces, so it can be used in time refs)",
                {"kind": kind, "got": v, "pattern": ID_PATTERN})
        return v
    return check


def _id_type(kind: str, desc: str, examples: list[str]):
    return Annotated[str, AfterValidator(_check_id(kind)),
                     WithJsonSchema({"type": "string", "pattern": ID_PATTERN, "description": desc,
                                     "examples": examples})]


LineId = _id_type("line", "Line id; usable in time refs as '<id>.start'.", ["L1", "s2a1"])
MarkerId = _id_type("marker", "Marker id; referenced as 'marker:<id>'.", ["punch", "replay_in"])
CastId = _id_type("cast", "Cast member id (usually the presenter id).", ["host_a"])
PropId = _id_type("prop", "Prop id within this scene.", ["desk_lamp"])


def _check_actor(v: str) -> str:
    if v in ACTOR_GROUPS or _tr.ID_RE.match(v):
        return v
    raise PydanticCustomError("actor_format", "actor '{got}' must be a cast id or one of {groups}",
                              {"got": v, "groups": list(ACTOR_GROUPS)})


ActorRef = Annotated[str, AfterValidator(_check_actor), WithJsonSchema({
    "type": "string", "pattern": "^(?:" + _tr.ID_PATTERN + r"|\*listeners|\*all|\*speaker)$",
    "description": "A cast id, or a group: '*listeners' (everyone not speaking), '*all', '*speaker'.",
    "examples": ["host_a", "*listeners"]})]


def _check_time_ref(v: Any) -> Any:
    try:
        _tr.parse(v)
    except _tr.TimeRefError as e:
        raise PydanticCustomError("time_ref", "{message}", {"message": e.message, "got": e.got}) from None
    return dict(v) if isinstance(v, dict) else v


TIME_REF_JSON_SCHEMA = {
    "description": ("Time on the program clock. A number is seconds. A string follows the grammar "
                    + _tr.GRAMMAR + ". An object is the cues.py form {cue, edge|word|phrase, offset} or "
                    "{marker, offset}. Line and marker ids never contain '+' or '-'. Word text never contains '+', '-' or "
                    "'#': write 'L2.word:well known' for the spoken word 'well-known', or use {cue, phrase}."),
    "examples": [3.5, "L2.start", "L2.end+0.25", "L2.word:manual", "L2.word:the wall#2", "marker:punch-0.2",
                 {"cue": "L2", "phrase": "the wall", "edge": "end"}],
    "anyOf": [
        {"type": "number", "minimum": 0},
        {"type": "string", "pattern": _tr.JSON_SCHEMA_PATTERN},
        {"type": "object", "additionalProperties": False, "required": ["cue"],
         "properties": {"cue": {"type": "string", "pattern": ID_PATTERN},
                        "edge": {"enum": ["start", "end"]}, "word": {"type": "integer"},
                        "phrase": {"type": "string", "minLength": 1},
                        "occurrence": {"type": "integer", "minimum": 1}, "offset": {"type": "number"}}},
        {"type": "object", "additionalProperties": False, "required": ["marker"],
         "properties": {"marker": {"type": "string", "pattern": ID_PATTERN}, "offset": {"type": "number"}}},
    ]}
TimeRef = Annotated[Any, PlainValidator(_check_time_ref), WithJsonSchema(TIME_REF_JSON_SCHEMA)]


def _check_target(v: Any) -> Any:
    if isinstance(v, str):
        if v:
            return v
    elif isinstance(v, (list, tuple)) and len(v) == 3 and all(
            isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c) for c in v):
        return list(v)
    raise PydanticCustomError("target_format", "target must be a cast id, prop id, 'camera' or [x, y, z] "
                              "in metres, got {shown}", {"got": v, "shown": repr(v)})


Target = Annotated[Any, PlainValidator(_check_target), WithJsonSchema({
    "description": "What to look/point at: a cast id, a prop id, 'camera', a named set target, or a world "
                   "position [x, y, z] in metres.",
    "examples": ["camera", "host_b", "desk_lamp", [0.0, 1.4, 2.0]],
    "anyOf": [{"type": "string", "minLength": 1},
              {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}]})]

Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
XLegacy = Optional[dict[str, Any]]
_X_DESC = ("Passthrough bag for fields from older formats that have no first-class home. Preserved verbatim "
           "so imports round-trip losslessly; engines ignore it.")


def _x():
    return Field(default=None, description=_X_DESC)


_AUTO_DESC = ("True when the auto-performance planner (plan_performance) proposed this entry. Authored entries "
              "omit it (or set false) and always win: re-planning replaces only auto entries and never moves, "
              "removes or overlaps an authored one. Delete the flag to adopt an entry as authored.")


def _auto():
    return Field(default=None, description=_AUTO_DESC)


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, allow_inf_nan=False)


# --------------------------------------------------------------------------------------------
# scene parts
# --------------------------------------------------------------------------------------------
class Provenance(_M):
    """Who made this document and who touched it last (multi-agent editing)."""
    created_by: Optional[str] = Field(None, description="Agent or human that created the scene.",
                                      examples=["agent:1a2b3c4d", "human:producer"])
    created: Optional[str] = Field(None, description="Creation time, ISO 8601.", examples=["2026-12-01T10:00:00Z"])
    last_editor: Optional[str] = Field(None, description="agent_id of the last editor (set by patch_scene).",
                                       examples=["agent:5e6f7a8b"])
    updated: Optional[str] = Field(None, description="Last update time, ISO 8601.")
    source: Optional[str] = Field(None, description="Path or format this scene was imported from.",
                                  examples=["script_v3:episodes/ep1/script.json"])
    notes: Optional[str] = Field(None, description="Free-text editorial provenance.")
    x_legacy: XLegacy = _x()


class Voice(_M):
    """Explicit TTS voice. Omitted fields fall back to the presenter profile."""
    engine: Optional[str] = Field(None, description="TTS engine id.", examples=["pocket-tts"])
    prompt: Optional[str] = Field(None, description="Voice prompt: a voice name or an hf:// / file path.",
                                  examples=["hf://org/voices/voice_a.wav", "voice_b"])
    tempo: Optional[float] = Field(None, gt=0, le=3, description="Speed multiplier (None = 1.0).", examples=[1.05])
    licence: Optional[str] = Field(None, description="Licence of the voice prompt.", examples=["CC0"])
    provisional: Optional[bool] = Field(None, description="True while the voice is not final.")
    tts: Optional[dict[str, Any]] = Field(None, description="Backend-specific TTS knobs passed through to the TTS "
                                          "stage (e.g. extra_pause, trim_pad, trim_threshold, frames_after_eos).")


def _voice_tag(v: Any) -> str:
    return "name" if isinstance(v, str) else "voice"


VoiceRef = Annotated[Union[Annotated[str, Tag("name")], Annotated[Voice, Tag("voice")]],
                     Discriminator(_voice_tag)]


class CastMember(_M):
    """One performer in the scene."""
    id: CastId
    presenter: Optional[str] = Field(None, description="Registry presenter id (presenters/<id>/profile.json). "
                                     "None = same as id.", examples=["host_a"])
    name: Optional[str] = Field(None, description="Display name override (captions, lower thirds).")
    avatar: Optional[Annotated[str, Field(min_length=1)]] = Field(
        None, description="An avatar id exactly as describe -> avatars[].id lists it (usually "
        "'<presenter>@<variant>'), one of its aliases (validation suggests the canonical id), or a "
        "project-relative path to a .vrm. None = the presenter's default variant.",
        examples=["host_a@v1", "shared_assets/avatars/vrm/model.vrm"])
    voice: Optional[VoiceRef] = Field(None, description="'profile' (use the presenter profile), a voice "
                                      "prompt name, or an explicit Voice object.", examples=["profile"])
    mark: Optional[str] = Field(None, description="Stage mark from the set (registry sets[].marks).",
                                examples=["seat_left"])
    x_legacy: XLegacy = _x()


class LineTiming(_M):
    """Resolved audio timing (derived by the TTS stage; agents normally leave this out)."""
    start: Seconds = Field(description="Line start on the program clock, seconds.")
    duration: Seconds = Field(description="Line duration, seconds.")
    audio: Optional[str] = Field(None, description="Project-relative path of the line WAV.")
    words: Optional[list[dict[str, Any]]] = Field(None, description="Absolute word timings [{word, start, end}].")


class Line(_M):
    """One line of dialogue."""
    id: LineId
    speaker: CastId = Field(description="Cast id of the speaker.")
    text: str = Field(min_length=1, description="What is said (and captioned unless 'caption' is set).")
    tts_text: Optional[str] = Field(None, description="Pronunciation override sent to TTS instead of text.")
    tts_seed: Optional[StrictInt] = Field(
        None, ge=0, description="Seed for this line's TTS takes (None = plan.tts_seed). Set a new value to request "
        "a retake of the same words without touching text; each seed's take is cached separately, so setting an "
        "earlier seed again picks that take back up. build_v3 tries seeds seed..seed+takes-1 per take, so "
        "retakes step by the take count (3): 3, 6, 9...", examples=[3])
    segment: Optional[Union[StrictInt, StrictStr]] = Field(None, description="Segment / act label used for grouping "
                                               "and shot logic.", examples=[1, "P"])
    caption: Optional[str] = Field(None, description="Caption text override, e.g. '[inaudible]'.")
    gain: Optional[float] = Field(None, ge=0, le=4, description="Linear voice gain in the mix (None = 1.0).")
    pause_before: Optional[Seconds] = Field(None, description="Silence before this line (None = engine default).")
    overlap_prev: Optional[Seconds] = Field(None, description="Seconds this line overlaps the previous one.")
    interrupts: Optional[LineId] = Field(None, description="Id of the line this one cuts off.")
    timing: Optional[LineTiming] = Field(None, description="Derived timing from the audio stage.")
    x_legacy: XLegacy = _x()


class Marker(_M):
    """A named point in time other refs can use as 'marker:<id>'."""
    at: TimeRef
    note: Optional[str] = Field(None, description="Why this marker exists.")


class Gesture(_M):
    """A body gesture. Names come from the registry (describe -> gestures)."""
    actor: ActorRef
    at: TimeRef
    gesture: str = Field(min_length=1, description="Gesture id from the registry.", examples=["point", "nod"])
    params: Optional[dict[str, Any]] = Field(None, description="Gesture parameters exactly as describe -> "
                                             "gestures[].params lists them for this gesture.",
                                             examples=[{"side": "left"}, {"count": 2}])
    target: Optional[Target] = Field(None, description="What the gesture is aimed at (cast id, prop id, 'camera' or [x, y, z]).")
    hold: Optional[Seconds] = Field(None, description="Seconds to hold the gesture peak.")
    intensity: Optional[float] = Field(None, ge=0, le=1, description="0..1 amplitude (None = 1).")
    auto: Optional[bool] = _auto()
    x_legacy: XLegacy = _x()


class Expression(_M):
    """A facial expression over a time span. Names are canonical VRM 1.0 presets."""
    actor: ActorRef
    from_: TimeRef = Field(alias="from", description="Span start (time ref).")
    to: Optional[TimeRef] = Field(None, description="Span end (time ref); None = until the next expression.")
    expression: str = Field(min_length=1, description="Canonical expression.", examples=["happy", "angry"])
    weight: Optional[float] = Field(None, ge=0, le=1, description="0..1 (None = 1).")
    auto: Optional[bool] = _auto()
    x_legacy: XLegacy = _x()


class Gaze(_M):
    """Where an actor looks: an explicit target from 'at', or a rule such as following the speaker."""
    actor: ActorRef
    at: Optional[TimeRef] = Field(None, description="Start (time ref); None = whole scene (rules).")
    to: Optional[TimeRef] = Field(None, description="End (time ref); None = until the next gaze entry.")
    target: Optional[Target] = Field(None, description="What to look at (cast id, prop id, 'camera' or [x, y, z]).")
    rule: Optional[Literal["speaker"]] = Field(None, description="'speaker' = look at whoever is talking.")
    hold: Optional[Seconds] = Field(None, description="Seconds to hold before returning to the rule.")
    auto: Optional[bool] = _auto()
    x_legacy: XLegacy = _x()

    @model_validator(mode="after")
    def _one_source(self):
        if (self.target is None) == (self.rule is None):
            raise PydanticCustomError("gaze_source", "gaze needs exactly one of 'target' or 'rule'")
        return self


class MotionCue(_M):
    """A body-motion cue: a library pose or a motion clip on a layer."""
    actor: ActorRef
    at: TimeRef
    pose: Optional[str] = Field(None, description="Pose id from the motion core pose library.",
                                examples=["arms_up"])
    clip: Optional[str] = Field(None, description="Motion clip 'lib:<id>', or a project path: a live-stage clip (.npz) or a motion cache folder.",
                                examples=["lib:lean_back_laugh"])
    layer: Optional[Literal["full", "upper_body", "head"]] = Field(None, description="Body layer (None = upper_body).")
    hold: Optional[Seconds] = Field(None, description="Seconds to hold the pose/clip end.")
    blend_in: Optional[Seconds] = Field(None, description="Seconds to blend in.")
    blend_out: Optional[Seconds] = Field(None, description="Seconds to blend out.")
    mirror: Optional[bool] = Field(None, description="Mirror left/right.")
    x_legacy: XLegacy = _x()

    @model_validator(mode="after")
    def _one_source(self):
        if (self.pose is None) == (self.clip is None):
            raise PydanticCustomError("motion_source", "motion cue needs exactly one of 'pose' or 'clip'")
        return self


class VisemeConfig(_M):
    """Lip-sync source."""
    backend: Optional[str] = Field(None, description="Viseme backend (None = 'rhubarb').", examples=["rhubarb"])
    fallback: Optional[str] = Field(None, description="Used when the backend is unavailable.", examples=["rms"])


class CameraLock(_M):
    """A shot the planner must use at this time; locks are never overridden."""
    at: TimeRef
    to: Optional[TimeRef] = Field(None, description="Lock end (time ref); None = until the next cut.")
    camera: Optional[str] = Field(None, description="Named camera instance from describe -> cameras (the set's "
                                  "physical cameras).", examples=["wide"])
    shot: Optional[str] = Field(None, description="Shot type from describe -> camera_shot_types (or a camera "
                                "instance). Shot types whose 'subject' is 'actor', 'actor pair' or 'prop' say who "
                                "or what is framed through 'subject'.", examples=["cu_single", "insert_prop"])
    subject: Optional[Union[str, list[str]]] = Field(
        None, description="Who or what the shot frames: a cast id for subject 'actor', two cast ids for "
        "'actor pair', a prop id for 'prop'. None = the planner chooses (e.g. the current speaker).",
        examples=["host_a", ["host_a", "host_b"], "desk_lamp"])
    min_hold: Optional[Seconds] = Field(None, description="Minimum seconds before the planner may cut away.")
    x_legacy: XLegacy = _x()

    @model_validator(mode="after")
    def _some_shot(self):
        if self.camera is None and self.shot is None:
            raise PydanticCustomError("camera_lock", "camera lock needs 'shot' or 'camera'")
        return self


class Camera(_M):
    """Camera direction: automatic planning plus hard locks."""
    auto: Optional[Literal["cinematographer", "none"]] = Field(
        None, description="Planner for unlocked time: 'cinematographer' (automatic shot planning) or 'none' (only "
        "the locks; the last lock holds). None = engine default.", examples=["cinematographer", "none"])
    locks: list[CameraLock] = Field(default_factory=list, description="Shots that must be used.")


class PropState(_M):
    """A prop changes state (a lamp turns on, a dial moves)."""
    at: TimeRef
    prop: PropId
    state: Union[str, int, float, bool] = Field(description="New state value.", examples=["on", 3])
    transition: Optional[Seconds] = Field(None, description="Seconds to animate into the new state.")
    x_legacy: XLegacy = _x()


class SfxCue(_M):
    """A sound effect: a one-shot hit at 'at', or a bed 'under' a span."""
    at: TimeRef
    to: Optional[TimeRef] = Field(None, description="End of an 'under' bed.")
    name: str = Field(min_length=1, description="Sfx id from the registry.", examples=["drumroll"])
    mode: Optional[Literal["hit", "under"]] = Field(None, description="None = hit.")
    gain: Optional[float] = Field(None, ge=0, le=4, description="Linear gain (None = 1.0).")
    x_legacy: XLegacy = _x()


class GraphicCue(_M):
    """A broadcast graphic (lower third, title card, score card...)."""
    at: TimeRef
    type: str = Field(min_length=1, examples=["lower_third", "title_card"], description="Graphic template id.")
    duration: Optional[Seconds] = Field(None, description="Seconds on screen (None = template default).")
    presenter: Optional[str] = Field(None, description="Presenter the graphic is about.")
    params: Optional[dict[str, Any]] = Field(None, description="Template parameters.")
    x_legacy: XLegacy = _x()


def _program_tag(v: Any) -> str:
    return "path" if isinstance(v, str) else "embedded"


class ReplayCue(_M):
    """Plays a replay program (starforge.replay program.json), embedded or by path."""
    at: TimeRef
    program: Annotated[Union[Annotated[str, Tag("path")], Annotated[dict[str, Any], Tag("embedded")]],
                       Discriminator(_program_tag)] = Field(
        description="Project-relative path to program.json, or the program object itself.")
    layout: Optional[str] = Field(None, description="Where it plays.", examples=["fullscreen", "monitor", "portrait"])
    frames: Optional[str] = Field(
        None, min_length=1, pattern=r"\.json$",
        description="Project-relative index.json of a starforge.replay_frames/1 bundle exported from this "
                    "program (starforge.replay.export, events resolved by spec.compile.resolve_replay_program). "
                    "The stage backend plays replays on a set screen only as such a bundle, from 'at' for the "
                    "bundle's duration; without it the screen keeps the set's default content (warned).",
        examples=["output/show/ep/preview/seg5/replay_feed/index.json"])
    screen: Optional[str] = Field(None, min_length=1, description="Set screen that shows 'frames' (default "
                                  "'replay').", examples=["replay"])
    x_legacy: XLegacy = _x()


class Broll(_M):
    """Cutaway footage or still over a span."""
    from_: TimeRef = Field(alias="from")
    to: TimeRef
    path: str = Field(min_length=1, description="Project-relative media path.")
    credit: Optional[str] = Field(None, description="Attribution line (required for CC-BY).")
    licence: Optional[str] = Field(None, description="Licence of the media.", examples=["CC-BY-4.0", "PD"])
    x_legacy: XLegacy = _x()


class Event(_M):
    """A generic timed event for things without a first-class track (renderer-specific)."""
    at: TimeRef
    type: str = Field(min_length=1, description="Event type understood by the renderer.")
    params: Optional[dict[str, Any]] = Field(None, description="Event parameters.")
    x_legacy: XLegacy = _x()


class Tracks(_M):
    """Performance and production tracks. Every time is a time ref."""
    gestures: list[Gesture] = Field(default_factory=list, description="Body gestures.")
    expressions: list[Expression] = Field(default_factory=list, description="Facial expressions over spans.")
    gaze: list[Gaze] = Field(default_factory=list, description="Gaze targets and rules.")
    motion: list[MotionCue] = Field(default_factory=list, description="Pose / motion-clip cues.")
    visemes: Optional[VisemeConfig] = Field(None, description="Lip-sync backend choice.")
    camera: Camera = Field(default_factory=Camera, description="Camera planning and locks.")
    props: list[PropState] = Field(default_factory=list, description="Prop state changes.")
    sfx: list[SfxCue] = Field(default_factory=list, description="Sound effects.")
    graphics: list[GraphicCue] = Field(default_factory=list, description="Broadcast graphics.")
    replay: list[ReplayCue] = Field(default_factory=list, description="Replay programs.")
    broll: list[Broll] = Field(default_factory=list, description="Cutaway footage over spans.")
    events: list[Event] = Field(default_factory=list, description="Generic renderer events.")


class PropDef(_M):
    """A prop placed in the scene."""
    id: PropId
    asset: Optional[str] = Field(None, description="Registry prop asset id or path.", examples=["props/desk_lamp"])
    mark: Optional[str] = Field(None, description="Stage mark.")
    state: Optional[Union[str, int, float, bool]] = Field(None, description="Initial state.")
    transform: Optional[dict[str, Any]] = Field(None, description="{position, rotation_deg, scale} override.")
    x_legacy: XLegacy = _x()


class Stage(_M):
    """Which set to use."""
    set: Optional[str] = Field(None, description="Set id '<show>/<set>' from the registry, or a stage file path.",
                               examples=["show_id/panel_desk"])
    layout: Optional[str] = Field(None, description="Output layout.", examples=["episode", "short"])


class LightingMood(_M):
    """A timed lighting preset change."""
    at: TimeRef
    preset: str = Field(min_length=1, examples=["dramatic_reveal"], description="Lighting preset id.")
    transition: Optional[Seconds] = Field(None, description="Seconds to cross-fade into the preset.")
    intensity: Optional[float] = Field(None, ge=0, le=4, description="Overall intensity multiplier (None = 1).")


class Lighting(_M):
    """Studio lighting: a base preset plus timed moods."""
    preset: Optional[str] = Field(None, description="Base preset id (registry lighting_presets).",
                                  examples=["broadcast_neutral"])
    rig: Optional[str] = Field(None, description="Path to a lighting_rig.json overriding the preset.")
    moods: list[LightingMood] = Field(default_factory=list, description="Timed preset changes.")


class Captions(_M):
    """Caption rendering."""
    mode: Optional[Literal["spoken", "off", "custom"]] = Field(None, description="None = 'spoken'.")
    style: Optional[str] = Field(None, description="'show' = the show theme.", examples=["show"])
    max_simultaneous: Optional[int] = Field(None, ge=1, le=6, description="None = 3.")
    word_level: Optional[bool] = Field(None, description="Highlight words as they are spoken.")


class Audio(_M):
    """Mix targets. target_lufs defaults to -16, matching starforge.edit."""
    target_lufs: float = Field(-16.0, ge=-70, le=-5, description="Integrated loudness target, LUFS.")
    true_peak_db: float = Field(-1.0, ge=-20, le=0, description="True-peak ceiling, dBTP.")
    mix: Optional[str] = Field(None, description="Derived: project-relative mix WAV from the audio stage.")
    music: list[dict[str, Any]] = Field(default_factory=list, description="Music beds [{from, to, path, gain}] "
                                        "passed through to the mixer; from/to are seconds (numbers), not time refs.")


class PlanOptions(_M):
    """How plan_shots resolves this scene. Everything is optional; None = engine default."""
    auto_performance: Optional[bool] = Field(
        None, description="True: plan_shots runs the auto-performance planner (plan_performance) and adds its "
        "'auto' gestures, nods, gaze and blinks to the RESOLVED scene it renders (this file is never changed). "
        "None/false: only authored tracks (unless plan_shots is called with stages including 'performance').")
    seed: Optional[StrictInt] = Field(None, ge=0, description="Seed for auto-performance variation (None = 0). "
                                      "Changing it re-plans gestures only; speech is untouched (see tts_seed).")
    tts_seed: Optional[StrictInt] = Field(None, ge=0, description="Seed for synthesized TTS takes (None = 0). "
                                          "Changing it re-synthesizes every line that has no imported audio.")
    tts: Optional[Literal["auto", "reuse", "synthesize"]] = Field(
        None, description="'auto' (default): reuse each line's existing audio (lines[].timing.audio) unless its text "
        "changed, synthesize the rest; 'reuse': never synthesize (a line without audio is an error); 'synthesize': "
        "run TTS for every line (the TTS line cache still applies).")
    shot_rules: Optional[dict[str, Any]] = Field(
        None, description="Partial overrides deep-merged into the default shot policy (starforge/plan/shot_rules.json; "
        "get_schema name=shot_rules), used when tracks.camera.auto is not 'none'.")


class Scene(_M):
    """starforge.scene/1: one scene an agent writes; the engine derives everything else."""
    schema_: Literal["starforge.scene/1"] = Field(alias="schema", description="Document type.")
    id: Annotated[str, Field(pattern=SCENE_ID_PATTERN)] = Field(description="Scene id (hyphens allowed here).",
                                                                 examples=["ep002-cold-open"])
    rev: int = Field(0, ge=0, description="Revision; patch_scene(if_rev=...) bumps it (optimistic concurrency).")
    title: Optional[str] = Field(None, description="Human title.")
    episode: Optional[str] = Field(None, description="Episode id this scene belongs to.")
    show: Optional[str] = Field(None, description="Registry show id (shows/registry.json).")
    fps: int = Field(24, ge=1, le=120, description="Frames per second; frames are round(t * fps).")
    outputs: Optional[list[str]] = Field(None, description="Output layouts from the show config.",
                                         examples=[["episode", "short"]])
    duration: Optional[Seconds] = Field(None, description="Derived total duration, seconds.")
    provenance: Optional[Provenance] = Field(None, description="Authorship and last editor.")
    stage: Optional[Stage] = Field(None, description="Set selection.")
    lighting: Optional[Lighting] = Field(None, description="Base lighting preset and timed moods.")
    cast: list[CastMember] = Field(default_factory=list, description="Performers; line speakers and track actors must be listed here.")
    props: list[PropDef] = Field(default_factory=list, description="Props placed in the scene.")
    markers: dict[MarkerId, Marker] = Field(default_factory=dict, json_schema_extra={
        "propertyNames": {"pattern": ID_PATTERN}, "additionalProperties": False},
        description="Named times, e.g. {\"punch\": {\"at\": \"L3.end\"}}.")
    lines: list[Line] = Field(default_factory=list, description="Dialogue in performance order.")
    tracks: Tracks = Field(default_factory=Tracks, description="Performance and production tracks.")
    captions: Optional[Captions] = Field(None, description="Caption rendering options.")
    audio: Audio = Field(default_factory=Audio, description="Loudness targets and music.")
    plan: Optional[PlanOptions] = Field(None, description="plan_shots options: auto-performance opt-in, seed, TTS "
                                        "mode and shot-policy overrides.")
    x_legacy: XLegacy = _x()


# --------------------------------------------------------------------------------------------
# issue
# --------------------------------------------------------------------------------------------
class PatchOp(_M):
    """One RFC 6902 JSON Patch operation."""
    op: Literal["add", "remove", "replace", "move", "copy", "test"] = Field(description="RFC 6902 operation.")
    path: str = Field(description="JSON Pointer.")
    value: Optional[Any] = Field(None, description="Value for add/replace/test.")
    from_: Optional[str] = Field(None, alias="from", description="Source pointer for move/copy.")


class Issue(_M):
    """One machine-readable problem. Validators never raise mid-way; they return a list of these."""
    code: Annotated[str, Field(pattern=r"^[EWI]_[A-Z0-9_]+$")] = Field(
        description="Stable code: E_* error, W_* warning, I_* info.", examples=["E_UNKNOWN_GESTURE"])
    severity: Literal["error", "warning", "info"] = Field(description="error blocks the stage; warning and info do not.")
    path: str = Field(description="JSON Pointer into the checked document ('' = whole document).",
                      examples=["/tracks/gestures/3/gesture"])
    message: str = Field(description="Human-readable explanation.")
    got: Optional[Any] = Field(None, description="The offending value.")
    allowed_ref: Optional[str] = Field(None, description="Where the allowed values live.",
                                       examples=["starforge://capabilities#/gestures"])
    did_you_mean: Optional[list[str]] = Field(None, description="Closest valid values.")
    fix: Optional[list[PatchOp]] = Field(None, description="JSON Patch that repairs the problem.")
    auto_fixable: bool = Field(False, description="True when 'fix' is safe to apply without review.")
    source: Optional[str] = Field(None, description="Validator that produced the issue.")


# --------------------------------------------------------------------------------------------
# visemes (I6)
# --------------------------------------------------------------------------------------------
class VisemeCue(_M):
    start: Seconds = Field(description="Cue start, line-relative seconds.")
    end: Seconds = Field(description="Cue end, line-relative seconds.")
    shape: str = Field(description="Backend mouth shape (Rhubarb A-H, X).", examples=["B"])


class Visemes(_M):
    """starforge.visemes/1: smoothed per-frame viseme weights for one line, line-relative."""
    schema_: Literal["starforge.visemes/1"] = Field(alias="schema", description="Document type.")
    line_id: Optional[str] = Field(None, description="Scene line id this file belongs to.")
    wav_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] = Field(description="sha256 of the line WAV (cache key part).")
    text_sha256: Optional[Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]] = Field(None, description="sha256 of the transcript text.")
    backend: str = Field(description="Backend id with its pinned version as actually run.",
                         examples=["rhubarb-<version>"])
    text: Optional[str] = Field(None, description="Transcript given to the backend (None = backend recognised it).")
    backend_info: Optional[dict[str, Any]] = Field(None, description="Pinned backend facts: name, version, "
                                                   "version_output, exe, exe_sha256, release_zip_sha256, licence...")
    map: Optional[dict[str, Any]] = Field(None, description="Shape->channel mapping table used: {id, sha256}.")
    smoothing: Optional[dict[str, Any]] = Field(None, description="Smoothing applied: {method, attack_ms, release_ms}.")
    frame_count: Optional[int] = Field(None, ge=0, description="Number of weight rows.")
    cache_key: Optional[str] = Field(None, description="Content-hash cache key this file was stored under.")
    warnings: list[dict[str, Any]] = Field(default_factory=list, description="Backend warnings (Issue shape).")
    timebase: Literal["line_relative_seconds"] = Field("line_relative_seconds", description="Times are relative to the line start; the consumer adds the line start.")
    frames_fps: int = Field(ge=1, le=240, description="Rows in weights per second.")
    duration: Optional[Seconds] = Field(None, description="Line duration, seconds.")
    channels: list[str] = Field(min_length=1, examples=[["aa", "ih", "ou", "ee", "oh"]], description="Canonical viseme channel names, one per weights column.")
    weights: list[list[Annotated[float, Field(ge=0, le=1)]]] = Field(description="One row per frame.")
    cues: list[VisemeCue] = Field(default_factory=list, description="Raw backend mouth-shape cues.")

    @model_validator(mode="after")
    def _rows(self):
        bad = next((i for i, r in enumerate(self.weights) if len(r) != len(self.channels)), None)
        if bad is not None:
            raise PydanticCustomError("weights_shape", "weights row {row} has {n} values; expected {k} (one per channel)",
                                      {"row": bad, "n": len(self.weights[bad]), "k": len(self.channels)})
        if self.frame_count is not None and self.frame_count != len(self.weights):
            raise PydanticCustomError("weights_shape", "frame_count {fc} != {n} weight rows",
                                      {"fc": self.frame_count, "n": len(self.weights)})
        return self


# --------------------------------------------------------------------------------------------
# avatar sidecar (I5)
# --------------------------------------------------------------------------------------------
class ExpressionInfo(_M):
    binds: Optional[int] = Field(None, ge=0, description="Number of morph/material binds (0 = empty preset).")
    is_binary: Optional[bool] = Field(None, description="Expression snaps on/off instead of blending.")


class SpringGroup(_M):
    name: Optional[str] = Field(None, description="Group name or comment from the file.")
    joints: Optional[int] = Field(None, ge=0, description="Number of spring joints.")
    bones: Optional[list[str]] = Field(None, description="Root bone names.")


class AvatarSidecar(_M):
    """starforge.avatar/1: what one VRM really has. Written beside the .vrm as <stem>.capabilities.json."""
    schema_: Literal["starforge.avatar/1"] = Field(alias="schema", description="Document type.")
    vrm: str = Field(description="Project-relative VRM path.")
    vrm_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] = Field(description="sha256 of the .vrm file.")
    vrm_version: Literal["0.x", "1.0"] = Field(description="VRM spec version of the file.")
    licence: Optional[str] = Field(None, description="Licence name from VRM meta or the registry record.")
    commercial_ok: bool = Field(description="VRM meta allows commercial use (necessary, not sufficient).")
    status: Literal["candidate", "approved", "rejected"] = Field(
        "candidate", description="Registry approval; render_final needs 'approved' plus an audited licence.")
    bones: list[str] = Field(default_factory=list, description="Humanoid bone names present.")
    fingers: bool = Field(description="Avatar has finger bones (independent of the motion schema).")
    finger_chains: Optional[list[str]] = Field(None, description="Finger chains present, e.g. leftIndex.")
    motion_schema_joints: Optional[int] = Field(None, ge=0, description="Joints the motion cache drives.")
    native_expressions: dict[str, ExpressionInfo] = Field(default_factory=dict,
                                                          description="Expression names exactly as in the file.")
    canonical_map: dict[str, str] = Field(default_factory=dict, description="native -> canonical VRM 1.0 name.",
                                          examples=[{"joy": "happy", "fun": "relaxed", "a": "aa"}])
    missing_expressions: list[str] = Field(default_factory=list, description="Canonical names with no mapping.")
    visemes: list[str] = Field(default_factory=list, examples=[["aa", "ih", "ou", "ee", "oh"]],
                               description="Canonical viseme channels the avatar can show.")
    lookat_type: Optional[str] = Field(None, examples=["bone", "expression"], description="VRM lookAt type.")
    spring_groups: list[SpringGroup] = Field(default_factory=list, description="Spring-bone groups (secondary motion).")
    height_m: Optional[float] = Field(None, gt=0, description="Standing height, metres.")
    eye_height_m: Optional[float] = Field(None, gt=0, description="Eye height, metres.")
    hip_height_m: Optional[float] = Field(None, gt=0, description="Hip height, metres.")
    meta: Optional[dict[str, Any]] = Field(None, description="Raw VRM meta block.")
    provenance: Optional[dict[str, Any]] = Field(None, description="Who built/checked the avatar and when.")


MODELS = {"scene": Scene, "issue": Issue, "visemes": Visemes, "avatar": AvatarSidecar}
SCHEMA_IDS = {"scene": SCENE_SCHEMA, "issue": ISSUE_SCHEMA, "visemes": VISEMES_SCHEMA, "avatar": AVATAR_SCHEMA}
