"""The vocabulary and preflight of the sample project's own Blender renderer (the engine loads this file by path); safe without Blender."""
from __future__ import annotations

from copy import deepcopy
from itertools import combinations
import math


def _entry(desc, status="implemented", **fields):
    return {"desc": desc, "implemented": status == "implemented", "status": status, **fields}


GESTURES = {
    "idle": _entry("Relaxed arms with procedural breathing."),
    "lean_in": _entry("Forward root lean."),
    "arms_up": _entry("Raise both upper arms."),
    "shrug": _entry("Spread both upper arms; fingers stay in their imported pose."),
    "point": _entry("Fixed right-arm point; target is ignored.", "partial"),
    "facepalm": _entry("Raise the right upper arm toward the face; no wrist placement.", "partial"),
    "grab_dial": _entry("Fixed right-arm point; no hand contact.", "partial", show="demo_show"),
    "slam_desk": _entry("Fixed right-arm point; no impact animation.", "partial"),
    **{g: _entry("Not implemented by this renderer.", "unimplemented") for g in
       ("nod", "turn_away", "wave", "open_palm", "hands_on_desk", "cross_arms", "head_tilt", "look")},
}

VOCAB = {
    "schema": "starforge.vocab/1", "renderer": "studio_blender",
    "gestures": GESTURES,
    "cameras": {
        "wide": {"desc": "Legacy establishing shot.", "lens_mm": 40},
        "two": {"desc": "Legacy fixed pair.", "lens_mm": 44},
        "fan": {"desc": "Legacy fan shot.", "lens_mm": 52},
        "ceiling": {"desc": "Legacy ceiling shot.", "lens_mm": 32},
        "{actor}": {"desc": "Legacy actor reaction.", "lens_mm": 58},
        "ext_wide": {"desc": "Full studio establishing shot.", "lens_mm": 40},
        "med_wide": {"desc": "Panel medium wide.", "lens_mm": 48},
        "two_{actor1}_{actor2}": {"desc": "Pair framed by stage position.", "lens_mm": 58},
        "med_{actor}": {"desc": "Actor medium single.", "lens_mm": 58, "field_height_m":1.35,"headroom_m":.06},
        "cu_{actor}": {"desc": "Actor close-up.", "lens_mm": 75,"min_field_height_m":.70,"head_height_ratio":1.25,"headroom_m":.10},
        "ecu_{actor}": {"desc": "Actor extreme close-up.", "lens_mm": 85,"min_field_height_m":.48,"head_height_ratio":1.0,"headroom_m":.05},
        **{"insert_" + p: {"desc": p + " insert.", "lens_mm": lens}
           for p, lens in (("dial", 58), ("fan", 55), ("photo", 60), ("ceiling", 55))},
    },
    "shot_type_map": {
        "ext_wide": "ext_wide", "med_wide": "med_wide",
        "two_shot": "two_{actor1}_{actor2}", "med_single": "med_{actor}",
        "cu_single": "cu_{actor}", "ecu_reaction": "ecu_{actor}",
        "insert_prop": "insert_{prop}",
    },
    "events": {
        "camera": _entry("Select a named camera."),
        "fan": _entry("Set fictional fan speed: off, 0, 1, 2, 3."),
        "gust": _entry("Start procedural paper and sign movement."),
        "fan_launch": _entry("Launch the fictional fan toward the ceiling."),
        "sfx": _entry("Audio is consumed from the supplied mix; renderer does not synthesize it.", "partial"),
        "prop_state": _entry("Generic prop-state events are not implemented.", "unimplemented"),
    },
    "props": {p: {"desc": d} for p, d in (
        ("fan", "Fictional demonstration fan."), ("dial", "Fan speed control."),
        ("photo", "Set monitor photograph."), ("ceiling", "Studio ceiling."))},
    "sfx": {n: {"desc": "Synthesized by the audio stage, consumed through mix."}
            for n in ("bleep", "crash", "drumroll", "fan_high")},
    "expression_map": {"neutral": "neutral", "amused": "happy", "smug": "relaxed",
                       "happy": "happy", "relaxed": "relaxed", "angry": "angry", "sad": "sad", "surprised": None},
    "sets": {"demo_show/panel_desk": {"desc": "Legacy demonstration studio.",
             "marks": ["seat_left", "seat_center", "seat_right"]}},
    "marks": {"seat_left": [-1.65, -.15, 0], "seat_center": [0, -.15, 0],
              "seat_right": [1.65, -.15, 0]},
    "layouts": {"landscape": {"aspect": "16:9"}, "portrait": {"aspect": "9:16",
                "camera_lens_overrides": {"wide": 52, "two": 48, "fan": 42, "ceiling": 40, "{actor}": 45}}},
}


def vocabulary():
    return deepcopy(VOCAB)


def actor_camera_framing(head_top, mouth_height, *, eye_height=None, body_scale=1.):
    """Camera targets in world metres, using audited eye height when available."""
    chin=(eye_height-(head_top-eye_height)*1.3) if eye_height is not None else mouth_height-(head_top-mouth_height)*.4
    head_height=max(.25*body_scale,head_top-chin)
    result={}
    for prefix in ('med','cu','ecu'):
        config=VOCAB['cameras'][prefix+'_{actor}']
        height=config.get('field_height_m',max(config.get('min_field_height_m',0)*body_scale,head_height*config.get('head_height_ratio',1)))
        if 'field_height_m' in config:height*=body_scale
        result[prefix]=dict(lens_mm=config['lens_mm'],field_height=height,target_z=head_top+config['headroom_m']*body_scale-height/2)
    return result


def expression_preset(mood):
    from starforge.core.vrm_validation import ALIASES
    canonical=VOCAB['expression_map'].get(mood)
    return ALIASES.get(canonical,canonical)


def camera_names(actor_ids):
    """Both pair orderings resolve to the same framing, independent of cast size."""
    ids = [str(a).lower() for a in actor_ids]
    names = {n for n in VOCAB["cameras"] if "{" not in n}
    for actor in ids:
        names.update((actor, "med_" + actor, "cu_" + actor, "ecu_" + actor))
    for a, b in combinations(ids, 2):
        names.update((f"two_{a}_{b}", f"two_{b}_{a}"))
    return names


def _issue(code, path, message, got, severity="error"):
    return dict(code=code, severity=severity, path=path, message=message, got=got, auto_fixable=False)


def validate_render_vocab(doc, actor_ids, *, strict=False, avatar_groups=None):
    """Return Issues before loading models. Schema validation belongs to the base runtime."""
    result = []
    names = camera_names(actor_ids)
    stage=doc.get('stage') or {}
    stage_set=stage.get('set')
    if stage_set is not None and stage_set not in VOCAB['sets']:
        result.append(_issue('E_UNKNOWN_SET','/stage/set','Unknown renderer set.',stage_set))

    actors={str(a).lower() for a in actor_ids}
    props=set(VOCAB['props'])|{p['id'] for p in stage.get('props',[]) if isinstance(p,dict) and isinstance(p.get('id'),str)}
    targets=actors|props|{'camera'}
    def unsupported(path,message,got):
        result.append(_issue('E_BACKEND_UNSUPPORTED' if strict else 'W_BACKEND_UNSUPPORTED',path,message,got,'error' if strict else 'warning'))

    def gesture(value, path):
        value=value or 'idle'
        entry = GESTURES.get(value)
        if entry is None:
            result.append(_issue("E_UNKNOWN_GESTURE", path, "Unknown renderer gesture.", value))
        elif entry["status"] != "implemented":
            unsupported(path,entry['desc'],value)

    for field in ('expressions','gaze','motion_cues','motion','lighting_rig','shot_plan'):
        if doc.get(field):unsupported('/'+field,'Track is not implemented by this renderer.',doc[field])
    lighting=doc.get('lighting') or {}
    for field in ('preset','rig','moods'):
        if lighting.get(field):unsupported('/lighting/'+field,'Lighting playback is not implemented.',lighting[field])
    if stage.get('props'):unsupported('/stage/props','Data-driven prop playback is not implemented.',stage['props'])

    for i, line in enumerate(doc.get("lines", [])):
        gesture(line.get("gesture", "idle"), f"/lines/{i}/gesture")
        if 'speaker' in line and str(line['speaker']).lower() not in actors:
            result.append(_issue('E_UNKNOWN_SPEAKER',f'/lines/{i}/speaker','Speaker is not in the cast.',line['speaker']))
        mood=line.get('expression') or 'neutral'
        if mood not in VOCAB['expression_map'] or VOCAB['expression_map'].get(mood) is None:
            unsupported(f'/lines/{i}/expression','Expression is not supported by this renderer.',mood)
        elif mood!='neutral' and avatar_groups is not None:
            groups=avatar_groups.get(str(line.get('speaker','')).lower(),{})
            if expression_preset(mood) not in groups:unsupported(f'/lines/{i}/expression','Avatar does not implement requested expression.',mood)
        look=line.get('look_at')
        if look is not None:
            if str(look).lower() not in targets:
                result.append(_issue('E_UNKNOWN_TARGET',f'/lines/{i}/look_at','Look target is not in cast, props or camera.',look))
            elif str(look).lower() not in actors|{'fan','camera'}:
                unsupported(f'/lines/{i}/look_at','This prop gaze target is not implemented.',look)
    for i, cue in enumerate(doc.get("performance", [])):
        gesture(cue.get("gesture", "idle"), f"/performance/{i}/gesture")
        if str(cue.get('actor','')).lower() not in actors:
            result.append(_issue('E_UNKNOWN_ACTOR',f'/performance/{i}/actor','Performance actor is not in cast.',cue.get('actor')))
        if type(cue.get('time')) not in (int,float) or not math.isfinite(cue['time']) or cue['time']<0:
            result.append(_issue('E_BAD_ARGUMENT',f'/performance/{i}/time','Cue time must be finite and nonnegative.',cue.get('time')))
        for field in ('target','intensity','until'):
            if cue.get(field) is not None:unsupported(f'/performance/{i}/{field}','Performance field is not implemented.',cue[field])
        if cue.get('hold') is not None and (type(cue['hold']) not in (int,float) or not math.isfinite(cue['hold']) or cue['hold']<=0):
            result.append(_issue('E_BAD_ARGUMENT',f'/performance/{i}/hold','Hold must be finite and positive.',cue['hold']))
    seen={}
    for i, event in enumerate(doc.get("events", [])):
        kind = event.get("type")
        entry = VOCAB["events"].get(kind)
        if entry is None:
            result.append(_issue("E_UNKNOWN_KIND", f"/events/{i}/type", "Unknown renderer event.", kind))
        elif entry["status"] != "implemented":
            unsupported(f'/events/{i}/type',entry['desc'],kind)
        if type(event.get('time')) not in (int,float) or not math.isfinite(event['time']) or event['time']<0:
            result.append(_issue('E_BAD_ARGUMENT',f'/events/{i}/time','Event time must be finite and nonnegative.',event.get('time')))
        if kind in ('gust','fan_launch') and seen.get(kind):unsupported(f'/events/{i}','Only the first event of this type is implemented.',kind)
        seen[kind]=True
        if kind=='fan':
            if 'setting' not in event:result.append(_issue('E_BAD_ARGUMENT',f'/events/{i}/setting','Fan events require a setting.',None))
            elif str(event['setting']).lower() not in ('off','0','1','2','3'):unsupported(f'/events/{i}/setting','Fan setting must be off, 0, 1, 2 or 3.',event.get('setting'))
        if kind=='sfx':
            if 'name' not in event:result.append(_issue('E_BAD_ARGUMENT',f'/events/{i}/name','Sound effect events require a name.',None))
            elif event['name'] not in VOCAB['sfx']:unsupported(f'/events/{i}/name','Unknown sound effect.',event.get('name'))
        if kind=='camera':
            for field in ('until','min_hold'):
                if event.get(field) is not None:unsupported(f'/events/{i}/{field}','Camera field is not implemented.',event[field])
        camera=event.get('camera') or event.get('shot')
        if kind == "camera" and str(camera).lower() not in names:
            result.append(_issue("E_UNKNOWN_CAMERA", f"/events/{i}/camera" if event.get('camera') else f"/events/{i}/shot", "Unknown renderer camera.", camera))
    return result
