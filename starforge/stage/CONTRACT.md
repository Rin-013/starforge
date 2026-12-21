# Starforge Stage v2: shared contract

**Goal.** Replace the hand-placed box studio with a real, modular 3D broadcast space, rendered by Blender 4.5 EEVEE Next. It must have motivated lighting, eye-height-aware framing, camera moves and layered, believable VRM performance. It is built as an engine (`starforge/stage/`) that an AI drives through data, never by editing code.

## Rules

- **Dependencies.** Python stdlib and numpy; inside Blender also `bpy`/`mathutils`. No network.
- **Pure versus bpy modules.** Pure modules never import `bpy` and are unit-tested under plain `python`. Modules named `bpy_*.py` are imported only inside Blender.
- **No show or presenter names in the engine.** Show data goes in the project's `shows/<show>/stage/`.
- **Outputs.** Every run writes a new directory; nothing is overwritten.

## World conventions (all modules)

- **Units and axes.** Blender world, Z up, metres.
- **Camera side.** The audience/camera side is **+Y**. The back wall/LED wall is at **-Y**. Presenters face +Y by default.
- **Floor.** The floor is z=0.
- **Line of action.** The line of action runs along X through the presenter marks. Cameras stay on the +Y side (180-degree rule) unless a shot explicitly crosses.
- **Actor frame.** For any actor placed at a mark with `facing_deg` (0 = facing +Y, positive = turn toward −X, i.e. counter-clockwise from above):
  - +Y_actor is forward;
  - +Z is up;
  - +X_actor is the actor's **right**-hand side.
- **Colours.** Linear Rec.709 RGB triples in 0..1+, or `{"kelvin": 5600}`.

## Pass order: Blender production workflow

The stage is assembled in the same order as a film/TV Blender pipeline. Lighting and camera come LAST, because they must respond to the finished scene.

1. **Environment.** Build the set: geometry, materials, practical fixtures (emissive meshes only, no light objects yet).
2. **Layout.** Put actors on their marks, height-normalize them, measure landmarks, and register look targets.
3. **Look-dev for actors.** Make every actor material respond to light.
   - glTF/VRM import can produce *unlit* or emission-only materials (KHR_materials_unlit, MToon fallbacks). These ignore lights and look flat.
   - Convert them to lit shading: Principled BSDF, or a toon ramp via Shader-to-RGB. Keep the base-colour texture and alpha, and keep outlines out of the light calculation.
   - Actors cast and receive shadows.
4. **Animation.** Evaluate the performance controller and apply poses/expressions per frame.
5. **Camera.** Plan the camera track from the *animated* landmarks (framing follows where heads actually are).
6. **Lighting, last.**
   - Plan lights from the final scene: the actual actor heads/positions over the shot, the set geometry and screens, and the camera track (key on the camera side of each subject).
   - One light rig lights **both characters and set**, with no light-linking exclusions by default. Faces get key/fill/rim modelling, actors cast shadows onto desk/floor/set, and set washes and screen/practical bounce also land on the actors.
   - Timed lighting moods are evaluated per frame after animation.
7. **Render + composite.** Apply render settings and colour management, then compositor glare/bloom, then write frames.

A QA check (`light response`) proves step 3/6. Render one actor with the stage lights on and with them off: the face/body luminance must differ clearly, and the key side must be brighter than the fill side.

## Interfaces

### Sets: `starforge/stage/set_spec.py` (pure) and `starforge/stage/bpy_set.py` + `bpy_materials.py`

- **Set JSON.**
  - Fields: `schema: "starforge.stage_set/1"`, `id`, `title`, `modules: [...]`, `marks`, `screens`, `practicals`, `camera_zone`, `lighting_preset`, `materials` overrides.
  - It is described by `starforge/schemas/stage_set.schema.json`.
  - Modules are typed parametric building blocks: `floor`, `cyclorama`, `back_wall`, `led_wall`, `desk` (curved/straight anchor desk), `riser`, `monitor`, `truss`, `column`, `light_panel`, `pendant`, `led_strip`, `signage` (extruded 3D text with bevel), `logo_plane` (image), `skyline`/`window`, `plant`/`set_dressing` (simple procedural), `stool`/`chair`, `bench`.
  - Every module has `type`, `id`, `position`, `rotation_deg`, plus type parameters and an optional `material`.
- **`load_set(path_or_dict, *, root=None) -> dict`.** Validates and normalizes the set, filling defaults. Raises `SetSpecError(issues)`, where issues are Issue-shaped dicts `{code, severity, path, message, ...}`. New codes go in `starforge/schemas/issue_codes.json`; add entries without changing existing ones.
- **`set_anchors(spec) -> dict`**, returning:

  ```
  {
    "marks":   {name: {"position":[x,y,z], "facing_deg": f, "seat": "stand"|"stool"|"desk"}},
    "screens": {name: {"center":[x,y,z], "size":[w,h], "normal":[nx,ny,nz]}},
    "desk":    {"top_z": f, "front_y": f} | None,
    "camera_zone": {"min":[x,y,z], "max":[x,y,z]},
    "look_targets": {name: [x,y,z]}   # e.g. "monitor", "desk", "camera_main"
  }
  ```

- **`build_set(scene, spec, root, *, quality="preview") -> dict`** (bpy). Builds every module into a collection named after the set and returns `set_anchors(spec)` plus:
  - `"screen_materials"`: `{screen_name: bpy.types.Material}`, whose image can be swapped for replay or b-roll content;
  - `"practical_objects"`.

### Lighting: `starforge/stage/light_rig.py` (pure) and `bpy_lighting.py`

- **`list_presets()`.**
- **`plan_lights(preset, *, subjects, camera, set_lights=()) -> {"lights": [LightSpec...], "world": {...}, "render": {...}}`**
  - `subjects`: `[{"id", "head":[x,y,z], "facing_deg"}]`.
  - `camera`: the main camera position.
  - LightSpec: `{"name", "role": key|fill|rim|kicker|background|practical|wash|bounce, "type": AREA|SPOT|POINT|SUN, "location", "target", "energy_w", "color":[r,g,b], "size", "size_y", "shape", "spot_size_deg", "spot_blend", "shadow_soft_size", "use_shadow", "subject"}`.
  - `world`: `{"hdri": path|None, "strength", "rotation_deg", "color"}`.
  - `render`: EEVEE Next settings: raytracing on/off, AO distance, shadow rays, volumetric haze, view transform (AgX), look, exposure, gamma, bloom/glare (compositor), motion blur, film filter, samples per quality.
  - The plan is **motivated**:
    - a three-point rig per subject: key 30–45° off the camera axis on the camera side, fill about 1–2 stops under, rim/back from behind and above;
    - set washes and LED-wall bounce;
    - practicals from the set.
  - Contrast ratios are data-driven per preset. Presets live in `starforge/stage/data/light_presets.json` (e.g. `broadcast_neutral`, `late_night_warm`, `newsroom_cool`, `dramatic_verdict`).
- **`apply_lights(scene, plan, *, collection_name="Stage lights")`** and **`apply_render_settings(scene, plan["render"], quality)`** (bpy). The second uses the compositor for bloom/glare and sets the colour management.
- **Optional:** `mood_at(preset_or_plan, moods, t)` for timed light cues (`render doc lighting.moods: [{time, preset, blend_s}]`).

### Cameras: `starforge/stage/framing.py`, `moves.py` (pure) and `bpy_camera.py`

- **`frame_shot(shot_type, subjects, *, aspect, rules=None, lens_mm=None, side="camera", line_of_action=None) -> CamSpec`**
  - `subjects`: `[{"id","eye":[x,y,z],"head_top":[..],"chin":[..],"hip":[..],"shoulder_width":f,"facing_deg":f}]` from avatar measurement.
  - CamSpec: `{"position":[..], "target":[..], "lens_mm", "sensor_height_mm", "focus_distance", "fstop", "roll_deg"}`.
  - Shot grammar (`starforge/stage/data/shot_grammar.json`) defines each shot type (`ext_wide`, `med_wide`, `two_shot`, `three_shot`, `med_single`, `mcu_single`, `cu_single`, `ecu_reaction`, `ots`, `insert`). For each it gives: bottom cut (body landmark), headroom fraction above the head top, eye line at about 1/3 from top, lead/look room toward the gaze direction, default lens, f-stop, and camera height relative to eye.
  - **This must fix today's bug** where close-ups crop the top of the head: headroom is computed from the measured head top, never from a fixed height.
- **`evaluate_move(move, base: CamSpec, u, *, duration_s, seed=0) -> CamSpec`**, with `u` in 0..1.
  - Moves: `static`, `push_in`, `pull_out`, `dolly_left/right` (truck), `arc`, `crane_up/down`, `pan_follow`, `broadcast_float` (slow low-amplitude drift, the default for "live" shots), `handheld` (seeded fBm), `rack_focus` (focus from subject A to B), `zoom` (lens change).
  - Easing: `linear`, `ease_in_out` (smootherstep), `critically_damped`.
  - Moves compose: the move object may hold a list.
- **`plan_camera_track(events, subjects_by_id, *, fps, duration, aspect, grammar=None) -> list[{"frame", "camera_id", "spec": CamSpec}]`.** Turns render-doc camera events (`{type: camera, time, shot, subject, camera?, move?}`) into per-frame camera specs: hard cuts between events, moves inside each shot. Legacy names such as `med_<id>`, `cu_<id>`, `two_<a>_<b>`, `ext_wide`, `med_wide` and `insert_*` resolve to shot types and subjects.
- **`apply_camera(cam_obj, spec)`** (bpy). Sets location/rotation (track to target), lens, sensor fit VERTICAL, DOF focus distance and f-stop. Also `ensure_camera(scene, name)`.

### Performance: `starforge/stage/controller.py`, `ik.py` (pure) and `bpy_actor.py`

- **Rotations** are in **actor frame, normalized humanoid convention**: every bone's rest orientation counts as identity in the actor frame, so the same quaternion bends the same way on every avatar, whatever the VRM 0.x/1.0 bone roll. Quaternions are `[w,x,y,z]`.
- **Bone names** are VRM humanoid names: hips, spine, chest, upperChest, neck, head, leftEye, rightEye, leftShoulder, leftUpperArm, leftLowerArm, leftHand, the right-side equivalents, leftUpperLeg, … and finger bones when present.
- **`PerformanceController(actors, doc, *, targets, seed=0, rules=None)`.**
  - `actors`: `[{"id", "mark": {...}, "skeleton": {bone: {"head":[x,y,z] world rest, "tail":[..], "length":f}}}]`.
  - `doc`: the render doc (lines with speaker/start/duration/gesture/look_at/expression; `performance` cues `{actor,gesture,time,hold,intensity}`; `gaze` cues `{actor,target,time}`; `expressions` `{actor,expression,time,until}`).
  - `targets`: `{name: [x,y,z]}`, covering other actors' heads, the camera, the monitor and props.
  - **`.evaluate(t) -> {actor_id: {"bones": {bone: quat}, "root": {"offset":[x,y,z], "yaw_deg":f}, "eyes": {"yaw":rad,"pitch":rad}, "expressions": {name: w}, "blink": w}}`.**
- **Layers.** The controller combines these, in order:
  1. base stance per seat type (standing / stool / desk lean), arms relaxed at the sides (not T-pose);
  2. idle: breathing (chest/upperChest), weight shift (hips sway with counter-rotation), micro head motion, with a different seed per actor;
  3. gestures from a data library (`starforge/stage/data/gestures.json`): keyed poses with anticipation → stroke → hold → recovery, plus spring-damper overshoot and follow-through. Hand-target gestures (point at monitor, hand on desk, slam desk, grab prop) use two-bone IK (`ik.py`);
  4. gaze: target → eyes (fast, saccade) → head (slower) → neck/chest (slowest, partial), with limits and occasional micro-saccades;
  5. talking: speaker head nods/beats synced to line start and emphasis (and viseme energy when available); listener reactions such as nods, gaze to the speaker and small reaction shifts;
  6. blinks: stochastic seeded timing, plus a blink on large gaze shifts.
- **Determinism.** `evaluate(t)` is a pure function of t, so frames can render in any order or in parallel chunks.
- **`two_bone_ik(root, mid, end, target, pole) -> (q_upper, q_lower)`** in `ik.py`.
- **`load_actor(scene, cast_entry, mark) -> StageActor`** (bpy). It imports the VRM through Blender's built-in glTF importer (VRM is glTF), places it at the mark with height normalization (1.85 m × scale) and resolves humanoid bones from the cast's `bone_names`. Methods:
  - `.skeleton()` — the rest skeleton in world space;
  - `.measure()` — `{eye, head_top, chin, hip, shoulder_width}` in world space, for framing;
  - `.apply(pose)` — converts actor-frame normalized rotations to Blender pose-bone rotations via the rest matrices, then applies root offset/yaw and eye bones (or eye look-at morphs);
  - `.set_expressions(weights)` through `starforge.core.expressions.evaluate_morph_targets`.

### Backend: `starforge/render/stage_blender.py`

- **Inputs.** The renderer CLI: `--render-doc --profile --stills|--frames --strict --out`. It also takes `--set <project-relative set json>`; without it, it uses render doc `stage.set` (a path or id resolved under `shows/*/stage/`), else the show's default.
- **Outputs.** `frames/NNNNNN.png`, `report.json`, `render_manifest.json`, `cameras.json`, `expression_trace.json`, and also `performance_trace.json`. The output directory must be new.
- **Wiring.** It builds the set, loads the actors at their marks, measures them, plans lights and the camera track, evaluates the controller per frame and applies visemes and expressions (`starforge.lipsync.playback.sample_visemes`), then renders.
