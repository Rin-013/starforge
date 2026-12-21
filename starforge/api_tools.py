"""The tool table: each tool with its AI-facing description, JSON Schema and annotations."""
from __future__ import annotations

from starforge.corridorkey import TOOLS as KEY_TOOLS
from starforge.motion_tools import TOOLS as MOTION_TOOLS
from starforge.motionbricks import TOOLS as WALK_TOOLS

from starforge.api_storyboard import STORYBOARD_LOOKS, STORYBOARD_PANELS


# ------------------------------------------------------------------------------- tool definitions
_PATH = {"type": "string", "description": "Project-relative path inside the studio folder (forward slashes)."}
_AGENT = {"type": "string", "description": "Your agent id (e.g. 'agent:1a2b3c4d'); recorded as "
                                           "provenance.last_editor."}
_BACKEND = {"type": "string", "enum": ["legacy", "stage"],
            "description": "Renderer backend: 'legacy' (production/v3/studio_scene.py) or 'stage' (Stage v2, "
                           "starforge/render/stage_blender.py: modular set, lit actors, framing solver, motivated "
                           "lighting; also writes performance_trace.json). Precedence: this argument > env "
                           "STARFORGE_RENDERER > the show config's stage.renderer > legacy."}
_LEVEL ={"type": "string", "enum": ["schema", "refs", "plan", "preview", "final"], "default": "plan",
          "description": "schema = JSON Schema only; refs = + ids, registry names, time refs, files, replay "
                         "programs; plan = + timing sanity, licence gate, renderer support (default); preview = "
                         "same as plan; final = plan + publish gate: an avatar variant that is not 'approved' in "
                         "its presenter profile (describe -> presenters[].variants) is the error "
                         "E_AVATAR_CANDIDATE_FINAL instead of the warning W_AVATAR_CANDIDATE, and an avatar "
                         "without an approved conformance sidecar (audited licence) is E_AVATAR_UNAPPROVED_FINAL "
                         "instead of W_AVATAR_UNAPPROVED - the same rule as describe avatars[].publish_ok / "
                         "presenters[].variants[].publish_ok. Use final before anything meant for publication."}

TOOLS: dict[str, dict] = {
    "describe": {
        "description": (
            "Discover what the studio has: shows, presenters, avatars (expressions each can really show, licence "
            "status), voices, gestures (with renderer support), canonical expressions, lighting presets, replay "
            "event types, graphics, camera shot types, QA gates, components and tools. Call this FIRST, before "
            "writing or editing a scene, and use only names it lists. Read-only, no side effects, ~0.2 s. "
            "Narrow it with 'section' (e.g. 'gestures') and 'show'; detail='full' adds bone lists and raw "
            "metadata."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "show": {"type": "string", "description": "Registry show id to scope presenters, layouts and show "
                                                      "vocab (see shows[].id)."},
            "section": {"type": "string", "description": "Return only one section, e.g. gestures, expressions, "
                                                         "avatars, lighting_presets, replay, shows, presenters, "
                                                         "voices, components, tools, qa_gates."},
            "detail": {"type": "string", "enum": ["summary", "full"], "default": "summary",
                       "description": "summary (default) trims avatar bone lists and raw metadata."}}},
        "annotations": {"title": "Describe studio capabilities", "readOnlyHint": True, "idempotentHint": True,
                        "openWorldHint": False}},
    "list_assets": {
        "description": (
            "List one kind of asset with optional show scope and text query, e.g. kind='gesture', query='lean'. "
            "Kinds: show, presenter, avatar, voice, gesture, expression, lighting_preset, replay_event, graphic, "
            "transition, set, mark, camera, shot_type, prop, sfx, pose, motion_clip, layout, qa_gate, component, tool, "
            "and scene (scene files under the writable folders, with id, rev and last editor). Cheaper than "
            "describe when you need one list. Read-only."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["kind"], "properties": {
            "kind": {"type": "string", "description": "Asset kind (singular or plural)."},
            "show": {"type": "string", "description": "Registry show id."},
            "query": {"type": "string", "description": "Case-insensitive text filter."}}},
        "annotations": {"title": "List assets", "readOnlyHint": True, "idempotentHint": True, "openWorldHint": False}},
    "get_schema": {
        "description": (
            "Return a published JSON Schema (draft 2020-12) by name: 'scene' (starforge.scene/1, the document "
            "you write), 'rundown' (the assemble_episode input), 'issue', 'visemes', 'avatar', 'capabilities', "
            "'profile' (presenter profile incl. avatar variants), 'storyboard' / 'storyboard_notes' (the storyboard "
            "table and its review notes), or 'issue_codes' (catalogue of every error/warning code with its "
            "meaning). Every field carries a "
            "description; read 'scene' before authoring a scene from scratch. Read-only."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["name"], "properties": {
            "name": {"type": "string", "description": "Schema name, e.g. 'scene'."}}},
        "annotations": {"title": "Get JSON Schema", "readOnlyHint": True, "idempotentHint": True,
                        "openWorldHint": False}},
    "get_scene": {
        "description": (
            "Read a scene file (project-relative 'path'): returns the starforge.scene/1 document as 'scene' plus "
            "its 'rev' (pass it as patch_scene if_rev), 'last_editor' and whether the file is 'writable' by "
            "patch_scene. list_assets kind='scene' lists scene files. Read-only."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["path"],
                         "properties": {"path": _PATH}},
        "annotations": {"title": "Read scene file", "readOnlyHint": True, "idempotentHint": True,
                        "openWorldHint": False}},
    "validate_scene": {
        "description": (
            "Validate a starforge.scene/1 document (inline 'scene' object or project-relative 'path'). Returns "
            "ok/valid plus issues[]: each has a stable code, severity, a JSON Pointer 'path' into the scene, a "
            "message, and when possible did_you_mean and an RFC 6902 'fix'. Errors block rendering; warnings do "
            "not. fix=true applies only auto_fixable fixes IN MEMORY, re-validates, and returns 'patched' and "
            "'fix_patch' (pass fix_patch to patch_scene to save). With 'path' the result also carries the file's "
            "'rev' and 'last_editor' (use get_scene to read the document). Never writes files. Run after every "
            "edit."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "scene": {"type": "object", "description": "The scene document itself (schema starforge.scene/1)."},
            "path": _PATH, "fix": {"type": "boolean", "default": False,
                                   "description": "Apply auto_fixable fixes in memory and re-validate."},
            "level": _LEVEL}},
        "annotations": {"title": "Validate scene", "readOnlyHint": True, "idempotentHint": True,
                        "openWorldHint": False}},
    "patch_scene": {
        "description": (
            "Edit a scene FILE with an RFC 6902 JSON Patch (ops add/remove/replace/move/copy/test, JSON Pointer "
            "paths). Optimistic concurrency: if_rev must equal the file's current 'rev', otherwise nothing is "
            "written and you get E_REV_CONFLICT with current_rev and the current 'scene' (rebase on it, retry). "
            "Read a scene first with get_scene. On success the file is validated, rev is bumped by 1, "
            "provenance.last_editor/updated are set, the previous version is kept as '<file>.rev<N>.bak', and "
            "the write is atomic. Only starforge.scene/1 files under the writable folders (output/ by default) "
            "can be written: anything else gives E_NOT_A_SCENE or E_PATH_PROTECTED, even with force. Refuses to "
            "save a scene with errors unless force=true. dry_run=true validates and returns the result without "
            "writing. Side effect: writes the scene file and a backup."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["path", "patch", "if_rev"],
                         "properties": {
            "path": _PATH,
            "patch": {"type": "array", "description": "RFC 6902 operations, e.g. [{\"op\":\"replace\",\"path\":"
                      "\"/tracks/gestures/0/gesture\",\"value\":\"nod\"}].",
                      "items": {"type": "object", "required": ["op", "path"], "properties": {
                          "op": {"type": "string", "enum": ["add", "remove", "replace", "move", "copy", "test"]},
                          "path": {"type": "string"}, "from": {"type": "string"}, "value": {}}}},
            "if_rev": {"type": "integer", "minimum": 0, "description": "The scene 'rev' you based the patch on."},
            "agent_id": _AGENT,
            "force": {"type": "boolean", "default": False, "description": "Save even if errors remain."},
            "level": _LEVEL,
            "dry_run": {"type": "boolean", "default": False, "description": "Validate only; write nothing."}}},
        "annotations": {"title": "Patch scene file", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "scaffold_scene": {
        "description": (
            "Create a minimal VALID starforge.scene/1 for a show using registry defaults (cast = the show's "
            "presenters with their default avatars and profile voices, show fps/outputs, show lighting preset). "
            "Returns the scene; with 'out' (a .json path under the writable folders, output/ by default) it is "
            "also written there (never overwrites; E_EXISTS if the file exists). A bad scene_id, a duplicate or "
            "unknown cast member, or any validation error returns ok=false and writes nothing. Start new scenes "
            "here, then add lines/tracks via patch_scene."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["show"], "properties": {
            "show": {"type": "string", "description": "Registry show id (describe -> shows[].id)."},
            "cast": {"type": "array", "items": {"type": "string"}, "description": "Presenter ids (default: the "
                                                                                   "show's presenters)."},
            "out": {"type": "string", "description": "Optional project-relative .json path to write (under "
                                                     "output/ unless the studio allows more)."},
            "scene_id": {"type": "string", "description": "Scene id: letters, digits, '_', '-', '.', starting with "
                                                          "a letter or digit."},
            "title": {"type": "string"}, "agent_id": _AGENT}},
        "annotations": {"title": "Scaffold scene", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "lipsync": {
        "description": (
            "Generate per-frame viseme weights (starforge.visemes/1: channels aa ih ou ee oh, line-relative) for "
            "one line's WAV using the pinned offline Rhubarb binary. Pass the transcript in 'text' for better "
            "accuracy. Cached by content hash under output/.starforge/lipsync (cache hit ~0.03 s, miss ~2 s). "
            "Returns the visemes file path, frame_count, duration and backend warnings. Side effect: writes a "
            "cache file."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["wav"], "properties": {
            "wav": _PATH, "text": {"type": "string", "description": "What is said in the WAV."},
            "fps": {"type": "integer", "minimum": 1, "maximum": 240, "default": 24},
            "line_id": {"type": "string", "description": "Scene line id recorded in the output."},
            "refresh": {"type": "boolean", "default": False, "description": "Recompute even when cached."}}},
        "annotations": {"title": "Lip sync a line", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": True, "openWorldHint": False}},
    "trim_scene": {
        "description": (
            "Cut a scene down to a run of its lines and write it as a NEW scene file (never overwrites): pass "
            "from_line and/or to_line (inclusive line ids) or lines=[ids]. Everything anchored on the kept "
            "lines stays (gestures, expressions, gaze, camera locks, sfx, events, markers, lighting moods whose "
            "refs only name kept lines and start inside the window); the rest is dropped and counted. Times "
            "stay on the original program clock, the shot on screen when the window opens is carried in, and "
            "duration = end of the last kept line + tail. audio.mix is kept; plan_shots cuts it to the scene "
            "(W_PLAN_MIX_TRIMMED). Returns path, rev 0, kept_lines, window, dropped, issues. ~0.1 s."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["path", "out"],
                         "properties": {
            "path": {**_PATH, "description": "The scene file to trim (read only)."},
            "out": {**_PATH, "description": "New project-relative .json under output/ (must not exist)."},
            "from_line": {"type": "string", "description": "First line id to keep (default: the first line)."},
            "to_line": {"type": "string", "description": "Last line id to keep, inclusive (default: the last)."},
            "lines": {"type": "array", "items": {"type": "string"},
                      "description": "Explicit line ids to keep (instead of from_line/to_line); scene order is kept."},
            "tail": {"type": "number", "minimum": 0, "maximum": 30, "default": 1.0,
                     "description": "Seconds kept after the last kept line ends."},
            "agent_id": _AGENT}},
        "annotations": {"title": "Trim a scene to some lines", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "import_scene": {
        "description": (
            "Turn a legacy production file into a starforge.scene/1 scene: kind 'v3_timeline' (a build "
            "timeline.json; lines get resolved timing with their audio paths, so plan_performance and run_qa "
            "use real speech timing), 'v3_script' (script_v3.json; timing estimated) or 'replay_program' (a "
            "replay program.json as a one-segment scene); 'auto' detects it. Returns the scene (detail='summary' "
            "leaves it out), its validation issues (plan level; JSON Pointers, did_you_mean, fixes) and timing "
            "'audio' | 'estimated'. With 'out' (project-relative .json under output/) it also writes the scene, "
            "never overwriting; then edit it with patch_scene. Start here when you have a timeline but no scene. "
            "~0.1-0.5 s."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["src"], "properties": {
            "src": {**_PATH, "description": "Project-relative legacy file (timeline.json, script_v3.json or "
                                            "program.json)."},
            "out": {**_PATH, "description": "Optional project-relative .json to write the scene to (under a "
                                            "writable folder such as output/; never overwritten)."},
            "kind": {"type": "string", "enum": ["auto", "v3_timeline", "v3_script", "replay_program"],
                     "default": "auto"},
            "scene_id": {"type": "string", "description": "Scene id (default: derived from the source)."},
            "show": {"type": "string", "description": "Registry show id to stamp on the scene."},
            "agent_id": _AGENT,
            "detail": {"type": "string", "enum": ["full", "summary"], "default": "full",
                       "description": "summary leaves out the scene document."},
            "normalize": {"type": "boolean", "default": True,
                          "description": "Rewrite legacy per-subject camera names (med_<cast id>) as shot "
                                         "type + subject (med_single + <cast id>); same cameras, no W_UNVERIFIED_REF noise."}}},
        "annotations": {"title": "Import a legacy scene", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "plan_performance": {
        "description": (
            "Propose body language for a scene from its speech timing: speaker beat gestures on stressed/long "
            "words and phrase onsets (>= 1 per 6 s of each speaker's speech), head_tilt on questions, listener "
            "nods at sentence ends, listener gaze to the speaker, speaker gaze at line starts, and blinks every "
            "2-6 s off viseme peaks. Never more than beats.max_per_min (30) gestures per minute of a speaker's "
            "own speech at any density, so its output passes run_qa performance.density. Input: inline 'scene' "
            "or project-relative 'path'; lines should carry resolved timing (lines[].timing; import_scene gives "
            "it for a build timeline), otherwise times are estimated (W_PLAN_TIMING_ESTIMATED). Optional "
            "'words' ({line_id: [{word,start,end}]} line-relative, the word-timings format) and 'visemes' "
            "({line_id: starforge.visemes/1 doc or path}, e.g. lipsync output) sharpen it. Every proposed entry "
            "is a normal scene track entry with \"auto\": true; authored entries are never changed, removed or "
            "overlapped, and re-planning replaces only earlier auto entries. Only registry gesture/expression "
            "names are emitted; with 'backend' (a renderer id from describe gestures[].backends) only gestures "
            "that renderer shows are proposed and density is measured on those. Deterministic for a given seed. "
            "Returns 'proposed' ([{track, entry, t, line, "
            "kind, reason}]), 'patch' (RFC 6902; pass it to patch_scene with if_rev=rev to save), 'stats' "
            "(per-speaker gestures_per_6s and max gap, blinks per minute, validation counts) and 'issues'. "
            "apply=true also returns the patched 'scene' IN MEMORY. Issue paths under /tracks point into the "
            "patched scene. Never writes files; ~0.2 s."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "scene": {"type": "object", "description": "The scene document itself (schema starforge.scene/1)."},
            "path": _PATH,
            "apply": {"type": "boolean", "default": False,
                      "description": "Also return the patched scene (in memory; nothing is written)."},
            "seed": {"type": "integer", "default": 0, "description": "Random seed for nods, blinks and gesture "
                                                                     "choice; same seed, same plan."},
            "density": {"type": ["number", "string"], "default": 1.0,
                        "description": "Gesture density multiplier in (0, 3] or 'low' | 'normal' | 'high'. "
                                       "1.0 keeps a gesture at least every 6 s of speech."},
            "include": {"type": "array", "items": {"type": "string", "enum": ["beats", "head_tilts", "nods",
                                                                            "listener_gaze", "speaker_gaze",
                                                                            "blinks"]},
                        "description": "Which kinds to propose (default: all)."},
            "words": {"type": ["object", "string"], "description": "Word timings per line id (line-relative "
                      "seconds), or a project-relative JSON file holding that object."},
            "visemes": {"type": ["object", "array", "string"], "description": "starforge.visemes/1 per line: "
                        "{line_id: document or path}, a list of documents/paths carrying line_id, or a path."},
            "rules": {"type": "object", "description": "PARTIAL overrides deep-merged into performance_rules.json "
                      "(full shape: get_schema name=performance_rules), e.g. {\"nods\": {\"probability\": 0.5}} or "
                      "{\"beats\": {\"gestures\": {\"default\": {\"lean_in\": 3, \"point\": 1}}}} (gesture "
                      "choices are {name: weight > 0} maps per category default|emphatic|question). Wrong types or "
                      "ranges return E_PLAN_RULES_INVALID with a /rules/... path and a fix restoring the default."},
            "backend": {"type": "string", "description": "Renderer id (describe section=gestures -> backends keys, "
                        "e.g. the studio renderer). Only gestures it implements (or partly implements) are "
                        "proposed; stats.speakers[].renderable reports density on those."},
            "replace_auto": {"type": "boolean", "default": True, "description": "Replace earlier auto entries "
                             "(false: keep them; new gestures are spaced around kept auto gestures, but gaze and "
                             "blinks are planned afresh and may repeat)."},
            "detail": {"type": "string", "enum": ["full", "summary"], "default": "full",
                       "description": "summary = stats and issues only (no proposed/patch/scene)."}}},
        "annotations": {"title": "Plan performance", "readOnlyHint": True, "idempotentHint": True,
                        "openWorldHint": False}},
    "assemble_episode": {
        "description": (
            "Assemble EXISTING media into an episode: a starforge.edit rundown (get_schema name='rundown'; a "
            "project-relative rundown.json path or an inline object) of clips, stills and transitions becomes a "
            "loudness-normalised, chaptered H.264/AAC mp4 at 'out' (under output/). It does not render scenes: "
            "scene -> media goes through plan_shots, render_preview and render_final first. validate_only=true "
            "checks the rundown and media (frames, duration) without encoding. Media paths must stay inside the "
            "studio. Never overwrites existing outputs (E_EXISTS). Slow (encodes video) and CPU-heavy. Side "
            "effect: writes <out>, <out>.report.json, <out>.chapters.txt. Does not upload anything; publication "
            "needs human approval."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["rundown"], "properties": {
            "rundown": {"type": ["string", "object"], "description": "Rundown path or object (schema_version 1)."},
            "out": {"type": "string", "description": "Project-relative output .mp4 (required unless validate_only)."},
            "validate_only": {"type": "boolean", "default": False},
            "workers": {"type": "integer", "minimum": 1, "description": "Encoder threads."}}},
        "annotations": {"title": "Assemble episode", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "run_qa": {
        "description": (
            "Check a scene and its media with data-level quality gates (no renderer, no pixels) and get a "
            "starforge.qa/1 report: gates[] each with status pass|warn|fail|skipped, what was measured, the "
            "threshold used, a message and a fix_hint naming the line/actor/file; issues[] carry codes, JSON "
            "Pointers into the scene, and JSON Patch fixes where one exists (pass them to patch_scene); fix_calls "
            "give exact tool calls (e.g. lipsync for a line). Gates: refs.unresolved, timing.overlap, "
            "timing.dead_air, pacing.words_per_minute, performance.density, lipsync.coverage, lipsync.offset "
            "(mouth vs voice: <= 1 frame late, <= 1.5 frames early; unreliable measurements are warnings with no "
            "direction), audio.clipping, audio.loudness (target = assembler report, scene audio, or -16 LUFS +-1, "
            "true peak <= -1 dBTP; it blocks only on 'assembled' or 'mix'; the scene's own pre-master audio.mix "
            "is measured as a warning). Audio/lip-sync gates need lines[].timing.audio "
            "(after the audio stage); visemes are taken from 'visemes' or found in the lipsync cache by WAV hash. "
            "Gates whose inputs are missing are 'skipped' with the reason; if every selected gate is skipped the "
            "report status is 'skipped' (W_QA_NOTHING_MEASURED), never 'pass'. A gate may carry fix_patch (one "
            "combined JSON Patch for patch_scene). Any failed gate returns ok=false, code "
            "E_QA_FAILED with the full report; warnings keep ok=true. describe section=qa_gates lists every gate "
            "(planned pixel/VLM gates included). Read-only; ~0.1-2 s (loudness runs FFmpeg)."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "scene": {"type": "object", "description": "The scene document itself (schema starforge.scene/1)."},
            "path": _PATH,
            "assembled": {"type": "string", "description": "Project-relative assembled episode/clip (e.g. "
                                                           "assemble_episode output .mp4): delivery loudness is "
                                                           "checked on it (blocking)."},
            "mix": {"type": "string", "description": "Project-relative MASTERED mix WAV, checked like delivered "
                                                     "audio (blocking). Without assembled/mix the scene's own "
                                                     "audio.mix is measured as pre-master (warning only)."},
            "gates": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                      "description": "Gate ids or families to run, e.g. [\"lipsync\", \"audio.loudness\"] "
                                     "(omit for every implemented gate; an empty list is E_BAD_ARGUMENT)."},
            "visemes": {"type": "object", "additionalProperties": {"type": "string"},
                        "description": "{line_id: project-relative starforge.visemes/1 file} (default: lipsync "
                                       "cache lookup by the line WAV's sha256)."},
            "thresholds": {"type": "object", "description": "Per-run overrides {gate_id: {key: number}}, e.g. "
                           "{\"timing.dead_air\": {\"max_gap_s\": 2.5}}; keys as in describe section=qa_gates."}}},
        "annotations": {"title": "Run QA gates", "readOnlyHint": True, "idempotentHint": True,
                        "openWorldHint": False}},
    "plan_shots": {
        "description": (
            "Turn a scene into a render doc through cached stages, as a 'plan' job (output/.starforge/jobs/<id>/): "
            "validate -> tts (reuses each line's timing.audio, e.g. from import_scene of a build timeline; "
            "synthesizes missing or text-changed lines with the studio TTS; a missing local TTS model is "
            "E_TTS_FAILED + I_NETWORK_REQUIRED and nothing is launched) -> timing (layout + new mix if lines "
            "changed) -> words (opt-in via stages, offline word timings, studio model + CPU only) -> visemes "
            "(Rhubarb) -> performance "
            "(only if the scene sets plan.auto_performance or stages includes it) -> shots (camera locks, plus "
            "the default shot policy unless tracks.camera.auto='none') -> lighting -> compile (render doc + the "
            "renderer's own preflight). Every stage reports cache hit|miss and seconds; after you patch one line "
            "only that line's tts/words/visemes re-run; a camera-only edit re-runs only shots + compile. "
            "Returns job_id, render_doc and resolved_scene "
            "(project-relative files in the job folder; detail='full' inlines both), render_ready, stages[], "
            "shots[] (t, camera, shot, subject, source lock|policy), issues (paths point into the SCENE, with "
            "remove fixes for gestures the renderer refuses) and estimate {frames, seconds_preview, "
            "seconds_final}. Never edits the scene file. A finished plan whose errors block a strict render "
            "returns ok=false with blocked=true (not a tool failure; MCP isError=false), render_ready_nonstrict, "
            "and fix_patch: every remove-fix as ONE ordered, test-guarded JSON Patch for patch_scene (apply it "
            "whole; separate index-based fixes shift each other). Seconds when cached; minutes when lines need "
            "speech."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "scene": {"type": "object", "description": "The scene document itself (schema starforge.scene/1)."},
            "path": _PATH,
            "profile": {"type": "string", "enum": ["preview", "final"], "default": "preview",
                        "description": "Render doc size: preview 640x360, final 1920x1080."},
            "stages": {"type": "array", "items": {"type": "string", "enum": ["validate", "tts", "timing", "words",
                                                                                "visemes", "performance", "shots",
                                                                                "lighting", "compile"]},
                       "description": "Optional stages to run: words, visemes, performance (core stages always "
                                      "run). Default: visemes, + performance when plan.auto_performance. 'words' "
                                      "is opt-in (faster-whisper on the CPU with the studio model folder only)."},
            "force": {"type": "array", "items": {"type": "string"},
                      "description": "Recompute ignoring the cache and replace the cached result when it differs "
                                     "(the old entry is moved aside, never deleted): stage names, 'all' (every "
                                     "stage except tts), or '<stage>:<line_id>' for tts/words/visemes (e.g. "
                                     "'tts:L3' re-synthesizes one line with its current seed; the result is kept by "
                                     "later plans, also for a line with imported audio). Speech is re-synthesized "
                                     "only when 'tts' or 'tts:<id>' is named. Pocket TTS is deterministic per seed, "
                                     "so for a DIFFERENT take (a retake) set the line's tts_seed instead (3, 6, 9...); "
                                     "an identical forced take is reported as I_TTS_RETAKE_SAME with that fix."},
            "tts": {"type": "string", "enum": ["auto", "reuse", "synthesize"],
                    "description": "Override scene plan.tts: auto (default), reuse (never synthesize), synthesize."},
            "strict": {"type": "boolean", "default": True,
                       "description": "Renderer preflight in strict mode: partial/unimplemented gestures and events "
                                      "are errors (the auto-performance planner then proposes only implemented "
                                      "gestures)."},
            "seed": {"type": "integer", "minimum": 0, "description": "Seed for auto-performance variation "
                                                                     "(default scene plan.seed or 0). TTS takes use "
                                                                     "lines[].tts_seed, else scene plan.tts_seed, so "
                                                                     "changing this never re-synthesizes speech."},
            "wait": {"type": "boolean", "default": True,
                     "description": "false: return the job_id at once and run in the background (poll job_status)."},
            "detail": {"type": "string", "enum": ["summary", "full"], "default": "summary",
                       "description": "full inlines the render doc and resolved scene and lists every shot."},
            "backend": {**_BACKEND, "description": "Render backend the doc is compiled for: tracks it cannot play "
                                                   "(legacy: expression/gaze/motion tracks, lighting presets and "
                                                   "moods, data-driven props) are omitted with W_BACKEND_UNSUPPORTED "
                                                   "warnings, and its own preflight decides render_ready. "
                                                   "Precedence: this argument > env STARFORGE_RENDERER > the "
                                                   "show config's stage.renderer > legacy."},
            "agent_id": _AGENT}},
        "annotations": {"title": "Plan shots (scene -> render doc)", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": True, "openWorldHint": False}},
    "render_preview": {
        "description": (
            "Render preview stills or a short frame range of a scene with the studio Blender renderer, as a "
            "'render_preview' job. Pass job_id (a finished plan_shots job) or scene/path (planned first; cached "
            "stages make that fast) and exactly one of stills=[seconds, ...] (<= 12) or frames=[first, last] "
            "(global frame indices, <= 240 frames), always at the preview profile (640x360; full quality is "
            "render_final). A job_id whose scene file was patched since that plan is refused (E_PLAN_STALE). "
            "The renderer's preflight runs first in Python (nothing is "
            "launched when it refuses). Blender runs only while holding the studio GPU lock "
            "(output/.starforge/gpu.lock; one render at a time; E_GPU_BUSY if it stays busy for gpu_wait "
            "seconds). Output: output/.starforge/renders/<job_id>/ (never reused). Returns pngs[], a labelled "
            "contact_sheet PNG, per-frame metadata (time, camera, speakers, expression weights) and the "
            "render_manifest summary with renderer warnings/errors. A few seconds for a handful of stills. "
            "cancel_job stops it, also while this call waits."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "scene": {"type": "object", "description": "The scene document itself (schema starforge.scene/1)."},
            "path": _PATH,
            "job_id": {"type": "string", "description": "A finished plan_shots job id (instead of scene/path)."},
            "stills": {"type": "array", "items": {"type": "number", "minimum": 0},
                       "description": "Program times in seconds, rounded to frames."},
            "frames": {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 2, "maxItems": 2,
                       "description": "[first, last] inclusive global frame indices."},
            "profile": {"type": "string", "enum": ["preview"], "default": "preview",
                        "description": "Always 'preview' (640x360). Full quality: render_final."},
            "strict": {"type": "boolean", "default": True, "description": "Renderer --strict (refuse partial "
                                                                          "gestures/unimplemented events)."},
            "wait": {"type": "boolean", "default": True, "description": "false: return the job_id at once."},
            "gpu_wait": {"type": "number", "minimum": 0, "default": 600,
                         "description": "Seconds to wait for the GPU lock."},
            "backend": _BACKEND,
            "agent_id": _AGENT}},
        "annotations": {"title": "Render preview", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "render_final": {
        "description": (
            "Final-quality render (1920x1080) of a whole scene or a frame range, in frame chunks rendered one "
            "after another under the GPU lock, as a 'render_final' job. Refuses (E_RENDER_FINAL_BLOCKED) when "
            "validate_scene level='final' has errors - e.g. an avatar variant that is not human-approved or has "
            "no audited licence - and when the plan is not render-ready. Output goes to the show's output_root "
            "(<output_root>/renders/<scene_id>/<job_id>/chunk-NNN-A-B/) or output/.starforge/renders/. It never "
            "publishes, uploads or records approval: publication needs a human approval record no tool writes. "
            "Long (minutes to hours): use wait=false and poll job_status; cancel_job stops it (also while a "
            "wait=true call is still running). A job_id whose scene file was patched since is refused "
            "(E_PLAN_STALE)."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "scene": {"type": "object", "description": "The scene document itself (schema starforge.scene/1)."},
            "path": _PATH,
            "job_id": {"type": "string", "description": "A plan_shots job id; its scene snapshot is re-planned at "
                                                        "the final profile."},
            "frames": {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 2, "maxItems": 2,
                       "description": "[first, last] inclusive; default the whole scene."},
            "chunk_frames": {"type": "integer", "minimum": 1, "description": "Frames per Blender run (default 480)."},
            "strict": {"type": "boolean", "default": True, "description": "Renderer --strict."},
            "wait": {"type": "boolean", "default": True, "description": "false: return the job_id at once."},
            "gpu_wait": {"type": "number", "minimum": 0, "default": 1800,
                         "description": "Seconds to wait for the GPU lock per chunk."},
            "background_composite": {"type": "boolean", "default": False,
                                     "description": "Composite each chunk's graphics on one ordered background "
                                                    "worker while the next chunk renders (same pixels)."},
            "backend": _BACKEND,
            "agent_id": _AGENT}},
        "annotations": {"title": "Render final", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "inspect_render": {
        "description": (
            "Look at a render: mode='contact_sheet' writes a labelled PNG grid (time, frame, camera, who is "
            "speaking) under <render_dir>/inspect/ (never overwrites) and returns its path plus per-frame "
            "metadata from cameras.json and expression_trace.json (camera id, lens, active lines, speakers, top "
            "expression weights per actor). mode='frame' with at=<seconds> returns the nearest rendered frame's "
            "PNG and metadata. Pass job_id (a render_preview/render_final job) or render_dir (a renderer output "
            "folder under output/). mode='vlm' is planned. CPU only, ~1 s."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "job_id": {"type": "string", "description": "A render_preview or render_final job id."},
            "render_dir": {"type": "string", "description": "Project-relative renderer output folder."},
            "mode": {"type": "string", "enum": ["contact_sheet", "frame", "vlm"], "default": "contact_sheet",
                     "description": "contact_sheet | frame | vlm (planned)."},
            "at": {"type": "number", "minimum": 0, "description": "Seconds (mode='frame')."},
            "max_frames": {"type": "integer", "minimum": 1, "maximum": 400, "default": 48,
                           "description": "Most thumbnails on the sheet (evenly sampled)."},
            "columns": {"type": "integer", "minimum": 1, "maximum": 12, "default": 4,
                        "description": "Thumbnails per row."}}},
        "annotations": {"title": "Inspect render", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "storyboard": {
        "description": (
            "Storyboard a scene so its shots are approved BEFORE the shot list goes to render_final. Plans the scene "
            "for the stage backend (cached plan_shots), then builds a shot table (schema 'storyboard', "
            "starforge.storyboard/1: shot number, start/end/duration, shot type + subjects, the camera move read "
            "from the stage camera planner - static/float/push_in/truck/pan/arc/crane/zoom with start and end "
            "CamSpecs - speaker + line excerpt, gestures, broadcast graphics with their measured screen rectangles, "
            "replay inserts, scene_lock = the tracks.camera.locks index behind the shot). Panels: panels='render' "
            "(default) renders fast Workbench clay + outline stills of the stage backend's own set, poses and "
            "camera (starforge/render/stage_storyboard.py, under the GPU lock; one panel per static shot, start + "
            "end for a moving shot; well under 1 s per panel plus ~6 s scene setup), cached by content hash under "
            "output/.starforge/cache/storyboard/ so a re-run renders only changed panels; panels='schematic' draws "
            "projected line drawings without Blender. pages=true writes 1920x1080 pages (shot list + 3x2 "
            "captioned panels with move arrows, labelled graphic boxes and replay badges) and storyboard.pdf; "
            "animatic=true writes animatic.mp4 (panels held for their shot durations, start->end dissolve on "
            "moves, burned-in timecode + shot id, the scene's voice mix). Review loop: pass notes= a "
            "storyboard_notes/1 document (get_schema storyboard_notes) - per shot {shot, note, status, patch: RFC "
            "6902 ops against the SCENE} with if_rev; the patches are applied in ONE patch_scene call "
            "(E_REV_CONFLICT if the scene moved on), the scene is re-planned and only affected panels re-render; "
            "review.json records every note. Output: a NEW folder (out, else output/.starforge/storyboards/"
            "<scene>-<stamp>/) with storyboard.json, panels/, pages/, storyboard.pdf, animatic.mp4. Runs as a "
            "'storyboard' job (wait=false returns the job_id; cancel_job stops it)."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "scene": {"type": ["object", "string"], "description": "The scene document, or a project-relative scene "
                                                                   "path (same as 'path')."},
            "path": _PATH,
            "job_id": {"type": "string", "description": "A finished plan_shots job id (instead of scene/path); "
                                                        "plan with backend='stage' for exact cameras."},
            "out": {"type": "string", "description": "New project-relative output folder under output/ (never "
                                                     "overwritten). Default output/.starforge/storyboards/..."},
            "pages": {"type": "boolean", "default": True, "description": "Write page PNGs and storyboard.pdf."},
            "animatic": {"type": "boolean", "default": True, "description": "Write animatic.mp4 with the voice mix."},
            "panels": {"type": "string", "enum": list(STORYBOARD_PANELS), "default": "render",
                       "description": "render = Blender clay panels (cached); schematic = no Blender."},
            "look": {"type": "string", "enum": list(STORYBOARD_LOOKS), "default": "clay",
                     "description": "clay = tinted clay + outline (default); texture = avatar textures + outline."},
            "notes": {"type": ["object", "string", "array"],
                      "description": "storyboard_notes/1 document (object, JSON text or project-relative file) to "
                                     "apply before re-storyboarding."},
            "wait": {"type": "boolean", "default": True, "description": "false: return the job_id at once."},
            "gpu_wait": {"type": "number", "minimum": 0, "default": 600,
                         "description": "Seconds to wait for the GPU lock."},
            "detail": {"type": "string", "enum": ["summary", "full"], "default": "summary",
                       "description": "full returns the whole storyboard.json as 'shots'."},
            "agent_id": _AGENT}},
        "annotations": {"title": "Storyboard", "readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False}},
    "job_status": {
        "description": (
            "State of a job: status queued|running|done|failed|cancelled, per-stage reports (cache hit/miss, "
            "seconds), result and issues, plus the full record as 'job'. A running job whose process died is "
            "reported failed (E_JOB_ABANDONED, listing any child process still running; only cancel_job "
            "terminates it). Never kills anything."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["job_id"], "properties": {
            "job_id": {"type": "string", "description": "Job id from plan_shots / render_* / list_jobs."}}},
        "annotations": {"title": "Job status", "readOnlyHint": True, "idempotentHint": True, "openWorldHint": False}},
    "list_jobs": {
        "description": (
            "Recent jobs, newest first (id, kind, status, scene_id, scene_rev, created), filtered by kind "
            "(plan|render_preview|render_final|assemble|storyboard|key), status and scene_id; also reports the GPU lock holder "
            "(gpu.locked, holder, stale, orphan_child). Read-only: never kills anything."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {
            "kind": {"type": "string", "enum": ["plan", "render_preview", "render_final", "assemble", "storyboard", "key"],
                     "description": "Job kind filter."},
            "status": {"type": "string", "enum": ["queued", "running", "done", "failed", "cancelled"],
                       "description": "Status filter."},
            "scene_id": {"type": "string", "description": "Scene id filter."},
            "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 20,
                      "description": "Most jobs returned."}}},
        "annotations": {"title": "List jobs", "readOnlyHint": True, "idempotentHint": True, "openWorldHint": False}},
    "cancel_job": {
        "description": (
            "Cancel a queued or running job: its subprocesses (Blender, TTS) are terminated, the GPU lock is "
            "released and the job is marked cancelled. Partial outputs are kept. Works while another call is "
            "still waiting on that job. A finished job is left as is, except that an abandoned job's orphaned "
            "child processes (still verifiably the ones it launched) are terminated."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["job_id"], "properties": {
            "job_id": {"type": "string", "description": "The job to cancel."}}},
        "annotations": {"title": "Cancel job", "readOnlyHint": False, "destructiveHint": True,
                        "idempotentHint": True, "openWorldHint": False}},
    "doctor": {
        "description": (
            "Report what this machine can run: Python interpreter, required/optional packages, Rhubarb binary and "
            "sha256, Blender and FFmpeg on PATH, VRM add-on, local VLM server, whisper models, and which "
            "components need a one-time network fetch. Use it when a tool reports a runtime error. Read-only."),
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {}},
        "annotations": {"title": "Studio doctor", "readOnlyHint": True, "idempotentHint": True,
                        "openWorldHint": False}},
    **MOTION_TOOLS,
    **WALK_TOOLS,
    **KEY_TOOLS,
}
