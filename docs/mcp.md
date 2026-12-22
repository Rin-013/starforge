# Driving Starforge from an AI agent

Everything an agent does goes through one tool table (`starforge.api.TOOLS`, written in `starforge/api_tools.py`). Two doors open onto it:

- **MCP**, over stdio, no SDK needed: `python -m starforge mcp`
- **Command line**: `python -m starforge call <tool> '{...}' --json` runs any tool with the same arguments and result
  (a file or `-` for stdin works too); the common ones also have their own commands, see `python -m starforge --help`

## Which project

The engine is installed once; a project is a folder with `shows/registry.json`. Starforge uses `STARFORGE_PROJECT`
if set, else the nearest such folder at or above the working directory. All paths in tool arguments are relative to
the project, and agents can write only under its `output/` (more folders: `starforge.writable_dirs` in the registry).

## Registering the server

```json
{
  "mcpServers": {
    "starforge": {
      "command": "python",
      "args": ["-m", "starforge", "mcp"],
      "env": { "STARFORGE_PROJECT": "/path/to/project" }
    }
  }
}
```

Clients configured in TOML take the same command, arguments and environment. Long renders: call `render_final` with
`wait=false` and poll `job_status`; one job at a time holds a graphics card.

## The usual order

`describe` (what this project offers) → `scaffold_scene` → `patch_scene` / `validate_scene` until it is clean →
`plan_shots` → `storyboard` → `render_preview` → `inspect_render`, `run_qa` → `render_final` → `assemble_episode`.

Body motion: `make_motion` writes a clip (from key poses, or from a recorded `.bvh` fitted to an avatar), `check_motion`
plays it on the avatar without rendering and returns measurements, warnings with their times and a picture of the figure
from the front, the side and above, and a cue in `/tracks/motion` plays it in the scene. `make_walk` walks an avatar
through a list of places (metres right and forward, which way to face, walk through or stop) and returns the same report.

`make_walk` needs NVIDIA's MotionBricks under the project's `external/MotionBricks`: the source (with
`git lfs pull --include "tools/onnx/assets/*"`), the weights
(`hf download nvidia/MotionBricks --include "soma/*" --local-dir checkpoints/MotionBricks`) and a virtualenv `venv` with
numpy, torch and safetensors. It runs on a graphics card (0.9 GB of its memory in use, up to 1.1 GB set aside) or, much
slower, without one.

Every result has `ok`. A failure carries `issues`: a code, the JSON path it is about, a message and, where one is
known, a patch that fixes it. `doctor` says what is missing on the machine.
