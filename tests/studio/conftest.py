"""The studio tests run on a small invented project: a fresh copy in a temporary folder for every test process, so
nothing is written into the repository and processes that run at once share no state folder, lock or job list."""
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))   # hermetic, sample and the test modules that share helpers

import sample  # noqa: E402

if "starforge.project" in sys.modules:
    raise RuntimeError("starforge was imported before tests/studio chose its project; run tests/studio in its own process")
PROJECT = Path(tempfile.mkdtemp(prefix="starforge-studio-")).resolve() / "project"
os.environ["STARFORGE_PROJECT"] = str(PROJECT)
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(HERE.parents[1]), os.environ.get("PYTHONPATH")]))   # child processes
# A test that wants the project's renderer or show vocabulary names it; no other test reads one by accident.
os.environ["STARFORGE_STUDIO_VOCAB"] = os.environ["STARFORGE_SHOW_VOCAB"] = "none"
sample.build(PROJECT)
