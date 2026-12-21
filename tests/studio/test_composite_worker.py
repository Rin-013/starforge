"""Graphics compositing off the critical path:

* ``composite_dir`` saves composited PNGs at zlib level 1: the decoded pixels equal a level-6 save.
* ``CompositeWorker`` runs jobs one at a time in submission order on one background thread; ``collect`` returns
  only the finished prefix; a failing job is reported and never stops later jobs.
* Chunked face-safe layouts composited through the worker equal the sequential (between-chunk) result: chunk 2
  continues chunk 1's anchor (``graphics_layout.json``) because chunk 1 always finishes first.

Synthetic frames under the system temp dir; CPU only.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


from starforge.broadcast import composite as C  # noqa: E402

FONT = {"font": "tools/fonts/demo.ttf"}
PRES = {"a": {"name": "Ann", "role": "Host"}}
DOC = {"fps": 10, "stage": {"cast": [{"id": "a"}]}, "overlays": {"graphics": [
    {"type": "lower_third", "time": 0.0, "duration": 2.0, "presenter": "a", "params": {"tag": ""}},
    {"type": "score_card", "time": 0.5, "duration": 0.4, "params": {"data": {
        "title": "Score", "dimensions": [["Skill", 3], ["Timing", 5]], "total": 8, "total_max": 20}}}]}}
SPANS = (("chunk-000-00000-00009", range(0, 10), [0.0, 0.45, 0.45, 1.0]),
         ("chunk-001-00010-00019", range(10, 20), [0.9, 0.0, 1.0, 0.1]))


def make_chunks(base: Path) -> None:
    from PIL import Image
    rng = np.random.default_rng(7)
    for name, frames, box in SPANS:
        d = base / name
        (d / "frames").mkdir(parents=True)
        cams = []
        for n in frames:
            arr = rng.integers(0, 256, (36, 64, 3), dtype=np.uint8)       # noisy, so compression matters
            Image.fromarray(arr).save(d / "frames" / f"{n:05d}.png")
            cams.append({"frame": n, "camera_id": "cu_a", "resolution": [64, 36],
                         "subjects_2d": [{"id": "a", "box": box}]})
        (d / "cameras.json").write_text(json.dumps(cams), encoding="utf-8")


def pixels(d: Path) -> dict:
    from PIL import Image
    out = {}
    for p in sorted(d.rglob("*.png")):
        with Image.open(p) as im:
            out[p.relative_to(d).as_posix()] = np.asarray(im).copy()
    return out


class CompressLevel(unittest.TestCase):
    def test_level_1_pixels_equal_level_6(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "a", Path(td) / "b"
            make_chunks(a)
            shutil.copytree(a, b)
            with mock.patch.object(C, "presenters_for", lambda show, ids: dict(PRES)):
                for name, _f, _b in SPANS:
                    ra = C.composite_dir(a / name, DOC, theme=FONT, compress_level=6)
                    rb = C.composite_dir(b / name, DOC, theme=FONT)                  # default: level 1
                    self.assertEqual({k: v for k, v in ra.items()}, {k: v for k, v in rb.items()})
            self.assertEqual(C.PNG_COMPRESS_LEVEL, 1)
            pa, pb = pixels(a), pixels(b)
            self.assertEqual(sorted(pa), sorted(pb))
            self.assertTrue(any(k.split("/")[1] == "clean_frames" for k in pa))
            for k in pa:
                self.assertTrue(np.array_equal(pa[k], pb[k]), k)
            # the composited frames really changed (and their clean plates did not)
            self.assertFalse(np.array_equal(pa["chunk-000-00000-00009/frames/00005.png"],
                                            pa["chunk-000-00000-00009/clean_frames/00005.png"]))
            for name, _f, _b in SPANS:
                self.assertEqual(json.loads((a / name / C.LAYOUT_FILE).read_text(encoding="utf-8")),
                                 json.loads((b / name / C.LAYOUT_FILE).read_text(encoding="utf-8")))


class Worker(unittest.TestCase):
    def test_strict_order_one_at_a_time(self):
        log, running, lock = [], [0], threading.Lock()

        def fn(out_dir, doc, delay=0.0):
            with lock:
                running[0] += 1
                log.append(("start", out_dir, running[0], threading.current_thread().name))
            time.sleep(delay)
            with lock:
                running[0] -= 1
                log.append(("end", out_dir))
            if out_dir == "boom":
                raise RuntimeError("no font")
            return {"dir": out_dir}

        w = C.CompositeWorker(fn)
        w.submit(0, "c0", {}, delay=0.3)
        w.submit(1, "boom", {}, delay=0.0)
        w.submit(2, "c2", {}, delay=0.0)
        self.assertEqual(w.collect(), [])                    # chunk 0 is still running: nothing finished in order
        self.assertEqual(w.pending, [0, 1, 2])
        with self.assertRaises(ValueError):
            w.submit(2, "again", {})
        got = w.drain()
        self.assertEqual([g[0] for g in got], [0, 1, 2])
        self.assertEqual(got[0][1], {"dir": "c0"})
        self.assertIsNone(got[1][1])
        self.assertIsInstance(got[1][2], RuntimeError)
        self.assertEqual(got[2][1], {"dir": "c2"})
        starts = [e for e in log if e[0] == "start"]
        self.assertEqual([e[1] for e in starts], ["c0", "boom", "c2"])
        self.assertTrue(all(e[2] == 1 for e in starts))      # never two at once
        self.assertTrue(all(e[3] == "starforge-composite" for e in starts))
        self.assertEqual(log, [("start", "c0", 1, "starforge-composite"), ("end", "c0"),
                               ("start", "boom", 1, "starforge-composite"), ("end", "boom"),
                               ("start", "c2", 1, "starforge-composite"), ("end", "c2")])
        self.assertEqual(w.drain(), [])
        with self.assertRaises(RuntimeError):
            w.submit(3, "late", {})

    def test_worker_layouts_equal_sequential(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "seq", Path(td) / "bg"
            make_chunks(a)
            shutil.copytree(a, b)
            with mock.patch.object(C, "presenters_for", lambda show, ids: dict(PRES)):
                seq = [C.composite_dir(a / name, DOC, theme=FONT) for name, _f, _b in SPANS]
                w = C.CompositeWorker()
                for n, (name, _f, _b) in enumerate(SPANS):
                    w.submit(n, b / name, DOC, theme=FONT)
                bg = [r for _n, r, err in w.drain() if err is None]
            self.assertEqual(seq, bg)
            # chunk 2 alone would take lower_left; it continues chunk 1's lower_right in both runs
            self.assertEqual([r["layout"]["0"]["anchor"] for r in bg], ["lower_right", "lower_right"])
            pa, pb = pixels(a), pixels(b)
            self.assertEqual(sorted(pa), sorted(pb))
            for k in pa:
                self.assertTrue(np.array_equal(pa[k], pb[k]), k)


if __name__ == "__main__":
    unittest.main()
