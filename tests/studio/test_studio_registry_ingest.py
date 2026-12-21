"""Studio registry (both shows load, outputs are namespaced) and ingest rights records (offline)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from starforge.project import ENGINE

from starforge.registry import shows as registry  # noqa: E402
from starforge.ingest.ytdlp import ID_RE, rights_record  # noqa: E402
import starforge  # noqa: E402


class TestRegistry(unittest.TestCase):
    def test_both_shows_load_with_shared_presenters(self):
        self.assertEqual(set(registry.show_ids()), {"demo_show", "demo_sports"})
        sf, demo_sports = registry.cast("demo_show"), registry.cast("demo_sports")
        self.assertEqual([p["id"] for p in sf], [p["id"] for p in demo_sports])
        self.assertEqual({p["role"] for p in demo_sports}, {"Commentator", "Tactics", "Statistics"})
        # same canonical voice/avatar in both shows
        self.assertEqual(sf[0]["voice"], demo_sports[0]["voice"])
        self.assertEqual(sf[0]["avatar"], demo_sports[0]["avatar"])

    def test_output_namespaces_differ_and_never_reuse(self):
        a = registry.output_dir("demo_sports", "selftest", stamp="x", create=False)
        s = registry.output_dir("demo_show", "selftest", stamp="x", create=False)
        self.assertNotEqual(a, s)
        self.assertIn("demo_sports", a.parts)

    def test_engine_components_resolve(self):
        for name in starforge.COMPONENTS:
            self.assertIsNotNone(starforge.component(name))
            self.assertTrue(starforge.component_path(name).exists(), name)

    def test_shared_engine_code_names_no_show(self):
        for py in (ENGINE).rglob("*.py"):
            text = py.read_text(encoding="utf-8").lower()
            for banned in ("demo show", "demo_show", '"demo_sports"', "'demo_sports'"):
                self.assertNotIn(banned, text, f"{py} mentions {banned}")


class TestRightsRecord(unittest.TestCase):
    INFO = {"extractor_key": "Youtube", "webpage_url": "https://www.youtube.com/watch?v=abc123", "id": "abc123",
            "title": "Unbelievable play", "uploader": "SomeCreator", "uploader_url": "https://youtube.com/@some",
            "upload_date": "20261101", "duration": 300, "license": "Creative Commons Attribution license (reuse allowed)"}

    def test_record_fields(self):
        rec = rights_record(self.INFO, clip_id="wall-incident-001", section=(61.5, 95.0),
                            files={"clip": {"path": "x", "sha256": "0" * 64}})
        self.assertTrue(rec["source"]["creative_commons"])
        self.assertEqual(rec["review_status"], "unreviewed")
        self.assertEqual(rec["section"], {"start": 61.5, "end": 95.0})
        self.assertIn("SomeCreator", rec["credit_line"])
        std = rights_record({**self.INFO, "license": None}, clip_id="x-001", section=None, files={})
        self.assertFalse(std["source"]["creative_commons"])

    def test_clip_id_rules(self):
        self.assertTrue(ID_RE.match("wall-incident-001"))
        self.assertFalse(ID_RE.match("Bad Id"))
        self.assertFalse(ID_RE.match("../escape"))


if __name__ == "__main__":
    unittest.main()
