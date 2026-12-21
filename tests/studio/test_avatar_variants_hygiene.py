"""Avatar variants (profile schema, registry resolution, final-render gate) and engine hygiene
(score-card scale from data, graphic/studio payload validation, ingest --show-dir, font fallback).
Offline, no GPU, no network."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import unittest
import uuid
from pathlib import Path

import jsonschema
import numpy as np

from starforge.project import ENGINE, ROOT

from starforge.registry import shows as show_registry  # noqa: E402
from starforge import api, cli  # noqa: E402
from starforge.registry import avatars, describe  # noqa: E402
from starforge.replay.timeline import ValidationError, validate_events  # noqa: E402
from starforge.validate import LEVELS, apply_fixes, catalogue, validate_scene  # noqa: E402
from starforge.validate.issues import problem_pointer  # noqa: E402

import hermetic  # noqa: E402

FIX = ROOT / "fixtures"
SCHEMAS = ENGINE / "schemas"
CACHE = ROOT / "output" / ".starforge" / "avatars"

# Hermetic presenters (env STARFORGE_PRESENTERS_DIR + the loose-avatar scan pin, see hermetic.py): the registry and
# final-gate tests below are about engine behaviour, so they read fixture profiles with exactly one approved variant
# v1 per presenter, whatever variants are registered (as candidates or approved) in presenters/*/profile.json.
# Only TestProfileSchemaAndMigration reads the live profiles on purpose: it checks the project's own data.
_PIN = hermetic.pin(presenters="baseline")


def setUpModule():
    _PIN.start()


def tearDownModule():
    _PIN.stop()


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


class _Caps:
    doc = None

    @classmethod
    def get(cls) -> dict:
        if cls.doc is None:
            cls.doc = describe(cache_dir=CACHE)
        return copy.deepcopy(cls.doc)


def _profiles() -> dict[str, dict]:
    """The live presenter profiles (studio data hygiene only)."""
    return {pid: show_registry.presenter(pid) for pid in show_registry.registry()["presenters"]}


def _fixture_profiles() -> dict[str, dict]:
    """The pinned fixture profiles, the same ones describe() reads under the module pin."""
    base = hermetic.presenters_dir("baseline")
    return {d.name: load(d / "profile.json") for d in sorted(base.iterdir()) if (d / "profile.json").is_file()}


def _with_status(caps: dict, pid: str, status: str | None, *, extra_approved: str | None = None) -> dict:
    """caps with presenter pid's default variant set to ``status`` (and optionally another approved one)."""
    pres = next(p for p in caps["presenters"] if p["id"] == pid)
    var = next(v for v in pres["variants"].values() if v["default"])
    var["status"] = status
    if extra_approved:
        pres["variants"][extra_approved] = {"avatar": f"{pid}@{extra_approved}", "vrm": var["vrm"],
                                            "status": "approved", "default": False}
    return caps


# ------------------------------------------------------------------------------------- profiles
class TestProfileSchemaAndMigration(unittest.TestCase):
    def test_profiles_match_schema_and_mirror_default(self):
        schema = load(SCHEMAS / "profile.schema.json")
        jsonschema.Draft202012Validator.check_schema(schema)
        fixtures = {f"{name}/{pid}": prof for name in hermetic.PRESENTER_SETS
                    for pid, prof in {d.name: load(d / "profile.json")
                                      for d in hermetic.presenters_dir(name).iterdir()}.items()}
        self.assertEqual({k.split("/")[0] for k in fixtures}, set(hermetic.PRESENTER_SETS))
        for pid, prof in {**_profiles(), **fixtures}.items():
            jsonschema.validate(prof, schema)
            av = prof["avatar"]
            default = av["variants"][av["default"]]
            self.assertEqual((av["vrm"], av["licence"]), (default["vrm"], default["licence"]), pid)
            self.assertEqual(avatars.profile_issues(av), [], pid)
            for spec in av["variants"].values():
                self.assertTrue((ROOT / spec["vrm"]).is_file(), spec["vrm"])

    def test_old_readers_still_see_avatar_vrm(self):
        for sid in show_registry.show_ids():
            for member in show_registry.cast(sid):
                self.assertTrue(member["avatar"]["vrm"].endswith(".vrm"))

    def test_schema_examples_and_legacy_form_validate(self):
        schema = load(SCHEMAS / "profile.schema.json")
        for ex in schema["examples"]:
            jsonschema.validate(ex, schema)
        legacy = {"schema_version": 1, "id": "host_x", "name": "X", "avatar": {"vrm": "a/b.vrm", "licence": "CC0"}}
        jsonschema.validate(legacy, schema)
        bad = copy.deepcopy(schema["examples"][0])
        bad["avatar"]["variants"]["v2"]["status"] = "maybe"
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(bad, schema)

    def test_get_schema_serves_profile(self):
        r = api.get_schema("profile")
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["id"], "starforge://schema/profile")
        self.assertIn("profile", api.schema_names())

    def test_profile_issues(self):
        good = {"vrm": "a.vrm", "licence": "CC0", "default": "v1",
                "variants": {"v1": {"vrm": "a.vrm", "licence": "CC0", "status": "approved"}}}
        self.assertEqual(avatars.profile_issues(good), [])
        stale = copy.deepcopy(good)
        stale["vrm"] = "old.vrm"
        iss = avatars.profile_issues(stale)
        self.assertEqual([(i["code"], i["path"]) for i in iss], [("W_AVATAR_MIRROR_STALE", "/avatar/vrm")])
        self.assertEqual(iss[0]["fix"], [{"op": "replace", "path": "/avatar/vrm", "value": "a.vrm"}])
        self.assertTrue(iss[0]["auto_fixable"])
        bad = copy.deepcopy(good)
        bad["default"] = "v9"
        bad["variants"]["v1"]["status"] = "aproved"
        got = {i["path"]: i for i in avatars.profile_issues(bad)}
        self.assertEqual(got["/avatar/variants/v1/status"]["did_you_mean"], ["approved"])
        self.assertEqual(got["/avatar/default"]["fix"][0]["value"], "v1")
        self.assertTrue(all(i["code"] == "E_PROFILE_AVATAR" for i in got.values()))
        cat = catalogue()
        for code in ("E_PROFILE_AVATAR", "W_AVATAR_MIRROR_STALE", "E_AVATAR_CANDIDATE_FINAL", "W_AVATAR_CANDIDATE"):
            self.assertIn(code, cat)


# ------------------------------------------------------------------------------------- registry
class TestRegistryVariants(unittest.TestCase):
    def test_resolve_ref(self):
        profiles = _fixture_profiles()
        pid = next(iter(profiles))
        rec, iss = avatars.resolve_ref(f"{pid}@v1", profiles)
        self.assertEqual(iss, [])
        self.assertEqual((rec["id"], rec["variant"], rec["status"], rec["default"]), (f"{pid}@v1", "v1", "approved", True))
        bare, _ = avatars.resolve_ref(pid, profiles)
        self.assertEqual(bare["id"], f"{pid}@v1")
        none, iss = avatars.resolve_ref(f"{pid}@v9", profiles, pointer="/cast/0/avatar")
        self.assertIsNone(none)
        self.assertEqual(iss[0]["code"], "E_UNKNOWN_AVATAR")
        self.assertEqual(iss[0]["fix"], [{"op": "replace", "path": "/cast/0/avatar", "value": f"{pid}@v1"}])
        self.assertIsNone(avatars.parse_ref("shared_assets/x.vrm"))

    def test_legacy_profile_form(self):
        default, variants = avatars.profile_variants({"vrm": "a.vrm", "licence": "CC0"})
        self.assertEqual(default, "v1")
        self.assertEqual(avatars.variant_status(variants["v1"]), "unverified")
        prof = {"host_x": {"avatar": {"default": "v2", "vrm": "b.vrm", "variants": {
            "v1": {"vrm": "a.vrm", "status": "approved"}, "v2": {"vrm": "b.vrm", "status": "candidate"}}}}}
        rec, _ = avatars.resolve_ref("host_x", prof)
        self.assertEqual((rec["variant"], rec["status"]), ("v2", "candidate"))

    def test_describe_lists_variants(self):
        caps = _Caps.get()
        schema = load(SCHEMAS / "capabilities.schema.json")
        pres_schema = {"$defs": schema["$defs"], **schema["$defs"]["presenter"]}
        for p in caps["presenters"]:
            jsonschema.validate(p, pres_schema)
            self.assertEqual(set(p["variants"]), set(p["avatar_variants"]))
            default = [v for v in p["variants"].values() if v["default"]]
            self.assertEqual([v["avatar"] for v in default], [p["avatar"]])
            self.assertEqual(default[0]["status"], "approved")
        reg = [a for a in caps["avatars"] if a["registered"]]
        self.assertTrue(reg)
        self.assertTrue(all(a["profile_status"] == "approved" for a in reg))
        self.assertFalse([i for i in caps["issues"] if i["code"] in ("E_PROFILE_AVATAR", "W_AVATAR_MIRROR_STALE")])


# ------------------------------------------------------------------------------------- final gate
class TestFinalGate(unittest.TestCase):
    def setUp(self):
        self.doc = load(FIX / "scene_min.json")
        self.pid = self.doc["cast"][0].get("presenter") or self.doc["cast"][0]["id"]

    def codes(self, level, caps):
        return [(i.code, i.path) for i in validate_scene(self.doc, level=level, registry=caps)]

    def test_levels(self):
        self.assertEqual(LEVELS, ("schema", "refs", "plan", "preview", "final"))
        self.assertEqual(api.TOOLS["validate_scene"]["input_schema"]["properties"]["level"]["enum"], list(LEVELS))

    def test_approved_variants_pass_final(self):
        got = self.codes("final", _Caps.get())
        self.assertFalse([c for c in got if c[0] in ("E_AVATAR_CANDIDATE_FINAL", "W_AVATAR_CANDIDATE")])

    def test_candidate_warns_in_preview_and_blocks_final(self):
        for status in ("candidate", None):
            caps = _with_status(_Caps.get(), self.pid, status, extra_approved="v0")
            for lv in ("plan", "preview"):
                got = self.codes(lv, caps)
                self.assertIn(("W_AVATAR_CANDIDATE", "/cast/0/avatar"), got, (status, lv))
                self.assertNotIn(("E_AVATAR_CANDIDATE_FINAL", "/cast/0/avatar"), got)
            iss = [i.to_dict() for i in validate_scene(self.doc, level="final", registry=caps)
                   if i.code == "E_AVATAR_CANDIDATE_FINAL"]
            self.assertEqual([i["path"] for i in iss], ["/cast/0/avatar"])
            self.assertEqual(iss[0]["severity"], "error")
            self.assertEqual(iss[0]["did_you_mean"], [f"{self.pid}@v0"])
            self.assertEqual(iss[0]["fix"], [{"op": "add", "path": "/cast/0/avatar", "value": f"{self.pid}@v0"}])
            self.assertFalse(iss[0]["auto_fixable"])  # swapping a look needs a human/agent decision
            patched, applied, _ = apply_fixes(self.doc, iss, only_auto=False)
            self.assertEqual(patched["cast"][0]["avatar"], f"{self.pid}@v0")

    def test_default_avatar_from_presenter_is_gated(self):
        caps = _with_status(_Caps.get(), self.pid, "candidate")
        self.doc["cast"][0].pop("avatar")
        self.assertIn(("E_AVATAR_CANDIDATE_FINAL", "/cast/0/avatar"), self.codes("final", caps))

    def test_rejected_variant_is_an_error_everywhere(self):
        caps = _with_status(_Caps.get(), self.pid, "rejected")
        self.assertIn(("E_AVATAR_REJECTED", "/cast/0/avatar"), self.codes("preview", caps))

    def test_unapproved_conformance_sidecar_blocks_final_only(self):
        """One publish rule: an avatar without an approved conformance sidecar is a warning in
        previews and the error E_AVATAR_UNAPPROVED_FINAL at level 'final'; describe lists it as a blocker."""
        caps = _Caps.get()
        aid = self.doc["cast"][0]["avatar"]
        rec = next(a for a in caps["avatars"] if a["id"] == aid)
        rec["status"] = "unverified"
        self.assertIn(("W_AVATAR_UNAPPROVED", "/cast/0/avatar"), self.codes("preview", caps))
        self.assertNotIn("E_AVATAR_UNAPPROVED_FINAL", [c for c, _ in self.codes("preview", caps)])
        self.assertIn(("E_AVATAR_UNAPPROVED_FINAL", "/cast/0/avatar"), self.codes("final", caps))
        rec["status"] = "approved"
        got = [c for c, p in self.codes("final", caps) if p == "/cast/0/avatar"]
        self.assertNotIn("E_AVATAR_UNAPPROVED_FINAL", got)
        self.assertNotIn("W_AVATAR_UNAPPROVED", got)
        live = describe(cache_dir=CACHE)
        for a in live["avatars"]:
            if a.get("exists") and a["status"] != "approved":
                self.assertFalse(a["publish_ok"])
                self.assertTrue(any("E_AVATAR_UNAPPROVED_FINAL" in b for b in a["publish_blockers"]), a)

    def test_bare_presenter_ref_is_its_default_variant(self):
        """avatars.resolve_ref documents '<presenter>' = default variant; the validator now agrees."""
        caps = _Caps.get()
        default = next(p for p in caps["presenters"] if p["id"] == self.pid)["avatar"]
        self.doc["cast"][0]["avatar"] = self.pid
        got = self.codes("preview", caps)
        self.assertNotIn("E_UNKNOWN_AVATAR", [c for c, _ in got])
        self.assertNotIn("W_AVATAR_ALIAS", [c for c, _ in got])
        rec, issues = avatars.resolve_ref(self.pid, _fixture_profiles())
        self.assertEqual((rec or {}).get("id"), default, issues)
        self.doc["cast"][0]["avatar"] = self.pid + "@v99"
        self.assertIn("E_UNKNOWN_AVATAR", [c for c, _ in self.codes("preview", caps)])

    def test_unregistered_vrm_blocks_final(self):
        self.doc["cast"][0]["avatar"] = "shared_assets/avatars/not_registered_anywhere.vrm"
        caps = _Caps.get()
        self.assertNotIn("E_AVATAR_CANDIDATE_FINAL", [c for c, _ in self.codes("preview", caps)])
        self.assertIn(("E_AVATAR_CANDIDATE_FINAL", "/cast/0/avatar"), self.codes("final", caps))

    def test_api_and_cli_accept_final(self):
        r = api.validate_scene(self.doc, level="final")
        self.assertEqual(r["level"], "final")
        # the only final-level errors are the publish gate's (no audited conformance sidecars exist yet)
        errs = {i["code"] for i in r["issues"] if i["severity"] == "error"}
        self.assertLessEqual(errs, {"E_AVATAR_UNAPPROVED_FINAL"}, r)
        self.assertEqual(r["ok"], not errs)
        # describe and validate(level='final') give the same answer for the same avatar (review P1)
        caps = describe(cache_dir=CACHE)
        rec = next(a for a in caps["avatars"] if a["id"] == self.doc["cast"][0]["avatar"])
        final_errors = [i for i in r["issues"] if i["severity"] == "error" and i["path"] == "/cast/0/avatar"]
        self.assertEqual(rec["publish_ok"], not final_errors, (rec["publish_blockers"], final_errors))
        variant = next(p for p in caps["presenters"] if p["id"] == self.pid)["variants"][rec["variant"]]
        self.assertEqual((variant["publish_ok"], variant["publish_blockers"]), (rec["publish_ok"], rec["publish_blockers"]))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(["validate", str((FIX / "scene_min.json").relative_to(ROOT).as_posix()),
                             "--level", "final", "--json"])
        out = json.loads(buf.getvalue())
        self.assertEqual(out["level"], "final")
        self.assertIn(code, (0, 2))


# ------------------------------------------------------------------------------------- payloads
def _problems(events) -> dict[str, str]:
    try:
        validate_events(events)
    except ValidationError as e:
        return {problem_pointer(p, list_keys={"event": "events"}): p for p in e.problems}
    return {}


class TestEventPayloads(unittest.TestCase):
    def test_fixture_program_still_valid(self):
        prog = load(FIX / "replay_program.json")
        validate_events([e for e in prog["events"] if not isinstance(e.get("at"), dict)])

    def test_score_card(self):
        got = _problems([{"id": "s", "at": 1, "type": "score_card", "duration": 3, "data": {
            "dimensions": [["A", 12], ["B"], [3, 1], ["C", None]], "total": 70, "total_max": 50,
            "bar_thresholds": [{"max": 2, "colour": "Not A Key"}]}}])
        self.assertEqual(sorted(got), ["/events/0/data/bar_thresholds/0", "/events/0/data/dimensions/0/1",
                                       "/events/0/data/dimensions/1", "/events/0/data/dimensions/2/0",
                                       "/events/0/data/total"])
        self.assertIn("0..10", got["/events/0/data/dimensions/0/1"])
        ok = _problems([{"id": "s", "at": 1, "type": "score_card", "duration": 3, "data": {
            "dimensions": [["A", 75]], "scale_max": 100, "bar_thresholds": [{"max": 20, "color": "#FF0000"}]}}])
        self.assertEqual(ok, {})
        self.assertIn("/events/0/data", _problems([{"id": "s", "at": 1, "type": "score_card", "duration": 3}]))
        many = [[f"d{i}", 1] for i in range(11)]
        self.assertIn("/events/0/data/dimensions",
                      _problems([{"id": "s", "at": 1, "type": "score_card", "duration": 3,
                                  "data": {"dimensions": many}}]))

    def test_rankings_and_lower_third_and_title(self):
        got = _problems([
            {"id": "r", "at": 1, "type": "rankings", "duration": 3, "rows": [{"rank": 0, "score": -1}, "x"]},
            {"id": "e", "at": 1, "type": "rankings", "duration": 3, "rows": []},
            {"id": "l", "at": 1, "type": "lower_third", "duration": 3},
            {"id": "m", "at": 1, "type": "lower_third", "duration": 3, "name": "N", "role": 5},
            {"id": "t", "at": 1, "type": "title_card", "duration": 2}])
        for ptr in ("/events/0/rows/0/title", "/events/0/rows/0/rank", "/events/0/rows/0/score", "/events/0/rows/1",
                    "/events/1/rows", "/events/2/presenter", "/events/3/role", "/events/4/title"):
            self.assertIn(ptr, got)
        self.assertEqual(_problems([{"id": "l", "at": 1, "type": "lower_third", "duration": 3, "presenter": "p"},
                                    {"id": "r", "at": 2, "type": "rankings", "duration": 3,
                                     "rows": [{"title": "A", "score": 10}, {"title": "B", "rank": "T2"}]}]), {})

    def test_studio_events(self):
        got = _problems([{"id": "g", "at": 1, "type": "gesture"}, {"id": "c", "at": 1, "type": "camera"},
                         {"id": "k", "at": 1, "type": "look", "actor": "a", "hold": -1},
                         {"id": "h", "at": 1, "type": "gesture", "actor": 5, "gesture": "nod"}])
        self.assertEqual(sorted(got), ["/events/0/gesture", "/events/0/presenter", "/events/1/shot",
                                       "/events/2/hold", "/events/2/target", "/events/3/presenter"])
        self.assertEqual(_problems([{"id": "g", "at": 1, "type": "gesture", "actor": "a", "gesture": "nod"},
                                    {"id": "c", "at": 1, "type": "camera", "camera": "cu"},
                                    {"id": "k", "at": 1, "type": "look", "presenter": "a", "target": "camera"}]), {})

    def test_scene_validator_points_into_embedded_program(self):
        doc = load(FIX / "scene_min.json")
        doc.setdefault("tracks", {})["replay"] = [{"at": 0, "program": {"schema_version": 1, "duration": 10, "events": [
            {"id": "s", "at": 1, "type": "score_card", "duration": 3, "data": {"dimensions": [["A", 11]]}}]}}]
        paths = [i.path for i in validate_scene(doc, level="refs") if i.code == "E_REPLAY_EVENT"]
        self.assertIn("/tracks/replay/0/program/events/0/data/dimensions/0/1", paths)


# ------------------------------------------------------------------------------------- graphics
class TestScoreCardScale(unittest.TestCase):
    def setUp(self):
        from starforge.broadcast.graphics import Graphics
        self.g = Graphics(ui_scale=0.5)
        self.data = {"title": "T", "dimensions": [["A", 3], ["B", 1], ["C", None], ["D", 10]], "total": 14}

    def test_defaults_are_unchanged(self):
        from starforge.broadcast.graphics import score_scale
        self.assertEqual(score_scale(self.data), (10.0, [(2.0, "status_red")], "gold"))
        explicit = {**self.data, "scale_max": 10, "bar_thresholds": [{"max": 2, "colour": "status_red"}],
                    "bar_colour": "gold"}
        a = self.g.score_card(self.data, 1.0)
        b = type(self.g)(ui_scale=0.5).score_card(explicit, 1.0)
        self.assertTrue(np.array_equal(a, b))

    def test_scale_changes_bars(self):
        a = self.g.score_card({"dimensions": [["A", 5]]}, 1.0)
        b = self.g.score_card({"dimensions": [["A", 5]], "scale_max": 5}, 1.0)
        self.assertFalse(np.array_equal(a, b))
        gold = np.array([0xC5, 0xA5, 0x6A])

        def gold_px(img):  # bar pixels (opaque, exactly the bar colour)
            return int(((np.abs(img[..., :3].astype(int) - gold).sum(-1) < 6) & (img[..., 3] == 255)).sum())
        # 5/10 fills half the track, 5/5 all of it: about (1150-440)*0.5/2 px wider x 15 px tall
        self.assertGreater(gold_px(b) - gold_px(a), 1500)
        red = self.g.score_card({"dimensions": [["A", 15]], "scale_max": 100}, 1.0)   # 15 <= 20% of 100
        self.assertLess(gold_px(red), gold_px(a))

    def test_font_fallback_warns_once(self):
        from starforge.broadcast.graphics import Graphics
        g = Graphics(theme={"font": f"C:/no/such/font-{uuid.uuid4().hex}.ttf"})
        with self.assertLogs("starforge.broadcast.graphics", "WARNING") as cm:
            g.font(20)
            g.font(30, "body")
            g.font(40)
        self.assertEqual(len(cm.records), 1)
        self.assertIn("could not be loaded", cm.output[0])


# ------------------------------------------------------------------------------------- ingest
class TestIngestNeedsShowDir(unittest.TestCase):
    def test_show_dir_required(self):
        from starforge.ingest import ytdlp
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            ytdlp.main(["--url", "https://example.invalid/v", "--id", "clip-001"])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("--show-dir", err.getvalue())
        self.assertIn("shows/<show>/clips", ytdlp.__doc__)


if __name__ == "__main__":
    unittest.main()
