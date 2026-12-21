"""Starforge adapter checks without downloading models or running a GPU."""
import unittest
from pathlib import Path
from unittest.mock import patch

from starforge.cli import build_parser
from starforge.corridorkey import key


class CorridorKeyTests(unittest.TestCase):
    def test_plan(self):
        args = build_parser().parse_args(["corridorkey", "clip with spaces.mov", "--out",
                                         "new key", "--format", "exr", "--low-vram"])
        plan = key(args.source, args.out, output_format=args.format, low_vram=args.low_vram,
                   hint_first_frame="frame.png", dry_run=True)
        cmd = plan["command"]
        self.assertEqual(cmd[cmd.index("--input") + 1], str(Path(args.source).resolve()))
        self.assertEqual(cmd[cmd.index("--output_format") + 1], "exr")
        self.assertIn("--low_vram", cmd)
        self.assertIn("--hint_first_frame", cmd)
        self.assertEqual(cmd[cmd.index("--outputs") + 1:][:2], ["alpha", "fg"])

    @patch("starforge.corridorkey.subprocess.run")
    def test_existing_output_and_nested_output_blocked(self, run):
        for target in (".", "nested"):
            result = key(".", target)
            self.assertFalse(result["ok"])
            self.assertIn("new output", result["message"])
        run.assert_not_called()
