import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tests.support import ROOT


class DesignGuidanceCLI(unittest.TestCase):
    def run_guidance(self, prompt, *flags):
        with TemporaryDirectory() as folder:
            # The guidance comes from the harness, even when invoked from elsewhere.
            (Path(folder) / "DESIGN.md").write_text("Unrelated guidance", encoding="utf-8")
            process = subprocess.run(
                [sys.executable, str(ROOT / "harness.py"), "design-guidance", "--prompt", prompt, *flags],
                cwd=folder, capture_output=True, text=True, timeout=15,
            )
        self.assertEqual(process.returncode, 0, process.stderr)
        result = json.loads(process.stdout)
        self.assertEqual(result["model_calls"], 0)
        return result

    def test_dry_run_and_default_execution_select_the_same_guidance(self):
        prompt = "`DESIGN.md`를 적용해 검수 결과 화면을 다듬어 줘."
        dry_run = self.run_guidance(prompt, "--dry-run")
        actual = self.run_guidance(prompt)

        self.assertEqual(Path(dry_run["design_path"]), ROOT / "DESIGN.md")
        self.assertEqual(actual["design_path"], dry_run["design_path"])
        self.assertNotIn("content", dry_run)
        self.assertEqual(actual["content"], (ROOT / "DESIGN.md").read_text(encoding="utf-8"))

    def test_default_execution_skips_guidance_for_a_parser_fix(self):
        result = self.run_guidance("로그 파서의 빈 줄 처리를 수정해 줘.")

        self.assertIsNone(result["design_path"])
        self.assertNotIn("content", result)

    def test_dry_run_skips_guidance_for_a_button_fix(self):
        result = self.run_guidance("Fix the retry button firing twice in Results.tsx.", "--dry-run")

        self.assertIsNone(result["design_path"])
        self.assertNotIn("content", result)

    def test_dry_run_never_opens_the_guide_or_calls_external_providers(self):
        script = """\
from pathlib import Path
import runpy
import sys


def forbid_side_effects(event, args):
    if event.startswith("socket.") or event in ("subprocess.Popen", "os.system"):
        raise AssertionError(f"Unexpected provider call: {event}")
    if event == "open" and isinstance(args[0], str) and Path(args[0]).name == "DESIGN.md":
        raise AssertionError("dry-run opened DESIGN.md")


sys.addaudithook(forbid_side_effects)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        process = subprocess.run(
            [sys.executable, "-c", script, "harness.py", "design-guidance", "--dry-run",
             "--prompt", "Apply DESIGN.md"],
            cwd=ROOT, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(Path(json.loads(process.stdout)["design_path"]), ROOT / "DESIGN.md")
