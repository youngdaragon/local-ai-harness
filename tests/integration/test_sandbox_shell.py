"""Exercise the CLI and kernel boundary with adjacent synthetic inputs."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from local_ai_harness import cli
from local_ai_harness.paths import ROOT


class SandboxShellTests(unittest.TestCase):
    def run_shell(self, script, *inputs):
        args = [sys.executable, str(ROOT / "harness.py"), "sandbox-shell", "--script", script]
        for path in inputs:
            args.extend(("--input", str(path)))
        process = subprocess.run(args, capture_output=True, text=True, timeout=20)
        return process.returncode, json.loads(process.stdout)

    def test_file_allowlist_or_blocked_before_running_script(self):
        with TemporaryDirectory() as directory:
            allowed = Path(directory) / "allowed.txt"
            denied = Path(directory) / "adjacent.txt"
            allowed.write_text("permitted fixture\n", encoding="ascii")
            denied.write_text("private synthetic fixture\n", encoding="ascii")
            allowed.chmod(0o600)
            denied.chmod(0o600)
            self.assertEqual(denied.read_text(encoding="ascii"), "private synthetic fixture\n")
            script = (
                'IFS= read -r data < "$1" && printf "shell: %s\\n" "$data"; '
                f'if IFS= read -r data < {shlex.quote(str(denied))}; then exit 90; fi; '
                'sh -c \'printf "child: "; cat "$1"\' child "$1"; '
                f'if sh -c \'cat "$1"\' child {shlex.quote(str(denied))}; then exit 91; fi'
            )
            code, report = self.run_shell(script, allowed)
        if os.environ.get("HARNESS_EXPECT_UNSUPPORTED_FILESYSTEM"):
            self.assertEqual(report.get("reason"), "sandbox_input_filesystem_unsupported")
        if report.get("reason") in {"sandbox_unsupported", "sandbox_unavailable",
                                    "sandbox_input_filesystem_unsupported"}:
            self.assertFalse(os.environ.get("HARNESS_REQUIRE_FILE_SANDBOX"), report)
            self.assertEqual(code, 1)
            self.assertEqual(report["status"], "blocked")
            self.assertNotIn("output", report)
            if sys.platform != "linux":
                self.assertEqual(report["reason"], "sandbox_unsupported")
            return
        self.assertEqual(code, 0, report)
        self.assertIn("shell: permitted fixture", report["output"])
        self.assertIn("child: permitted fixture", report["output"])
        self.assertEqual(report["output"].count("Permission denied"), 2)
        self.assertNotIn("private synthetic fixture", report["output"])

    def test_rejects_a_directory_as_an_input(self):
        with TemporaryDirectory() as directory:
            code, report = self.run_shell("printf 'unexpected execution'", directory)
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "blocked")
        self.assertNotIn("output", report)

    def test_ai_worker_is_blocked_before_launch_or_input_access(self):
        with TemporaryDirectory() as directory:
            allowed = Path(directory) / "allowed.txt"
            adjacent = Path(directory) / "adjacent.txt"
            allowed.write_text("designated synthetic input\n", encoding="ascii")
            adjacent.write_text("undesignated synthetic input\n", encoding="ascii")
            allowed.chmod(0o600)
            adjacent.chmod(0o600)
            self.assertEqual(allowed.read_text(encoding="ascii"), "designated synthetic input\n")
            self.assertEqual(adjacent.read_text(encoding="ascii"), "undesignated synthetic input\n")
            for runtime in ("orca", "opencode"):
                with self.subTest(runtime=runtime):
                    args = ["sandbox-worker", "--runtime", runtime, "--input", str(allowed)]
                    process = subprocess.run([sys.executable, str(ROOT / "harness.py"), *args],
                                             capture_output=True, text=True, timeout=20)
                    self.assertEqual(process.returncode, 1, process.stderr)
                    expected = {"status": "blocked", "reason": "ai_worker_sandbox_unsupported",
                                "runtime": runtime, "worker_started": False}
                    self.assertEqual(json.loads(process.stdout), expected)
                    output = StringIO()
                    with (
                        redirect_stdout(output),
                        patch("subprocess.Popen") as spawn,
                        patch("builtins.open") as builtin_open,
                        patch("io.open") as io_open,
                        patch("os.open") as os_open,
                        patch("socket.socket") as connect,
                    ):
                        self.assertEqual(cli.main(args), 1)
                    for operation in (spawn, builtin_open, io_open, os_open, connect):
                        operation.assert_not_called()
                    self.assertEqual(json.loads(output.getvalue()), expected)
