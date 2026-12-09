"""Reviewer adapters the harness cannot bound are blocked before they start."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from local_ai_harness import log_analysis
from local_ai_harness.dispatch import runner
from tests.support import ROOT
from tests.support.gateway_fixture_env import setUpModule  # noqa: F401  synthetic Laya for the gateway

BUNDLED = ROOT / "review_opencode.py"
EXE = ".exe" if os.name == "nt" else ""
BLOCKED = {"status": "blocked", "reason": "reviewer_tools_unbounded", "adapter_started": False}


class ReviewerBounds(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name).resolve()
        self.opencode = str(self.base / f"opencode{EXE}")
        self.python = str(self.base / f"python{EXE}")

    def command(self, provider, *argv):
        return log_analysis.bounded_reviewer_command({"provider": provider, "argv": list(argv)})

    def test_only_the_bundled_opencode_adapter_runs_with_this_python(self):
        for extra in ([], ["--console"]):
            with self.subTest(extra=extra):
                self.assertEqual(self.command("opencode", self.python, str(BUNDLED), self.opencode, *extra),
                                 [sys.executable, str(BUNDLED), self.opencode, *extra])

    def test_copies_links_other_adapters_and_changed_arguments_are_blocked(self):
        copy = self.base / "review_opencode.py"
        shutil.copy(BUNDLED, copy)
        junction = self.base / "linked-repo"
        if os.name == "nt":
            subprocess.run(["cmd", "/c", "mklink", "/J", str(junction), str(ROOT)], check=True, capture_output=True)
        else:
            junction.symlink_to(ROOT, target_is_directory=True)
        adapter = str(self.base / "adapter.py")
        cases = {
            "copy elsewhere": ("opencode", self.python, str(copy), self.opencode),
            "linked folder": ("opencode", self.python, str(junction / "review_opencode.py"), self.opencode),
            "relative path": ("opencode", self.python, "review_opencode.py", self.opencode),
            "package module": ("opencode", self.python, str(ROOT / "local_ai_harness" / "providers"
                                                            / "review_opencode.py"), self.opencode),
            "extra argument": ("opencode", self.python, str(BUNDLED), self.opencode, "--model"),
            "console then more": ("opencode", self.python, str(BUNDLED), self.opencode, "--console", "x"),
            "not opencode": ("opencode", self.python, str(BUNDLED), str(self.base / f"grok{EXE}")),
            "relative opencode": ("opencode", self.python, str(BUNDLED), f"opencode{EXE}"),
            "missing opencode": ("opencode", self.python, str(BUNDLED)),
            "grok adapter": ("grok", self.python, adapter),
            "copilot adapter": ("copilot", self.python, adapter),
            "antigravity adapter": ("antigravity", self.python, adapter),
            "provider mismatch": ("grok", self.python, str(BUNDLED), self.opencode),
        }
        for name, (provider, *argv) in cases.items():
            with self.subTest(name):
                self.assertIsNone(self.command(provider, *argv))

    def test_a_link_at_the_bundled_location_is_blocked(self):
        targets = {
            "elsewhere": str(self.base / "elsewhere.py"),
            "same name in other case": str(BUNDLED.with_name(BUNDLED.name.upper())),
        }
        for name, target in targets.items():
            with self.subTest(name), patch.object(log_analysis.os.path, "realpath",
                                                  lambda path, strict=False, target=target: target):
                self.assertIsNone(self.command("opencode", self.python, str(BUNDLED), self.opencode))

    def test_the_bundled_path_in_other_letter_case_is_blocked(self):
        other = str(BUNDLED.with_name(BUNDLED.name.upper()))
        self.assertIsNone(self.command("opencode", self.python, other, self.opencode))

    def test_an_unresolvable_path_is_blocked(self):
        # Like the real one on failure: without strict it hands the path back unchanged.
        def resolve(path, strict=False):
            if strict:
                raise OSError("cannot resolve")
            return str(path)
        with patch.object(log_analysis.os.path, "realpath", resolve):
            self.assertIsNone(self.command("opencode", self.python, str(BUNDLED), self.opencode))

    def test_review_stages_never_launch_a_blocked_adapter(self):
        config = {"provider": "copilot", "argv": [sys.executable, "-c", "print(1)"]}
        with patch.object(log_analysis, "run_bounded") as run:
            stage, verified = log_analysis.ask_free(config, {}, "OK", [1])
        run.assert_not_called()
        self.assertEqual((stage["reason"], stage["calls"], verified), ("reviewer_tools_unbounded", 0, False))
        with patch.object(runner, "invoke") as invoke:
            entry = runner.review(config, {})
        invoke.assert_not_called()
        self.assertEqual((entry["outcome"], entry["reason"]), ("failed", "reviewer_tools_unbounded"))

    def test_the_bundled_adapter_is_launched_with_the_harness_command(self):
        config = {"provider": "opencode", "argv": [self.python, str(BUNDLED), self.opencode]}
        with patch.object(log_analysis, "run_bounded", return_value=("1", b"")) as run:
            log_analysis.ask_free(config, {}, "OK", [1])
        self.assertEqual(run.call_args.args[0], [sys.executable, str(BUNDLED), self.opencode])

    def test_review_records_keep_the_redaction_cost(self):
        config = {"provider": "opencode", "argv": [self.python, str(BUNDLED), self.opencode, "--console"]}
        redaction = {"model_calls": 1, "elapsed_ms": 820, "failure": "http_500"}
        reply = {"outcome": "denied", "reason": "redaction_unavailable", "redaction": redaction}
        with patch.object(log_analysis, "run_bounded", return_value=("0", json.dumps(reply).encode())):
            stage, verified = log_analysis.ask_free(config, {}, "OK", [1])
        self.assertEqual((stage["reason"], stage["redaction"], verified), ("redaction_unavailable", redaction, False))
        with patch.object(runner, "invoke", return_value=("0", reply, None)):
            entry = runner.review(config, {})
        self.assertEqual((entry["reason"], entry["redaction"]), ("redaction_unavailable", redaction))


class BlockedBeforeStart(unittest.TestCase):
    """Copilot, Grok and Antigravity reach the harness only through adapters; none starts."""

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.marker = self.base / "started"
        adapter = self.base / "adapter.py"
        adapter.write_text(f"open({str(self.marker)!r}, 'w').close()\n", encoding="utf-8")
        self.log = self.base / "input.jsonl"
        self.log.write_text('{"req":"r","event":"request_end","result":{"outcome":"ok"}}\n', encoding="utf-8")
        self.traces = self.base / "traces"
        self.adapter = str(adapter)

    def harness(self, *args):
        completed = subprocess.run([sys.executable, str(ROOT / "harness.py"), *args], capture_output=True, text=True,
                                   timeout=60, env={**os.environ, "HARNESS_GATEWAY_TRACES": str(self.traces)})
        return completed.returncode, json.loads(completed.stdout)

    def assert_nothing_started(self):
        self.assertFalse(self.marker.exists())
        self.assertFalse(self.traces.exists() and any(self.traces.iterdir()))

    def test_run_blocks_each_cli_adapter(self):
        for provider in ("copilot", "grok", "antigravity"):
            with self.subTest(provider=provider):
                config = self.base / f"{provider}.json"
                config.write_text(json.dumps({"provider": provider, "argv": [sys.executable, self.adapter]}))
                records = self.base / f"records-{provider}"
                code, reply = self.harness("run", "--request-id", "r", "--log", str(self.log), "--format", "jsonl",
                                           "--free-config", str(config), "--records", str(records))
                self.assertEqual((code, reply), (1, BLOCKED))
                self.assertFalse(records.exists())
                self.assert_nothing_started()

    def test_dispatch_blocks_before_writing_a_job(self):
        reviewers = self.base / "reviewers.json"
        reviewers.write_text(json.dumps([
            {"provider": "opencode", "argv": [sys.executable, str(BUNDLED), str(self.base / f"opencode{EXE}")]},
            {"provider": "grok", "argv": [sys.executable, self.adapter]},
        ]))
        job = self.base / "job.json"
        code, reply = self.harness("dispatch", "--job", str(job), "--log", str(self.log), "--format", "jsonl",
                                   "--request-id", "r", "--reviewers", str(reviewers))
        self.assertEqual((code, reply), (1, BLOCKED))
        self.assertFalse(job.exists())
        self.assert_nothing_started()


if __name__ == "__main__":
    unittest.main()
