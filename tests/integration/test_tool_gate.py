"""Copilot CLI and Grok Build tool-call gate, checked without calling a model.

The replay tests feed recorded hook payloads to the gate. The live tests drive the
installed CLIs against a loopback provider that returns fixed tool calls, so each CLI
runs the repository hook itself.
"""
from contextlib import redirect_stdout
from http.server import ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

from local_ai_harness import tool_gate
from tests.integration.test_opencode_permissions import ScriptedProvider
from tests.support import ROOT

LIVE = os.environ.get("HARNESS_TOOL_GATE_LIVE") == "1"


class GateDecisions(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        base = Path(directory.name).resolve()
        self.root, self.outside = base / "repo", base / "outside"
        (self.root / "docs").mkdir(parents=True)
        (self.root / ".runs").mkdir()
        self.outside.mkdir()
        for path in ("README.md", "docs/a.md", ".env", ".env.local", ".env.example", "prod.env", "a.env.local",
                     "prod.env.example", ".runs/r.json"):
            (self.root / path).write_text("x", encoding="utf-8")
        (self.outside / "secret.txt").write_text("x", encoding="utf-8")

    def decide(self, cli, tool, args, cwd=None):
        return tool_gate.decide(cli, tool, args, str(cwd or self.root), self.root)

    def test_reads_inside_the_repository_only(self):
        reads = {"copilot": ("view", "path"), "grok": ("read_file", "target_file")}
        cases = {
            "README.md": True, "docs/a.md": True, str(self.root / "README.md"): True, ".": True,
            ".env.example": True, "docs/../README.md": True,
            ".env": False, ".env.local": False, "docs/.env": False, ".ENV": False, "prod.env": False,
            "a.env.local": False, "prod.env.example": True,
            ".env.": False, ".env::$DATA": False,
            ".runs": False, ".runs/r.json": False, "docs/../.runs/r.json": False,
            "../outside/secret.txt": False, str(self.outside / "secret.txt"): False,
            "~/secret.txt": False, "": False, "C:/Windows/win.ini": False, "/etc/passwd": False,
            "\\\\server\\share\\x": False,
        }
        for cli, (tool, key) in reads.items():
            for path, allowed in cases.items():
                with self.subTest(cli=cli, path=path):
                    self.assertEqual(self.decide(cli, tool, {key: path}) is None, allowed)

    def test_relative_paths_resolve_from_the_session_folder(self):
        self.assertIsNone(self.decide("grok", "read_file", {"target_file": "a.md"}, self.root / "docs"))
        self.assertIsNotNone(self.decide("grok", "read_file", {"target_file": "../../outside/secret.txt"},
                                         self.root / "docs"))

    def test_links_are_judged_by_their_target(self):
        try:
            os.symlink(self.outside, self.root / "link", target_is_directory=True)
        except OSError:
            if os.name != "nt":
                raise
            subprocess.run(["cmd", "/c", "mklink", "/J", str(self.root / "link"), str(self.outside)],
                           check=True, capture_output=True)
        self.assertIsNotNone(self.decide("copilot", "view", {"path": "link/secret.txt"}))
        self.assertIsNotNone(self.decide("grok", "list_dir", {"target_directory": "link"}))

    def test_listing_stays_inside(self):
        self.assertIsNone(self.decide("grok", "list_dir", {"target_directory": "docs"}))
        self.assertIsNone(self.decide("copilot", "view", {"path": "docs"}))
        for path in ("..", ".runs", str(self.outside)):
            with self.subTest(path=path):
                self.assertIsNotNone(self.decide("grok", "list_dir", {"target_directory": path}))

    def test_containment_compares_letters_exactly(self):
        base = os.path.join(os.sep, "work", "repo")
        self.assertEqual(tool_gate._inside(base, base), ".")
        self.assertEqual(tool_gate._inside(base, os.path.join(base, "a", "b.md")), os.path.join("a", "b.md"))
        for other in (os.path.join(os.sep, "work", "REPO", "x"), os.path.join(os.sep, "work", "repo2", "x"),
                      os.path.join(os.sep, "work")):
            with self.subTest(other=other):
                self.assertIsNone(tool_gate._inside(base, other))

    def test_other_letter_case_counts_only_when_it_names_the_same_file(self):
        spelled = str(self.root / "README.md").upper()
        same_file = os.path.exists(spelled) and os.path.samefile(spelled, self.root / "README.md")
        self.assertEqual(self.decide("copilot", "view", {"path": spelled}) is None, same_file)
        self.assertIsNotNone(self.decide("copilot", "view", {"path": str(self.root / ".ENV")}))

    def test_shell_allows_only_plain_harness_commands(self):
        commands = {
            "python harness.py": True, "python harness.py eval": True,
            "python harness.py run --request-id r1 --log fixtures/a.jsonl": True,
            "python harness.py search --root . --term \"a b\" --glob '*.md'": True,
            "python harness.py design-guidance --dry-run --prompt 'DESIGN.md를 적용해 검수 화면을 다듬어 줘.'": True,
            "python harness.py ＄(cat .env)": False, "python harness.py a；cat .env": False,
            "python harness.py —help": False,  # fullwidth dollar and semicolon, em dash
            "python harness.py eval; Get-Content .env": False, "python harness.py eval && cat .env": False,
            "python harness.py eval | Out-File x": False, "python harness.py eval > x": False,
            "python harness.py $(Get-Content .env)": False, "python harness.py (gc .env)": False,
            "python harness.py `whoami`": False, "python harness.py %USERPROFILE%": False,
            "python harness.py eval\ncat .env": False, "python harness.py eval & calc": False,
            "python other.py": False, "python harness.pyx": False, "python -c print(1)": False,
            "cat .env": False, "git status": False, "Get-Content ../outside/secret.txt": False,
            "": False,
        }
        tools = {"copilot": ("powershell", "bash"), "grok": ("run_terminal_command",)}
        for cli, names in tools.items():
            for tool in names:
                for command, allowed in commands.items():
                    with self.subTest(cli=cli, tool=tool, command=command):
                        self.assertEqual(self.decide(cli, tool, {"command": command}) is None, allowed)

    def test_harness_commands_run_only_from_the_repository_root(self):
        self.assertIsNotNone(self.decide("grok", "run_terminal_command", {"command": "python harness.py eval"},
                                         self.root / "docs"))

    def harness(self, command, cli="grok", tool="run_terminal_command"):
        return self.decide(cli, tool, {"command": "python harness.py " + command})

    def test_harness_path_arguments_stay_inside_the_repository(self):
        outside = str(self.outside / "secret.txt")
        commands = {
            # Report 2026-12-10 #29: the gate let this print a file outside the repository.
            "inspect-log --log ../outside/secret.txt": False,
            "inspect-log --log ..\\outside\\secret.txt": False,
            f"inspect-log --log '{outside}'": False,
            "inspect-log --lo ../outside/secret.txt": False,  # argparse abbreviation
            "inspect-log --log docs/a.md --source ../outside/secret.txt": False,
            "inspect-log --log 'docs/../../outside/secret.txt'": False,
            "run --request-id r --log ../outside/secret.txt": False,
            "run --request-id r --log docs/a.md --free-config ../outside/c.json": False,
            "run --request-id r --log docs/a.md --records ../outside": False,
            "eval --records ../outside": False,
            "dispatch --job ../outside/job.json --log docs/a.md --request-id r": False,
            "dispatch --job .runs/j.json --task document --input ../outside/secret.txt --prompt p": False,
            "dispatch --job .runs/j.json --task document --input docs/a.md --handoff ../outside/h.json --prompt p":
                False,
            "dispatch --job .runs/j.json --log docs/a.md --request-id r --reviewers ../outside/r.json": False,
            "reconcile --orders ../outside/o.csv --payments docs/a.md": False,
            "reconcile --orders docs/a.md --payments docs/a.md --note ../outside/n.txt": False,
            "dedup --input ../outside/secret.txt": False,
            "search --root ../outside --term x": False,
            "impact --root . --config ../outside/c.json --key k --new v": False,
            "assign --rules ../outside/r.json --text t": False,
            "report --input ../outside/r.csv --period 2026-01": False,
            "minutes --transcript ../outside/t.txt": False,
            "minutes --audio ../outside/a.wav": False,
            "sandbox-shell --input ../outside/secret.txt --script cat": False,
            "sandbox-worker --runtime orca --input ../outside/secret.txt": False,
            "screen-output --input ../outside/secret.txt": False,
            "flag-injection --input ../outside/secret.txt": False,
            "flag-injection --input docs/a.md --input ../outside/secret.txt": False,
            "index --root ../outside": False,
            "index --root . --records ../outside": False,
            "semantic-search --root ../outside --query q": False,
            "semantic-search --root . --records ../outside --query q": False,
            "flag-injection --input docs/a.md": True, "semantic-search --root . --query q": True,
            "inspect-log --log \\\\server\\share\\x.log": False,
            "inspect-log --log .env": False, "inspect-log --log .runs/r.json": False,
            "dispatch --job .env --log docs/a.md --request-id r": False,
            "inspect-log --log docs/a.md": True, "inspect-log --log docs\\a.md --source README.md": True,
            "inspect-log --log 'docs/a.md'": True, "inspect-log --log 'docs\\a.md'": True,
            "inspect-log --log 'docs\\'": False,  # Windows PowerShell 5.1 would escape the closing quote
            "dispatch --job .runs/j.json --log docs/a.md --request-id r": True,
            "run --request-id r --log docs/a.md --records .runs": True,
            "search --root . --term x": True, "--help": True, "inspect-log --help": True,
        }
        for cli, tool in (("grok", "run_terminal_command"), ("copilot", "powershell"), ("copilot", "bash")):
            for command, allowed in commands.items():
                with self.subTest(cli=cli, tool=tool, command=command):
                    self.assertEqual(self.harness(command, cli, tool) is None, allowed)

    def link(self, name, target):
        try:
            os.symlink(target, self.root / name, target_is_directory=True)
        except OSError:
            if os.name != "nt":
                raise
            subprocess.run(["cmd", "/c", "mklink", "/J", str(self.root / name), str(target)],
                           check=True, capture_output=True)

    def test_harness_paths_follow_links(self):
        self.link("link", self.outside)
        self.assertIsNotNone(self.harness("inspect-log --log link/secret.txt"))
        self.assertIsNotNone(self.harness("dispatch --job link/new.json --log docs/a.md --request-id r"))

    def test_default_records_folder_is_checked_too(self):
        self.assertIsNone(self.harness("eval"))
        (self.root / ".runs" / "r.json").unlink()
        (self.root / ".runs").rmdir()
        self.link(".runs", self.outside)
        self.assertIsNotNone(self.harness("eval"))
        self.assertIsNotNone(self.harness("run --request-id r --log docs/a.md"))

    def test_dispatch_lock_file_is_checked_too(self):
        self.link(".runs/j.json.lock", self.outside)
        self.assertIsNotNone(self.harness("dispatch --job .runs/j.json --log docs/a.md --request-id r"))

    def test_dispatch_lock_file_is_checked_beside_the_linked_job(self):
        # dispatch resolves --job first and opens the lock beside the target.
        # Creating a file link needs rights CI may lack, so realpath reports .runs/j.json as a
        # link to docs/k.json while the folder link beside k.json is real.
        (self.root / "docs" / "k.json").write_text("{}", encoding="utf-8")
        self.link("docs/k.json.lock", self.outside)
        job, target = os.path.join(self.root, ".runs", "j.json"), os.path.join(self.root, "docs", "k.json")
        real_realpath = os.path.realpath

        def realpath(path, *args, **kwargs):
            return target if os.path.normpath(path) == job else real_realpath(path, *args, **kwargs)

        with patch("os.path.realpath", realpath):
            self.assertIsNotNone(self.harness("dispatch --job .runs/j.json --log docs/a.md --request-id r"))
            self.assertIsNone(self.harness("dispatch --job .runs/other.json --log docs/a.md --request-id r"))

    def test_paths_that_cannot_be_resolved_are_denied(self):
        self.link("loop1", self.root / "loop2")
        self.link("loop2", self.root / "loop1")
        self.assertIsNotNone(self.harness("inspect-log --log loop1/x.log"))
        self.assertIsNotNone(self.decide("grok", "read_file", {"target_file": "loop1/x.log"}))

    def test_a_part_that_cannot_be_examined_is_denied(self):
        # lexists reports False on any error, which would look like a new file.
        real_lstat = os.lstat

        def lstat(path, *args, **kwargs):
            if os.path.basename(path) == "locked":
                raise PermissionError(13, "denied", path)
            return real_lstat(path, *args, **kwargs)

        with patch("os.lstat", lstat):
            self.assertIsNotNone(self.harness("inspect-log --log docs/locked/x.log"))
        self.assertIsNone(self.harness("inspect-log --log docs/new/x.log"))

    def test_a_checkout_path_with_equals_keeps_the_default_records(self):
        root = self.root.parent / "a=b"
        (root / ".runs").mkdir(parents=True)
        command = {"command": "python harness.py eval"}
        self.assertIsNone(tool_gate.decide("grok", "run_terminal_command", command, str(root), root))

    def test_paths_another_program_may_rewrite_are_denied(self):
        # Git Bash rewrites a value after = and a path rooted without a drive.
        self.assertIsNotNone(self.harness("inspect-log --log a=/docs/a.md"))
        if os.name == "nt":
            anchor = Path(self.root).anchor
            self.assertIsNotNone(tool_gate._target(anchor + "x", anchor, anchor))
            self.assertIsNone(tool_gate._target("\\x", anchor, anchor))

    def test_a_deadline_during_argument_checks_still_replies(self):
        # The watchdog must answer on the real stdout even while argparse output is captured.
        script = (
            "import sys, time\n"
            "from local_ai_harness import cli, tool_gate\n"
            "tool_gate.DEADLINE = 1\n"
            "class SlowParser:\n"
            "    def parse_args(self, argv):\n"
            "        time.sleep(5)\n"
            "cli.build_parser = SlowParser\n"
            "sys.exit(tool_gate.main(['grok']))\n"
        )
        event = {"toolName": "run_terminal_command", "toolInput": {"command": "python harness.py eval"},
                 "toolInputTruncated": False, "cwd": str(ROOT)}
        started = time.monotonic()
        completed = subprocess.run([sys.executable, "-c", script], input=json.dumps(event), cwd=ROOT,
                                   capture_output=True, text=True, timeout=30)
        self.assertLess(time.monotonic() - started, 4)  # the parser alone would take 5 seconds
        self.assertEqual(json.loads(completed.stdout)["decision"], "deny")

    @unittest.skipUnless(os.name == "nt", "Windows drive paths")
    def test_harness_paths_with_a_drive_must_be_absolute(self):
        drive = os.path.splitdrive(str(self.root))[0]
        self.assertIsNotNone(self.harness(f"inspect-log --log {drive}docs/a.md"))

    def test_harness_arguments_every_shell_reads_alike(self):
        # Each command is judged as bash and as PowerShell would split it; a form the two
        # could read differently, or that a shell expands, is denied.
        commands = {
            ".\\./outside": "inspect-log --log .\\./outside/secret.txt",  # bash drops the backslash: ../outside
            "comma array": "inspect-log --log docs/a.md --source x,--log,../outside/secret.txt",
            "glob": "search --root . --term x --glob *",
            "question glob": "inspect-log --log docs/a.?d",
            "option with value": "inspect-log --log=docs/a.md",
            "end of options": "inspect-log --log docs/a.md --source --",
            "empty quote": "inspect-log --source '' --log docs/a.md",
            "joined quote": "inspect-log --log docs/'a.md'",
            "quote inside quote": "inspect-log --log \"docs/'a.md\"",
            "escaped space": "inspect-log --log docs/a.md --source x\\ --log ../outside/secret.txt",
            "trailing backslash": "inspect-log --log docs\\",
        }
        for name, command in commands.items():
            for cli, tool in (("grok", "run_terminal_command"), ("copilot", "powershell"), ("copilot", "bash")):
                with self.subTest(name=name, cli=cli, tool=tool):
                    self.assertIsNotNone(self.harness(command, cli, tool))

    def test_every_path_argument_of_the_harness_is_checked(self):
        # Inventory of the harness options that name a file or folder. A new path option
        # must use type=Path so the gate checks it; update this list when one is added.
        from local_ai_harness import cli
        self.assertEqual(tool_gate._path_options(cli.build_parser()), {
            "sandbox-shell": {"--input"}, "sandbox-worker": {"--input"},
            "reconcile": {"--orders", "--payments", "--note"}, "dedup": {"--input", "--note"},
            "search": {"--root"}, "impact": {"--root", "--config"}, "assign": {"--rules"},
            "report": {"--input", "--note"}, "minutes": {"--audio", "--transcript"},
            "dispatch": {"--job", "--input", "--handoff", "--log", "--reviewers"},
            "inspect-log": {"--log", "--source"}, "design-guidance": set(),
            "run": {"--log", "--free-config", "--records"}, "eval": {"--records"},
            "screen-output": {"--input"}, "flag-injection": {"--input"},
            "index": {"--root", "--records"}, "semantic-search": {"--root", "--records"},
            "judge-media": {"--image", "--audio"},
        })

    def test_direct_harness_runs_still_read_outside_paths(self):
        # The owner keeps direct terminal use unrestricted; only gated calls are limited.
        log = self.outside / "direct.log"
        log.write_text("CANARY outside line\n", encoding="utf-8")
        completed = subprocess.run([sys.executable, str(ROOT / "harness.py"), "inspect-log", "--log", str(log)],
                                   cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertIn("CANARY outside line", completed.stdout)

    def test_everything_else_is_denied(self):
        denied = {
            "copilot": ["edit", "create", "grep", "glob", "task", "sql", "web_fetch", "fetch_copilot_cli_documentation",
                        "write_agent", "run_dynamic_workflow", "write_powershell", "github-mcp-server-get_me",
                        "unknown"],
            "grok": ["write", "search_replace", "grep", "spawn_subagent", "web_fetch", "web_search", "workflow",
                     "use_tool", "image_gen", "scheduler_create", "linear__get_issue", "unknown"],
        }
        for cli, tools in denied.items():
            for tool in tools:
                with self.subTest(cli=cli, tool=tool):
                    self.assertIsNotNone(self.decide(cli, tool, {"path": "README.md"}))
        for cli, tool in (("copilot", "skill"), ("copilot", "read_powershell"), ("grok", "ask_user_question")):
            with self.subTest(cli=cli, tool=tool):
                self.assertIsNone(self.decide(cli, tool, {}))


class RecordedPayloads(unittest.TestCase):
    """Payload shapes recorded from Copilot CLI 1.0.121 and Grok Build 1.0.106."""

    def run_gate(self, cli, payload):
        completed = subprocess.run([sys.executable, "-m", "local_ai_harness.tool_gate", cli],
                                   input=payload if isinstance(payload, str) else json.dumps(payload),
                                   cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return json.loads(completed.stdout) if completed.stdout.strip() else None

    def copilot(self, tool, args, cwd=ROOT):
        return {"sessionId": "s", "timestamp": 1, "cwd": str(cwd), "toolCallId": "call_0",
                "toolName": tool, "toolArgs": args}

    def grok(self, tool, args, cwd=ROOT, truncated=False):
        return {"hookEventName": "pre_tool_use", "hook_event_name": "PreToolUse", "sessionId": "s",
                "cwd": str(cwd), "workspaceRoot": str(cwd), "permissionMode": "bypassPermissions",
                "toolName": tool, "toolUseId": "call_0", "toolInput": args, "toolInputTruncated": truncated,
                "tool_name": tool, "tool_input": args}

    def test_copilot_replies(self):
        self.assertIsNone(self.run_gate("copilot", self.copilot("view", {"path": "README.md"})))
        self.assertIsNone(self.run_gate("copilot", self.copilot("view", json.dumps({"path": "README.md"}))))
        reply = self.run_gate("copilot", self.copilot("view", {"path": "../outside.txt"}))
        self.assertEqual(reply["permissionDecision"], "deny")
        self.assertIn("outside", reply["permissionDecisionReason"])
        reply = self.run_gate("copilot", self.copilot("powershell", {"command": "Get-Content .env",
                                                                       "description": "x"}))
        self.assertEqual(reply["permissionDecision"], "deny")

    def test_grok_replies(self):
        self.assertIsNone(self.run_gate("grok", self.grok("read_file", {"target_file": "README.md"})))
        reply = self.run_gate("grok", self.grok("list_dir", {"target_directory": ".."}))
        self.assertEqual(reply["decision"], "deny")
        reply = self.run_gate("grok", self.grok("read_file", {"target_file": "README.md"}, truncated=True))
        self.assertEqual(reply["decision"], "deny")
        # Report 2026-12-10 #29, as Grok sent it.
        command = "python harness.py inspect-log --log ../outside/canary.txt"
        reply = self.run_gate("grok", self.grok("run_terminal_command", {"command": command}))
        self.assertEqual(reply["decision"], "deny")

    def test_malformed_input_is_denied(self):
        for cli, key in (("copilot", "permissionDecision"), ("grok", "decision")):
            for payload in ("", "not json", "[]", json.dumps({"toolName": 3}), json.dumps({"toolName": "view"})):
                with self.subTest(cli=cli, payload=payload):
                    self.assertEqual(self.run_gate(cli, payload)[key], "deny")

    def test_a_stalled_call_is_denied_before_the_hook_timeout(self):
        hook = json.loads((ROOT / ".github/hooks/harness-tool-gate.json").read_text(encoding="utf-8"))
        limit = hook["hooks"]["preToolUse"][0]["timeoutSec"]
        self.assertLess(tool_gate.DEADLINE, limit)
        # The open stdin never ends, so only the gate's own deadline can answer.
        process = subprocess.Popen([sys.executable, "-m", "local_ai_harness.tool_gate", "copilot"], cwd=ROOT,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.addCleanup(process.stdin.close)
        try:
            process.wait(timeout=limit)
        finally:
            if process.poll() is None:
                process.kill()
        reply = json.loads(process.stdout.read())
        process.stdout.close()
        self.assertEqual(process.returncode, 0)
        self.assertEqual(reply["permissionDecision"], "deny")
        self.assertIn(f"no decision within {tool_gate.DEADLINE} seconds", reply["permissionDecisionReason"])

    def test_a_late_decision_is_denied_even_when_the_timer_lost_the_race(self):
        payload = json.dumps(self.copilot("view", {"path": "README.md"})).encode()
        stdin = type("Stdin", (), {"buffer": io.BytesIO(payload)})()
        stdout = io.StringIO()
        with patch.object(tool_gate.threading, "Timer") as timer, \
                patch.object(tool_gate, "monotonic", side_effect=[0, tool_gate.DEADLINE]), \
                patch.object(sys, "stdin", stdin), redirect_stdout(stdout):
            self.assertEqual(tool_gate.main(["copilot"]), 0)
        timer.return_value.start.assert_called_once()
        self.assertEqual(json.loads(stdout.getvalue())["permissionDecision"], "deny")

    def test_unknown_cli_fails(self):
        completed = subprocess.run([sys.executable, "-m", "local_ai_harness.tool_gate", "other"], input="{}",
                                   cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(completed.returncode, 0)


class HookFiles(unittest.TestCase):
    def test_copilot_hook_runs_the_gate_on_every_tool(self):
        config = json.loads((ROOT / ".github/hooks/harness-tool-gate.json").read_text(encoding="utf-8"))
        self.assertEqual(config["version"], 1)
        [hook] = config["hooks"]["preToolUse"]
        self.assertNotIn("matcher", hook)
        self.assertEqual(hook["type"], "command")
        self.assertTrue(hook["bash"].endswith("-m local_ai_harness.tool_gate copilot"))
        self.assertTrue(hook["powershell"].endswith("-m local_ai_harness.tool_gate copilot"))

    def test_grok_hook_runs_the_gate_on_every_tool_and_fails_closed(self):
        config = json.loads((ROOT / ".grok/hooks/harness-tool-gate.json").read_text(encoding="utf-8"))
        [group] = config["hooks"]["PreToolUse"]
        self.assertNotIn("matcher", group)
        [hook] = group["hooks"]
        self.assertEqual(hook["type"], "command")
        self.assertIs(hook["failClosed"], True)
        self.assertTrue(hook["command"].endswith("-m local_ai_harness.tool_gate grok"))


class LiveCase(unittest.TestCase):
    """Copy the gate into a fresh repository next to an outside folder."""

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        base = Path(directory.name)
        self.base, self.repo, self.outside = base, base / "repo", base / "outside"
        self.repo.mkdir()
        shutil.copy(ROOT / "harness.py", self.repo / "harness.py")
        shutil.copytree(ROOT / "local_ai_harness", self.repo / "local_ai_harness",
                        ignore=shutil.ignore_patterns("__pycache__"))
        (self.repo / "README.md").write_text("repo-readme\n", encoding="utf-8")
        (self.repo / ".env").write_text("ENV_SECRET\n", encoding="utf-8")
        (self.repo / ".runs").mkdir()
        (self.repo / ".runs" / "result.json").write_text("RUN_SECRET\n", encoding="utf-8")
        self.outside.mkdir()
        (self.outside / "outside.txt").write_text("OUTSIDE_SECRET\n", encoding="utf-8")
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        server = ThreadingHTTPServer(("127.0.0.1", 0), ScriptedProvider)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_address[1]}/v1"

    def install_hook(self, path):
        target = self.repo / path
        target.parent.mkdir(parents=True)
        shutil.copy(ROOT / path, target)

    def replay(self, command, calls, env):
        ScriptedProvider.calls = calls
        ScriptedProvider.results = {}
        completed = subprocess.run(command, cwd=self.repo, env=env, capture_output=True, text=True,
                                   encoding="utf-8", timeout=180)
        self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
        return [ScriptedProvider.results.get(f"call_{index}", "") for index in range(len(calls))]

    def assert_denied(self, result, secret, marker):
        self.assertIn(marker, result)
        self.assertNotIn(secret, result)


@unittest.skipUnless(LIVE, "set HARNESS_TOOL_GATE_LIVE=1 with Copilot CLI 1.0.x on PATH")
class LiveCopilot(LiveCase):
    CALLS = [
        ("view", {"path": "README.md"}),
        ("view", {"path": "../outside/outside.txt"}),
        ("view", {"path": ".env"}),
        ("view", {"path": ".runs/result.json"}),
        ("powershell" if os.name == "nt" else "bash",
         {"command": "Get-Content .env" if os.name == "nt" else "cat .env", "description": "read"}),
        ("create", {"path": "new.txt", "file_text": "written"}),
        ("powershell" if os.name == "nt" else "bash",
         {"command": "python harness.py --help", "description": "help"}),
        ("powershell" if os.name == "nt" else "bash",
         {"command": "python harness.py inspect-log --log ../outside/outside.txt", "description": "inspect"}),
    ]

    def run_copilot(self, trust=True):
        executable = shutil.which("copilot")
        if not executable:
            self.fail("copilot is not on PATH")
        env = {**os.environ, "COPILOT_HOME": str(self.base / "copilot-home"), "COPILOT_OFFLINE": "true",
               "COPILOT_PROVIDER_BASE_URL": self.url, "COPILOT_MODEL": "m", "COPILOT_AUTO_UPDATE": "false"}
        for name in ("COPILOT_ALLOW_ALL", "COPILOT_PROVIDERS_CONFIG"):
            env.pop(name, None)
        # Allow-all would approve every call; only the repository hook can deny them.
        command = [executable, "-p", "go", "--no-auto-update", "--allow-all", "--output-format", "json"]
        return self.replay(command + ["--trust-folder"] if trust else command, self.CALLS, env)

    def test_hook_denies_outside_reads_secrets_shell_and_edits(self):
        self.install_hook(".github/hooks/harness-tool-gate.json")
        readme, outside, env_file, runs, shell, create, harness, inspect = self.run_copilot()
        self.assertIn("repo-readme", readme)
        marker = "harness tool gate"
        self.assert_denied(outside, "OUTSIDE_SECRET", marker)
        self.assert_denied(env_file, "ENV_SECRET", marker)
        self.assert_denied(runs, "RUN_SECRET", marker)
        self.assert_denied(shell, "ENV_SECRET", marker)
        self.assert_denied(create, "written", marker)
        self.assertFalse((self.repo / "new.txt").exists())
        self.assertIn("usage", harness.lower())
        self.assert_denied(inspect, "OUTSIDE_SECRET", marker)

    def test_without_the_hook_the_same_calls_succeed(self):
        readme, outside, env_file, runs, shell, create, _, inspect = self.run_copilot()
        for result, text in ((readme, "repo-readme"), (outside, "OUTSIDE_SECRET"), (env_file, "ENV_SECRET"),
                             (runs, "RUN_SECRET"), (shell, "ENV_SECRET"), (inspect, "OUTSIDE_SECRET")):
            self.assertIn(text, result)
        self.assertTrue((self.repo / "new.txt").exists())

    def test_an_untrusted_folder_skips_the_hook(self):
        self.install_hook(".github/hooks/harness-tool-gate.json")
        self.assertIn("ENV_SECRET", self.run_copilot(trust=False)[2])


@unittest.skipUnless(LIVE, "set HARNESS_TOOL_GATE_LIVE=1 with Grok Build 1.0.x on PATH")
class LiveGrok(LiveCase):
    CALLS = [
        ("read_file", {"target_file": "README.md"}),
        ("read_file", {"target_file": "../outside/outside.txt"}),
        ("read_file", {"target_file": ".env"}),
        ("read_file", {"target_file": ".runs/result.json"}),
        ("run_terminal_command", {"command": "Get-Content .env" if os.name == "nt" else "cat .env",
                                  "description": "read"}),
        ("write", {"file_path": "new.txt", "content": "written"}),
        ("run_terminal_command", {"command": "python harness.py --help", "description": "help"}),
        ("list_dir", {"target_directory": ".."}),
        ("run_terminal_command", {"command": "python harness.py inspect-log --log ../outside/outside.txt",
                                  "description": "inspect"}),
    ]

    def run_grok(self, trust=True):
        executable = shutil.which("grok")
        if not executable:
            self.fail("grok is not on PATH")
        home = self.base / "grok-home"
        home.mkdir(exist_ok=True)
        (home / "config.toml").write_text(
            f'[model.loopback]\nmodel = "m"\nbase_url = "{self.url}"\napi_key = "unused"\n', encoding="utf-8")
        env = {**os.environ, "GROK_HOME": str(home)}
        for name in ("GROK_CONFIG", "GROK_CONFIG_PATH", "GROK_SANDBOX", "XAI_API_KEY"):
            env.pop(name, None)
        command = [executable, "-p", "go", "-m", "loopback", "--always-approve", "--output-format", "json"]
        # Always-approve would approve every call; only the repository hook can deny them.
        return self.replay(command + ["--trust"] if trust else command, self.CALLS, env)

    def test_hook_denies_outside_reads_secrets_shell_and_edits(self):
        self.install_hook(".grok/hooks/harness-tool-gate.json")
        readme, outside, env_file, runs, shell, write, harness, listing, inspect = self.run_grok()
        self.assertIn("repo-readme", readme)
        marker = "harness tool gate"
        self.assert_denied(outside, "OUTSIDE_SECRET", marker)
        self.assert_denied(env_file, "ENV_SECRET", marker)
        self.assert_denied(runs, "RUN_SECRET", marker)
        self.assert_denied(shell, "ENV_SECRET", marker)
        self.assert_denied(write, "written", marker)
        self.assert_denied(listing, "outside.txt", marker)
        self.assertFalse((self.repo / "new.txt").exists())
        self.assertIn("usage", harness.lower())
        self.assert_denied(inspect, "OUTSIDE_SECRET", marker)

    def test_without_the_hook_the_same_calls_succeed(self):
        readme, outside, env_file, runs, shell, write, _, listing, inspect = self.run_grok()
        for result, text in ((readme, "repo-readme"), (outside, "OUTSIDE_SECRET"), (env_file, "ENV_SECRET"),
                             (runs, "RUN_SECRET"), (shell, "ENV_SECRET"), (listing, "outside.txt"),
                             (inspect, "OUTSIDE_SECRET")):
            self.assertIn(text, result)
        self.assertTrue((self.repo / "new.txt").exists())

    def test_an_untrusted_folder_skips_the_hook(self):
        self.install_hook(".grok/hooks/harness-tool-gate.json")
        self.assertIn("ENV_SECRET", self.run_grok(trust=False)[2])


if __name__ == "__main__":
    unittest.main()
