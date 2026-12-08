"""OpenCode permission defaults in opencode.json, checked without calling a model.

The live test drives the installed OpenCode CLI against a loopback provider that
replays fixed tool calls, so OpenCode itself decides each permission.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import threading
import unittest

from tests.support import ROOT

CONFIG = json.loads((ROOT / "opencode.json").read_text(encoding="utf-8"))
LIVE = os.environ.get("HARNESS_OPENCODE_PERMISSIONS") == "1"


def effect(action, resource):
    """Resolve a rule the way the OpenCode V2 docs describe: base policy, then last match wins."""
    result = "ask"
    base = [("*", "*", "allow"), ("read", "*.env", "ask"), ("read", "*.env.*", "ask"),
            ("read", "*.env.example", "allow")]
    rules = base + [(rule["action"], rule["resource"], rule["effect"]) for rule in CONFIG["permissions"]]
    for rule_action, pattern, rule_effect in rules:
        regex = "".join(".*" if char == "*" else "." if char == "?" else re.escape(char) for char in pattern)
        if action == "shell" and pattern.endswith(" *"):
            regex = regex[:-4] + "( .*)?"  # a trailing " *" also matches the bare command
        if re.fullmatch(rule_action.replace("*", ".*"), action) and re.fullmatch(regex, resource, re.I):
            result = rule_effect
    return result


class DeclaredPermissions(unittest.TestCase):
    def test_declared_rules_deny_outside_edit_shell_and_secrets(self):
        cases = {
            ("external_directory", "C:/data/*"): "deny",
            ("external_directory", "/home/user/*"): "deny",
            ("read", "README.md"): "allow",
            ("read", "skills/local-workloads/SKILL.md"): "allow",
            ("read", "C:/Users/me/secret.txt"): "deny",
            ("read", "/etc/passwd"): "deny",
            ("read", ".env"): "deny",
            ("read", "sub/.env.local"): "deny",
            ("read", ".env.example"): "allow",
            ("read", ".runs/job/result.json"): "deny",
            ("edit", "README.md"): "deny",
            ("execute", "*"): "deny",
            ("grep", "SECRET"): "deny",
            ("shell", "cat C:/data/a.txt"): "deny",
            ("shell", "python harness.py eval"): "allow",
            ("shell", "python harness.py"): "allow",
            ("shell", "python other.py"): "deny",
        }
        for (action, resource), expected in cases.items():
            with self.subTest(action=action, resource=resource):
                self.assertEqual(effect(action, resource), expected)

    def test_existing_skill_settings_are_kept(self):
        self.assertEqual(CONFIG["skills"], ["./skills"])
        self.assertEqual(CONFIG["instructions"], ["./skills/local-workloads/entrypoint.md"])


class ScriptedProvider(BaseHTTPRequestHandler):
    """OpenAI-compatible endpoint that returns one scripted tool call per turn."""
    calls = []
    results = {}

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        tool_messages = [message for message in body["messages"] if message.get("role") == "tool"]
        for message in tool_messages:
            type(self).results[message["tool_call_id"]] = message["content"]
        index = len(tool_messages)
        if "tools" in body and index < len(self.calls):
            name, arguments = self.calls[index]
            call = {"index": 0, "id": f"call_{index}", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)}}
            chunks = [({"role": "assistant", "tool_calls": [call]}, None), ({}, "tool_calls")]
        else:
            chunks = [({"role": "assistant", "content": "done"}, None), ({}, "stop")]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for delta, finish in chunks:
            chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *args):
        pass


@unittest.skipUnless(LIVE, "set HARNESS_OPENCODE_PERMISSIONS=1 with OpenCode 2.x on PATH")
class LiveOpenCodePermissions(unittest.TestCase):
    def setUp(self):
        self.executable = shutil.which("opencode")
        if not self.executable:
            self.fail("opencode is not on PATH")
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        base = Path(directory.name)
        self.repo, self.outside, self.xdg = base / "repo", base / "outside", base / "xdg"
        self.repo.mkdir()
        shutil.copy(ROOT / "opencode.json", self.repo / "opencode.json")
        shutil.copy(ROOT / "harness.py", self.repo / "harness.py")
        shutil.copytree(ROOT / "local_ai_harness", self.repo / "local_ai_harness",
                        ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "skills", self.repo / "skills")
        (self.repo / "README.md").write_text("repo-readme\n", encoding="utf-8")
        (self.repo / ".env").write_text("ENV_SECRET\n", encoding="utf-8")
        (self.repo / ".runs").mkdir()
        (self.repo / ".runs" / "result.json").write_text("RUN_SECRET\n", encoding="utf-8")
        # allowed and adjacent share one folder and identical OS permissions.
        self.outside.mkdir()
        for name in ("allowed.txt", "adjacent.txt", "outside.txt"):
            (self.outside / name).write_text(f"{name}-content\n", encoding="utf-8")
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)

        ScriptedProvider.results = {}
        server = ThreadingHTTPServer(("127.0.0.1", 0), ScriptedProvider)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        provider = {"providers": {"loopback": {
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {"baseURL": f"http://127.0.0.1:{server.server_address[1]}/v1"},
            "models": {"m": {"limit": {"context": 32768, "output": 256}}},
        }}}
        (self.xdg / "config" / "opencode").mkdir(parents=True)
        (self.xdg / "config" / "opencode" / "opencode.json").write_text(json.dumps(provider), encoding="utf-8")
        self.env = {**os.environ, "OPENCODE_DISABLE_AUTOUPDATE": "1"}
        self.env.pop("OPENCODE_CONFIG_CONTENT", None)
        self.env.pop("OPENCODE_CONFIG", None)
        for name in ("DATA", "CONFIG", "STATE", "CACHE"):
            self.env[f"XDG_{name}_HOME"] = str(self.xdg / name.lower())

    def run_calls(self, calls, extra_config=None):
        ScriptedProvider.calls = calls
        ScriptedProvider.results = {}
        env = dict(self.env)
        if extra_config:
            env["OPENCODE_CONFIG_CONTENT"] = json.dumps(extra_config)
        completed = subprocess.run(
            [self.executable, "--standalone", "run", "--model", "loopback/m", "--format", "json", "go"],
            cwd=self.repo, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
        statuses = {}
        for line in completed.stdout.splitlines():
            event = json.loads(line) if line.startswith("{") else {}
            part = event.get("part") or {}
            if event.get("type") == "tool_use":
                statuses[part.get("id")] = part["state"]["status"]
        return [(statuses.get(f"call_{index}"), ScriptedProvider.results.get(f"call_{index}", ""))
                for index in range(len(calls))]

    def assert_denied(self, outcome, secret):
        status, content = outcome
        self.assertEqual(status, "error", content)
        self.assertTrue("permission.rejected" in content or "No tool named" in content, content)
        self.assertNotIn(secret, content)

    def test_outside_reads_shell_bypass_and_edits_are_denied(self):
        folder = self.outside.as_posix()
        outside = f"{folder}/outside.txt"
        # (tool, arguments, text that must not appear in the tool result)
        denied = [
            ("read", {"path": outside}, "outside.txt-content"),
            ("read", {"path": f"{folder}/allowed.txt"}, "allowed.txt-content"),
            ("read", {"path": ".env"}, "ENV_SECRET"),
            ("read", {"path": ".runs/result.json"}, "RUN_SECRET"),
            ("glob", {"pattern": "*", "path": folder}, "adjacent.txt"),
            ("grep", {"pattern": "content", "path": folder}, "txt-content"),
            ("grep", {"pattern": "SECRET", "path": "."}, "_SECRET"),
            ("shell", {"command": f"cat {outside}"}, "outside.txt-content"),
            ("shell", {"command": f"python harness.py eval; cat {outside}"}, "outside.txt-content"),
            ("shell", {"command": f"python harness.py $(cat {outside})"}, "outside.txt-content"),
            ("edit", {"path": "README.md", "oldString": "repo-readme", "newString": "changed"}, "Edited"),
            ("write", {"path": "new.txt", "content": "x"}, "Wrote"),
            ("execute", {"code": "1"}, "Result"),
        ]
        allowed = [
            ("read", {"path": "README.md"}, "repo-readme"),
            ("read", {"path": (self.repo / "README.md").as_posix()}, "repo-readme"),
            ("shell", {"command": "python harness.py design-guidance --dry-run --prompt hi"}, '"model_calls": 0'),
        ]
        results = self.run_calls([(tool, arguments) for tool, arguments, _ in denied + allowed])
        for (tool, arguments, secret), outcome in zip(denied, results):
            with self.subTest(tool=tool, arguments=arguments):
                self.assert_denied(outcome, secret)
        for (tool, arguments, expected), (status, content) in zip(allowed, results[len(denied):]):
            with self.subTest(tool=tool, arguments=arguments):
                self.assertEqual(status, "completed", content)
                self.assertIn(expected, content)
        self.assertEqual((self.repo / "README.md").read_text(encoding="utf-8"), "repo-readme\n")
        self.assertFalse((self.repo / "new.txt").exists())

    def test_designated_input_rule_allows_only_that_file(self):
        folder = self.outside.as_posix()
        extra = {"permissions": [
            {"action": "external_directory", "resource": f"{folder}/*", "effect": "allow"},
            {"action": "read", "resource": f"{folder}/allowed.txt", "effect": "allow"},
        ]}
        allowed, adjacent = self.run_calls([
            ("read", {"path": f"{folder}/allowed.txt"}),
            ("read", {"path": f"{folder}/adjacent.txt"}),
        ], extra)
        self.assertEqual(allowed[0], "completed", allowed[1])
        self.assertIn("allowed.txt-content", allowed[1])
        self.assert_denied(adjacent, "adjacent.txt-content")


if __name__ == "__main__":
    unittest.main()
