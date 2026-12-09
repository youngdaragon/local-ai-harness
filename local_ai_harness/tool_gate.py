"""Deny-by-default gate for Copilot CLI and Grok Build tool calls in this repository.

Both CLIs pass each tool call to the repository's PreToolUse hook as JSON on stdin.
The gate prints a deny reply unless the call reads inside the repository (outside
`.env` files and `.runs`) or runs a plain `python harness.py` command from the
repository root. It never approves a call: an allowed call still goes through the
CLI's own permission checks.
"""
import json
import os
from pathlib import Path
import re
import sys
import threading
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
INPUT_LIMIT = 1 << 20
# Copilot lets a call run when its hook passes timeoutSec (30 in the hook file), so the
# gate denies on its own after this many seconds, leaving the rest for Python to start.
DEADLINE = 10
REASON = "harness tool gate: "

READS = {"copilot": {"view": "path"}, "grok": {"read_file": "target_file", "list_dir": "target_directory"}}
SHELLS = {"copilot": {"powershell", "bash"}, "grok": {"run_terminal_command"}}
# Tools that neither read files nor run commands: skills, questions to the user, and
# reading or stopping a shell that the gate already allowed.
PASSIVE = {
    "copilot": {"skill", "ask_user", "read_powershell", "list_powershell", "stop_powershell",
                "read_bash", "list_bash", "stop_bash"},
    "grok": {"ask_user_question", "get_command_or_subagent_output", "kill_command_or_subagent"},
}
# Any character that could chain, substitute, redirect or expand in PowerShell, cmd or sh
# is missing from this set, so an allowed command runs harness.py and nothing else.
# Letters and digits of any script stay allowed for prompts such as design-guidance.
HARNESS_COMMAND = re.compile(r"python harness\.py(?: [\w \-./\\:=,+*?'\"]*)?")


def _inside(base, resolved):
    """Return resolved relative to base, comparing letters exactly, or None when outside.

    realpath spells existing folders as stored, and an exact comparison keeps a sibling
    folder that differs only in letter case outside, unlike commonpath on Windows.
    """
    if resolved == base:
        return "."
    prefix = base if base.endswith(os.sep) else base + os.sep  # a root such as C:\ keeps its separator
    return resolved[len(prefix):] if resolved.startswith(prefix) else None


def _target(path, cwd, root):
    """Return the resolved path when it stays inside root and avoids secrets, else None."""
    if not isinstance(path, str) or not path or "\0" in path:
        return None
    candidate = Path(os.path.expanduser(path))
    if not candidate.is_absolute():
        candidate = Path(cwd) / candidate
    resolved = os.path.realpath(candidate)
    inside = _inside(os.path.realpath(root), resolved)
    if inside is None:
        return None
    for part in Path(inside).parts:
        name = part.rstrip(". ").casefold()
        if ":" in part or name == ".runs" or (
                (name.endswith(".env") or ".env." in name) and not name.endswith(".env.example")):
            return None
    return resolved


def decide(cli, tool, args, cwd, root=ROOT):
    """Return a deny reason, or None when the gate has no objection."""
    if not isinstance(tool, str) or not isinstance(args, dict) or not isinstance(cwd, str):
        return "malformed tool call"
    if tool in PASSIVE[cli]:
        return None
    if tool in READS[cli]:
        if _target(args.get(READS[cli][tool]), cwd, root) is None:
            return "path is outside the repository or holds secrets"
        return None
    if tool in SHELLS[cli]:
        command = args.get("command")
        if not isinstance(command, str) or not HARNESS_COMMAND.fullmatch(command.strip()):
            return "only plain `python harness.py` commands may run"
        if os.path.realpath(cwd) != os.path.realpath(root):
            return "harness commands run only from the repository root"
        return None
    return f"tool {tool!r} is not allowed"


def _call(cli, event):
    if not isinstance(event, dict):
        raise ValueError("event is not an object")
    if cli == "copilot":
        args = event.get("toolArgs")
        if isinstance(args, str):
            args = json.loads(args)
    else:
        if event.get("toolInputTruncated") is not False:
            raise ValueError("tool input was truncated")
        args = event.get("toolInput")
    return event.get("toolName"), args, event.get("cwd")


def _reply(cli, reason):
    reason = REASON + reason
    return json.dumps({"permissionDecision": "deny", "permissionDecisionReason": reason} if cli == "copilot"
                      else {"decision": "deny", "reason": reason})


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0] not in READS:
        print("usage: python -m local_ai_harness.tool_gate copilot|grok", file=sys.stderr)
        return 2
    cli = argv[0]
    start = monotonic()
    answered = threading.Lock()

    def give_up():
        if answered.acquire(blocking=False):
            print(_reply(cli, f"no decision within {DEADLINE} seconds"), flush=True)
            os._exit(0)

    watchdog = threading.Timer(DEADLINE, give_up)
    watchdog.daemon = True
    watchdog.start()
    try:
        data = sys.stdin.buffer.read(INPUT_LIMIT + 1)
        if len(data) > INPUT_LIMIT:
            raise ValueError("event is too large")
        reason = decide(cli, *_call(cli, json.loads(data)))
    except (ValueError, TypeError, RecursionError) as error:
        reason = f"unreadable tool call ({error})"
    if not answered.acquire(blocking=False):
        threading.Event().wait()  # the watchdog is replying and ends the process
    watchdog.cancel()
    if monotonic() - start >= DEADLINE:  # the timer fired late and lost the race
        reason = f"no decision within {DEADLINE} seconds"
    if reason is not None:
        print(_reply(cli, reason), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
