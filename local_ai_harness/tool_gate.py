"""Deny-by-default gate for Copilot CLI and Grok Build tool calls in this repository.

Both CLIs pass each tool call to the repository's PreToolUse hook as JSON on stdin.
The gate prints a deny reply unless the call reads inside the repository (outside
`.env` files and `.runs`) or runs a plain `python harness.py` command from the
repository root. Every file or folder that such a command names must stay inside the
repository too, so the limit holds only for calls that pass this gate; a person running
harness.py in a terminal keeps any path. It never approves a call: an allowed call still
goes through the CLI's own permission checks.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import shlex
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
# One harness argument: text in single or double quotes with no quote inside and no
# backslash at the end, or a bare word. bash and PowerShell then split the command the
# same way; they may still read backslashes differently, so the gate checks both readings.
HARNESS_TOKEN = re.compile(r" +(?:'([^'\"]*[^'\"\\])'|\"([^'\"]*[^'\"\\])\"|([^ '\"]+))(?= |$)")
# Options whose files the harness keeps as its own state, which belongs in `.runs`.
STATE_OPTIONS = {"job", "records"}


def _inside(base, resolved):
    """Return resolved relative to base, comparing letters exactly, or None when outside.

    realpath spells existing folders as stored, and an exact comparison keeps a sibling
    folder that differs only in letter case outside, unlike commonpath on Windows.
    """
    if resolved == base:
        return "."
    prefix = base if base.endswith(os.sep) else base + os.sep  # a root such as C:\ keeps its separator
    return resolved[len(prefix):] if resolved.startswith(prefix) else None


def _target(path, cwd, root, state=False):
    """Return the resolved path when it stays inside root and avoids secrets, else None.

    `.runs` counts as a secret unless state is true.
    """
    if not isinstance(path, str) or not path or "\0" in path:
        return None
    candidate = Path(os.path.expanduser(path))
    if os.name == "nt" and bool(candidate.drive) != bool(candidate.root):
        # C:name and \name depend on the process's current drive and folder, and Git Bash
        # rewrites a /name argument before Python sees it.
        return None
    if not candidate.is_absolute():
        candidate = Path(cwd) / candidate
    resolved = os.path.realpath(candidate)
    # realpath keeps the rest of a path as written when it cannot follow a link, so the
    # part that exists must resolve completely; a new file below it holds no link.
    existing = resolved
    while True:
        try:
            os.lstat(existing)
            break
        except (FileNotFoundError, NotADirectoryError):
            if os.path.dirname(existing) == existing:
                return None
            existing = os.path.dirname(existing)
        except OSError:  # a part that exists but cannot be examined
            return None
    try:
        if os.path.realpath(existing, strict=True) != existing:
            return None
    except OSError:
        return None
    inside = _inside(os.path.realpath(root), resolved)
    if inside is None:
        return None
    for part in Path(inside).parts:
        name = part.rstrip(". ").casefold()
        if ":" in part or (name == ".runs" and not state) or (
                (name.endswith(".env") or ".env." in name) and not name.endswith(".env.example")):
            return None
    return resolved


def _harness_argvs(command):
    """Return the argument lists bash and PowerShell would pass to harness.py, or None."""
    rest, end, words = command.strip()[len("python harness.py"):], 0, []
    for match in HARNESS_TOKEN.finditer(rest):
        if match.start() != end:
            return None
        end = match.end()
        quoted, bare = match.group(1) or match.group(2), match.group(3)
        # bash expands * and ?; PowerShell splits a,b into two arguments, may drop --, and
        # may split an option joined to its value at a dot.
        if bare is not None and (re.search(r"[*?,]", bare) or bare == "--"
                                 or bare.startswith("-") and not re.fullmatch(r"-[A-Za-z0-9-]*", bare)):
            return None
        words.append(bare if quoted is None else quoted)
    if end != len(rest):
        return None
    try:
        posix = shlex.split(rest)
    except ValueError:
        return None
    return [words] if posix == words else [words, posix]


def _path_actions(parser, namespace=None):
    """Yield (subcommand, action) for each option of type Path, or only the chosen command's."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                if namespace is None or getattr(namespace, action.dest, None) == name:
                    yield from ((name, found) for _, found in _path_actions(sub, namespace))
        elif action.type is Path:
            yield None, action


def _path_options(parser):
    """Map each harness subcommand to its long options that name a file or folder."""
    options = {name: set() for action in parser._actions
               if isinstance(action, argparse._SubParsersAction) for name in action.choices}
    for name, action in _path_actions(parser):
        options[name].add(max(action.option_strings, key=len))
    return options


def _harness_paths(command, root):
    """Return a deny reason when a harness command names a path outside root, else None."""
    argvs = _harness_argvs(command)
    if argvs is None:
        return "harness arguments must be bare words or plain quoted text"
    try:
        from local_ai_harness.cli import build_parser
        for argv in argvs:
            parser = build_parser()
            try:
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    namespace = parser.parse_args(argv)
            except SystemExit:
                continue  # the harness stops at the same help text or usage error before opening a file
            for _, action in _path_actions(parser, namespace):
                value = getattr(namespace, action.dest)
                given = value is not action.default
                if not given and isinstance(value, Path):
                    value = root / value.relative_to(ROOT)  # a default such as .runs, in the checked root
                for path in [str(path) for path in (value if isinstance(value, list) else [value])
                             if path is not None]:
                    state = action.dest in STATE_OPTIONS
                    # Git Bash rewrites the part after = in a typed x=/y before Python sees it.
                    resolved = None if given and "=" in path else _target(path, str(root), root, state)
                    if action.dest == "job" and resolved is not None:
                        # dispatch resolves the job path and opens a lock beside the result.
                        resolved = _target(resolved + ".lock", str(root), root, state)
                    if resolved is None:
                        return f"harness path {path!r} is outside the repository or holds secrets"
    except Exception as error:  # a command the gate cannot check does not run
        return f"harness arguments could not be checked ({type(error).__name__})"
    return None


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
        return _harness_paths(command, root)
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
            # The real stdout, since an argument check may have redirected sys.stdout.
            print(_reply(cli, f"no decision within {DEADLINE} seconds"), file=sys.__stdout__, flush=True)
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
