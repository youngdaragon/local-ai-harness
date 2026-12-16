"""Command-line interface for the local AI harness."""
import json
from pathlib import Path

from local_ai_harness.api import (
    AssignRequest, DedupRequest, ImpactRequest, MinutesRequest, ReconcileRequest,
    ReportRequest, SearchRequest, analyze_log, dispatch, inspect_log, judge_media, run_workload,
)
from local_ai_harness.design_guidance import design_guidance
from local_ai_harness.dispatch.task_runner import WORKERS
from local_ai_harness.log_analysis import MODEL, evaluate_logs
from local_ai_harness.paths import ROOT
from local_ai_harness.providers.transports import MODELS
from local_ai_harness.results import RunResult
from local_ai_harness.sandbox_shell import run_sandbox_shell
from local_ai_harness.tasks.workloads import CHOOSE_MODEL, CHOOSE_MODELS


def add_workload_commands(commands):
    def command(name, request):
        parser = commands.add_parser(name)
        parser.set_defaults(workload=request)
        return parser

    orders = command("reconcile", ReconcileRequest)
    orders.add_argument("--details", action="store_true", help="include source records and all unassigned payments")
    orders.add_argument("--orders", required=True, type=Path)
    orders.add_argument("--payments", required=True, type=Path)
    orders.add_argument("--orders-sheet", help="worksheet name for XLSX orders")
    orders.add_argument("--payments-sheet", help="worksheet name for XLSX payments")
    orders.add_argument("--note", type=Path)

    names = command("dedup", DedupRequest)
    names.add_argument("--details", action="store_true", help="return confirmed customers and unresolved evidence")
    names.add_argument("--task-id", help="upstream task ID for the detailed result")
    names.add_argument("--input", required=True, type=Path)
    names.add_argument("--sheet", help="worksheet name for XLSX input")
    names.add_argument("--note", type=Path)

    lookup, change = command("search", SearchRequest), command("impact", ImpactRequest)
    for parser in (lookup, change):
        parser.add_argument("--root", required=True, type=Path)
        parser.add_argument("--glob", default="*")
        parser.add_argument("--related", action="append", default=[])
    lookup.add_argument("--term", required=True)
    change.add_argument("--config", required=True, type=Path)
    change.add_argument("--key", required=True)
    change.add_argument("--new", required=True)

    assignment = command("assign", AssignRequest)
    assignment.add_argument("--rules", required=True, type=Path)
    assignment.add_argument("--text", required=True)

    form = command("report", ReportRequest)
    form.add_argument("--input", required=True, type=Path)
    form.add_argument("--sheet", help="worksheet name for XLSX input")
    form.add_argument("--period", required=True, help="YYYY-MM to filter a date column, or a whole-table title")
    form.add_argument("--reason")
    form.add_argument("--note", type=Path)
    form.add_argument("--reason-code", action="append")

    for parser in (orders, names, lookup, change, assignment, form):
        parser.add_argument("--model", choices=CHOOSE_MODELS, default=CHOOSE_MODEL,
                            help="model for a judgment the rules leave open; the 26b pins about 10 GB of RAM")

    meeting = command("minutes", MinutesRequest)
    group = meeting.add_mutually_exclusive_group(required=True)
    group.add_argument("--audio", type=Path)
    group.add_argument("--transcript", type=Path)
    meeting.add_argument("--language", default="auto")
    meeting.add_argument("--transcribe-only", action="store_true")


def add_dispatch_command(commands):
    parser = commands.add_parser("dispatch", help="dispatch and review a local task")
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--task", choices=WORKERS)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--source-language")
    parser.add_argument("--target-language")
    parser.add_argument("--prompt", help="question for an image or instruction for a document")
    parser.add_argument("--task-id", help="upstream task ID for a new document dispatch")
    parser.add_argument("--handoff", type=Path, help="advisory source observations for a new document dispatch")
    parser.add_argument("--request-id")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--format", dest="log_format", choices=("kv", "jsonl"))
    parser.add_argument("--reviewers", type=Path, help="ordered list of verified free adapters")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--use-jev", action="store_true",
                        help="allow one free Jev routing request on low Laya confidence")
    parser.add_argument("--retry-unavailable", action="store_true",
                        help="on resume, allow one retry of a previously unavailable reviewer")


def build_parser():
    import argparse

    parser = argparse.ArgumentParser(description="Local AI task and log outcome harness")
    commands = parser.add_subparsers(dest="command", required=True)
    sandbox = commands.add_parser("sandbox-shell", help="run a local shell with designated read-only inputs")
    sandbox.add_argument("--input", action="append", type=Path, default=[])
    sandbox.add_argument("--script", required=True, help="POSIX shell script; input paths are positional arguments")
    worker = commands.add_parser("sandbox-worker", help="request an AI worker restricted to designated inputs")
    worker.add_argument("--runtime", choices=("orca", "opencode"), required=True)
    worker.add_argument("--input", action="append", type=Path, required=True)
    add_workload_commands(commands)
    add_dispatch_command(commands)
    inspect = commands.add_parser("inspect-log", help="read the whole log without a request ID or a model")
    inspect.add_argument("--log", type=Path, required=True)
    inspect.add_argument("--format", choices=("kv", "jsonl"), default="kv")
    inspect.add_argument("--source", type=Path, help="check the availability of one named source file")
    guidance = commands.add_parser("design-guidance", help="select design guidance for a request without a model")
    guidance.add_argument("--prompt", required=True)
    guidance.add_argument("--dry-run", action="store_true", help="report the selected path without opening it")
    screen = commands.add_parser("screen-output", help="mark worker output that may break the policy, for review")
    screen.add_argument("--input", type=Path, required=True)
    injection = commands.add_parser("flag-injection", help="mark input lines that read like instructions, for review")
    injection.add_argument("--input", type=Path, action="append", required=True)
    index = commands.add_parser("index", help="embed a folder's text files for semantic search (CPU, incremental)")
    index.add_argument("--root", type=Path, required=True)
    meaning = commands.add_parser("semantic-search", help="find the indexed passages closest to a question")
    meaning.add_argument("--root", type=Path, required=True)
    meaning.add_argument("--query", required=True)
    for command in (index, meaning):
        command.add_argument("--records", type=Path, default=ROOT / ".runs")
    media = commands.add_parser("judge-media", help="ask Laya a choice question about an image or a recording")
    source = media.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--audio", type=Path)
    media.add_argument("--question", required=True)
    media.add_argument("--option", action="append", required=True, help="NAME=DESCRIPTION, at least two")
    run = commands.add_parser("run", help="assess one request in a UTF-8 log")
    run.add_argument("--request-id", required=True)
    run.add_argument("--log", type=Path, required=True)
    run.add_argument("--format", choices=("kv", "jsonl"), default="kv")
    run.add_argument("--model", choices=MODELS, default=MODEL)
    run.add_argument("--free-config", type=Path)
    evaluation = commands.add_parser("eval", help="compare synthetic cases to the existing answers")
    evaluation.add_argument("--ollama", choices=MODELS, help="evaluate through nested JSONL")
    for command in (run, evaluation):
        command.add_argument("--records", type=Path, default=ROOT / ".runs")
        command.add_argument("--ollama-timeout", type=float, default=30)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    if hasattr(args, "workload"):
        options = vars(args).copy()
        request_type = options.pop("workload")
        options.pop("command")
        result = run_workload(request=request_type(**options))
    elif args.command == "sandbox-shell":
        result = run_sandbox_shell(args.script, args.input)
    elif args.command == "sandbox-worker":
        # Neither runtime has a worker launcher that inherits this harness's file policy.
        result = RunResult(1, {"status": "blocked", "reason": "ai_worker_sandbox_unsupported",
                               "runtime": args.runtime, "worker_started": False})
    elif args.command == "dispatch":
        options = vars(args).copy()
        options.pop("command")
        result = dispatch(**options)
    elif args.command == "eval":
        result = evaluate_logs(args.ollama, args.ollama_timeout, args.records)
    elif args.command == "inspect-log":
        result = inspect_log(log=args.log, log_format=args.format, source=args.source)
    elif args.command == "screen-output":
        from local_ai_harness.guards import policy_screen
        result = policy_screen.run(args.input)
    elif args.command == "flag-injection":
        from local_ai_harness.guards import injection_flag
        result = injection_flag.run(args.input)
    elif args.command == "index":
        from local_ai_harness import semantic_index
        result = semantic_index.build(args.root, records=args.records)
    elif args.command == "semantic-search":
        from local_ai_harness import semantic_index
        result = semantic_index.search(args.root, args.query, records=args.records)
    elif args.command == "judge-media":
        options = dict(option.split("=", 1) for option in args.option if "=" in option)
        if len(options) < len(args.option):
            result = RunResult(1, {"error": "options_invalid"})
        else:
            result = judge_media(image=args.image, audio=args.audio, question=args.question, options=options)
    elif args.command == "design-guidance":
        result = design_guidance(args.prompt, dry_run=args.dry_run)
    else:
        result = analyze_log(log=args.log, request_id=args.request_id, log_format=args.format,
                             model=args.model, free_config=args.free_config, records=args.records,
                             ollama_timeout=args.ollama_timeout)
    print(json.dumps(result.payload))
    return result.exit_code
