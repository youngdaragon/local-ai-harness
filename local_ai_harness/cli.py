"""Command-line interface for the local AI harness."""
import json
from pathlib import Path

from local_ai_harness.log_analysis import INPUT_BYTES, MODEL, assess, fields, read_local, valid_free_config
from local_ai_harness.paths import ROOT
from local_ai_harness.providers.transports import MODELS, InputError, strict_json


def save_record(directory, entry):
    from tempfile import NamedTemporaryFile
    from uuid import uuid4

    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{uuid4().hex}.json"
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=directory, suffix=".tmp", delete=False,
    ) as file:
        try:
            json.dump(entry, file, ensure_ascii=True)
            file.write("\n")
            file.close()
            Path(file.name).replace(destination)
        finally:
            Path(file.name).unlink(missing_ok=True)


def evaluate(model, timeout):
    cases = strict_json(read_local(ROOT / "fixtures/cases.json", INPUT_BYTES))["cases"]
    answers = strict_json(read_local(ROOT / "fixtures/answers.json", INPUT_BYTES))["answers"]
    expected = {row["id"]: row["expected"] for row in answers}
    inputs, entries = [], []
    for case in cases:
        request_id = case["target_request_id"]
        log = case["log"]
        log_format = "kv"
        if model:
            # Exercise the independently verified path using the same cases and line numbers.
            rows = [fields(line, "kv") for line in log.split("\n")]
            for row in rows:
                if row.get("event") == "request_end":
                    row["result"] = {key: row.pop(key) for key in ("outcome", "error") if key in row}
            log = "\n".join(json.dumps(row) for row in rows)
            log_format = "jsonl"
        inputs.append({"id": case["id"], "request_id": request_id, "format": log_format, "log": log})
        report = assess(log, request_id, log_format, model=model or MODEL, ollama_timeout=timeout)
        entries.append({
            "id": case["id"], "passed": not report["needs_review"] and report["result"] == expected[case["id"]],
            **report,
        })
    return inputs, {
        "passed": sum(entry["passed"] for entry in entries), "total": len(entries), "cases": entries,
    }


def main():
    import argparse
    from local_ai_harness.dispatch.runner import add_command, dispatch

    parser = argparse.ArgumentParser(description="Local AI task and log outcome harness")
    commands = parser.add_subparsers(dest="command", required=True)
    from local_ai_harness.tasks import workloads
    workloads.add_commands(commands)
    add_command(commands)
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
    args = parser.parse_args()

    try:
        if hasattr(args, "workload"):
            return workloads.run(args)
        if args.command == "dispatch":
            return dispatch(args)
        if not 0 < args.ollama_timeout <= 60:
            raise InputError("invalid_timeout")
        if args.command == "eval":
            raw, report = evaluate(args.ollama, args.ollama_timeout)
            exit_code = int(report["passed"] != report["total"])
        else:
            if not 0 < len(args.request_id) <= 256:
                raise InputError("invalid_request_id")
            log = read_local(args.log, INPUT_BYTES)
            raw = {"request_id": args.request_id, "format": args.format, "log": log}
            config = strict_json(read_local(args.free_config, 4096)) if args.free_config else None
            if args.free_config and not valid_free_config(config):
                raise InputError("invalid_config")
            report = assess(log, args.request_id, args.format, model=args.model,
                            ollama_timeout=args.ollama_timeout, free_config=config)
            exit_code = 2 if report["needs_review"] else 0
    except InputError as error:
        print(json.dumps({"error": str(error)}))
        return 1
    except (OSError, UnicodeError, ValueError, RecursionError):
        print(json.dumps({"error": "unreadable_or_invalid_input"}))
        return 1

    try:
        save_record(args.records, {"input": raw, "report": report})
    except OSError:
        print(json.dumps({"error": "record_write_failure", "report": report}))
        return 1
    print(json.dumps(report))
    return exit_code
