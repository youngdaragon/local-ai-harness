"""CLI for the single-function library example."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from local_ai_harness.providers.transports import InputError, strict_json

from . import runner


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=runner.HERE.parents[1] / ".runs" / "library-single-function")
    subcommands = parser.add_subparsers(dest="command", required=True)
    for command in ("generate", "negative-control"):
        subcommands.add_parser(command).add_argument("--suite", type=Path)
    subcommands.add_parser("apply").add_argument("--input", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "apply":
            packet = strict_json(args.input.read_bytes())
            print(json.dumps(runner.apply_active(args.runs, packet)))
            return 0

        control = args.command == "negative-control"
        evaluate = runner.negative_control if control else runner.generate
        report = evaluate(args.suite, args.runs)
    except (InputError, OSError, ValueError, TypeError, KeyError, RecursionError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 1

    print(json.dumps({key: report[key] for key in ("status", "score", "executed_cases", "failure", "metrics",
                                                   "elapsed_ms", "report")}))
    if control:
        failures = [failure for case in report["cases"] for failure in case["failures"]]
        return 0 if failures and all(failure["kind"] == "assertion" for failure in failures) else 1
    return 0 if report["status"] == "accepted" else 2


if __name__ == "__main__":
    raise SystemExit(main())
