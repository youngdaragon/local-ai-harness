"""Independent worker entry point for a single local dispatch packet."""
import json
import sys

from local_ai_harness.cli import main


if __name__ == "__main__":
    packet = json.load(sys.stdin)
    if not packet["criteria"] or not packet["task"]:
        sys.exit(1)
    sys.argv[1:] = [
        "run", "--request-id", packet["request_id"], "--format", packet["format"],
        "--log", "input.log", "--records", "records", "--model", packet["model"],
    ]
    sys.exit(main())
