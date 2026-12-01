"""Independent worker entry point for a single local dispatch packet."""
import json
from pathlib import Path
import sys

from local_ai_harness.log_analysis import analyze_log


if __name__ == "__main__":
    packet = json.load(sys.stdin)
    if not packet["criteria"] or not packet["task"]:
        sys.exit(1)
    result = analyze_log(
        log=Path("input.log"), request_id=packet["request_id"], log_format=packet["format"],
        model=packet["model"], records=Path("records"),
    )
    print(json.dumps(result.payload))
    sys.exit(result.exit_code)
