"""Local test adapter for fixtures/nested-example.jsonl."""
import json
import sys

packet = json.load(sys.stdin)
assert packet["records"] == [[3, "FAILED"]]
assert packet["limits"]["calls"] == 1
assert set(packet) == {"version", "task", "records", "limits"}
print(json.dumps({
    "outcome": "reviewed",
    "result": {"decision": "FAILED", "evidence_lines": [3]},
}))
