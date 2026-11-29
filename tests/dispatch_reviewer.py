import json
import os
import sys

packet = json.load(sys.stdin)
assert "DISPATCH_TEST_SECRET" not in os.environ
assert packet["criteria"] and packet["task"]
assert "request_id" not in packet and "log" not in packet
assert packet["evidence"]["evidence_lines"] == [3]
outcome = sys.argv[1]
print(json.dumps({"outcome": outcome, "reason": "check evidence again" if outcome == "revise" else None}))
