import json
import sys

from library import Library


def detach(value):
    return json.loads(json.dumps(value, allow_nan=False))


def clear_nested(value):
    if isinstance(value, dict):
        for child in list(value.values()):
            clear_nested(child)
        value.clear()
    elif isinstance(value, list):
        for child in value:
            clear_nested(child)
        value.clear()


packet = json.load(sys.stdin)
supplied = packet.get("snapshot")
before = detach(supplied)
library = Library() if supplied is None else Library(supplied)
results = [library.apply(*event) for event in packet["events"]]

if packet.get("detach"):
    exported = library.snapshot()
    old = detach(exported)
    restored = Library(exported)
    results.append(library.apply(*packet["followup"]))
    results.append(exported == old)
    live_before = detach(library.snapshot())
    restored_before = detach(restored.snapshot())
    clear_nested(exported)
    results.append(library.snapshot() == live_before)
    results.append(restored.snapshot() == restored_before)
    results.append(restored.apply(*packet["followup"]))
    results.append(exported == {})

json.dump({"results": results, "snapshot": detach(library.snapshot()),
           "input_unchanged": supplied == before}, sys.stdout)
