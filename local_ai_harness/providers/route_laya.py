"""Call the project-isolated Laya decision API."""
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

from local_ai_harness.paths import ROOT


@lru_cache(maxsize=1)
def router(preload=False):
    root = Path(os.environ.get("HARNESS_LAYA_ROOT", ROOT / ".runs"))
    os.environ["HF_HOME"] = str(root / "laya-cache")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "0" if preload else "1"
    sys.path.insert(0, str(root / "laya"))
    from laya import Router
    return Router(device="cpu")


def predict(packet):
    options = {**packet["candidates"], "hold": "Choose this when the evidence does not support a worker choice."}
    state = {k: v for k, v in packet.items() if k != "candidates"}
    response = router().predict(state, {"worker": {
        "type": "choice", "instructions": "Select the best evaluated worker to meet the criteria and address any revision.",
        "criteria": options}}, model="english")
    answer = response["answers"]["worker"]
    return {"selected": answer.get("choice"), "confidence": answer.get("answer_confidence")}


def resolve_worker(candidates, code, answer, ms):
    selected = answer.get("selected")
    confidence = answer.get("confidence")
    if (code == "0" and isinstance(selected, str) and selected in candidates
            and type(confidence) in (int, float) and 0.65 <= confidence <= 1):
        return selected, {"reason": "laya", "elapsed_ms": ms, "details": answer}
    return next(iter(candidates)), {
        "reason": "evaluated_fallback", "elapsed_ms": ms,
        "failure": answer.get("failure", (
            "below_confidence" if isinstance(selected, str) and selected in candidates
            else "no_choice" if code == "0" else code
        )),
        "details": {key: answer[key] for key in ("selected", "confidence") if key in answer},
    }


def main():
    try:
        if sys.argv[1:] == ["--preload"]:
            router(True).preload(["english"])
            print(json.dumps({"checkpoint": "convaiinnovations/laya"}))
        else:
            print(json.dumps(predict(json.load(sys.stdin))))
    except Exception as error:
        print(json.dumps({"failure": type(error).__name__, "detail": str(error)[:300]}))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
