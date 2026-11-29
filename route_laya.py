"""Call the official, project-isolated Laya decision API."""
import json
from pathlib import Path
import os
import sys


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / ".runs"
    os.environ["HF_HOME"] = str(root / "laya-cache")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "0" if sys.argv[1:] == ["--preload"] else "1"
    sys.path.insert(0, str(root / "laya"))
    try:
        from laya import Router
        router = Router(device="cpu")
        if sys.argv[1:] == ["--preload"]:
            router.preload(["english"])
            print(json.dumps({"checkpoint": "convaiinnovations/laya"}))
            sys.exit(0)
        packet = json.load(sys.stdin)
        options = packet.pop("candidates")
        options["hold"] = "Choose this when the evidence does not support a worker choice."
        response = router.predict(
            packet,
            {"worker": {"type": "choice", "instructions": "Select the best evaluated "
                        "worker to meet the criteria and address any revision.",
                        "criteria": options}},
            model="english",
        )
        answer = response["answers"]["worker"]
        print(json.dumps({"selected": answer.get("choice"),
                          "confidence": answer.get("answer_confidence")}))
    except Exception as error:
        print(json.dumps({"failure": type(error).__name__,
                          "detail": str(error)[:300]}, ensure_ascii=True))
        sys.exit(1)
