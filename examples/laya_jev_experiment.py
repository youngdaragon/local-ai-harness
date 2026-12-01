"""Run paired Laya/Jev routing on the repository's synthetic KV fixtures."""
import argparse
from http.client import HTTPSConnection, HTTPException
import json
import os
from pathlib import Path
import sys
from time import monotonic

from local_ai_harness.dispatch.runner import CRITERIA, WORKERS, select_worker, work
from local_ai_harness.log_analysis import ask_ollama, assess, elapsed, review_packet, scan
from local_ai_harness.paths import ROOT
from local_ai_harness.providers.transports import strict_json


JEV_MODEL = "jev-1.13-free"
CHOICES = {
    "rules": "Use deterministic parsing and exact request ID and event matching.",
    "local_model": "Use the registered local model to verify normalized outcome evidence.",
}


def ask_jev(request, packet):
    from local_ai_harness.providers import gateway
    try:
        with gateway.call(JEV_MODEL, "choose experiment execution method"):
            return _request_jev(request, packet)
    except gateway.UpstreamFailure as error:
        return {"failure": str(error), "calls": 0}


def _request_jev(request, packet):
    payload = {
        "model": JEV_MODEL,
        "state": json.dumps({"request": request, "completion_criteria": packet["criteria"]}),
        "questions": {"route": {
            "type": "choice",
            "instructions": "Choose the execution method best suited to meeting the completion criteria.",
            "criteria": CHOICES,
        }},
    }
    attempt = {"request": payload, "calls": 1}
    start = monotonic()
    connection = HTTPSConnection("opencode.ai", timeout=12)
    try:
        connection.request("POST", "/inference/systemone/v1/systemone",
                           json.dumps(payload), {"Content-Type": "application/json"})
        response = connection.getresponse()
        attempt["http_status"] = response.status
        raw = response.read(32769)
        attempt["raw_response"] = raw.decode("utf-8", errors="replace")
        if response.status != 200:
            attempt["failure"] = f"http_{response.status}"
        elif len(raw) > 32768:
            attempt["failure"] = "output_limit"
        else:
            answer = strict_json(raw)
            route = answer["answers"]["route"]
            usage = answer["usage"]
            probabilities = route["probabilities"]
            confidence = route["confidence"]
            if (answer["model"] != JEV_MODEL or usage["cost"] != 0
                    or usage["opencode"]["billing_source"] != "free"):
                attempt["failure"] = "unexpected_model_or_billing"
            elif (route["type"] != "choice" or route["choice"] not in CHOICES
                  or type(confidence) not in (int, float) or not 0 <= confidence <= 1
                  or not isinstance(probabilities, dict) or probabilities.keys() != CHOICES.keys()
                  or any(type(p) not in (int, float) or not 0 <= p <= 1
                         for p in probabilities.values())
                  or probabilities[route["choice"]] != max(probabilities.values())):
                attempt["failure"] = "invalid_choice"
            else:
                attempt.update(choice=route["choice"], confidence=confidence,
                               probabilities=probabilities, usage=usage)
    except (OSError, HTTPException, ValueError, KeyError, TypeError, RecursionError) as error:
        attempt.update(failure=type(error).__name__, detail=str(error))
    finally:
        connection.close()
    attempt["elapsed_ms"] = elapsed(start)
    return attempt


def execute_choice(choice, request, model):
    start = monotonic()
    if choice == "rules":
        artifact = assess(request["log"], request["request_id"], request["format"], model=model)
        return {"artifact": artifact, "elapsed_ms": elapsed(start),
                "failure": (artifact["review"] or {}).get("reason")}

    (decision, _), lines, reason = scan(request["log"], request["request_id"], request["format"])
    if decision not in ("OK", "FAILED") or not lines:
        return {"artifact": None, "failure": f"local_model_ineligible:{reason}",
                "elapsed_ms": elapsed(start)}
    metrics, verified = ask_ollama(
        model, 11434, 30, review_packet([[line, decision] for line in lines]), decision, lines,
    )
    if not verified:
        return {"artifact": None, "failure": metrics["reason"], "ollama": metrics,
                "elapsed_ms": elapsed(start)}
    artifact = assess(request["log"], request["request_id"], request["format"], model=model)
    artifact["stages"]["ollama"] = metrics
    return {"artifact": artifact, "model": model, "failure": None, "elapsed_ms": elapsed(start)}


def run_case(arm, request, packet, directory, jev=ask_jev):
    start = monotonic()
    model, laya = select_worker(packet, [])
    attempt = {"assignment": "existing", "assigned_model": model, "laya": laya, "jev": None}
    if arm == "B" and laya.get("failure") == "below_confidence":
        attempt["jev"] = jev(request, packet)
        choice = attempt["jev"].get("choice")
        if choice:
            selected = execute_choice(choice, request, model)
            if selected.get("failure") is None:
                attempt.update(assignment=choice, assigned_model=model if choice == "local_model" else None)
                attempt["execution"] = selected
            else:
                attempt["failed_execution"] = selected
    if attempt["assignment"] == "existing":
        attempt["execution"] = work(request, packet, model, directory)
    attempt["elapsed_ms"] = elapsed(start)
    return attempt


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def score(attempt, expected):
    execution = attempt["execution"]
    artifact = execution.get("artifact") or {}
    actual = artifact.get("result") or {}
    return {
        **{field: actual.get(field) == value for field, value in expected.items()},
        "complete_match": (execution.get("exit", "0") == "0" and execution["failure"] is None
                           and artifact.get("needs_review") is False and actual == expected),
    }


def profile_laya(output, packet):
    root = Path(os.environ.get("HARNESS_LAYA_ROOT", ROOT / ".runs"))
    os.environ.update(HF_HOME=str(root / "laya-cache"), HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_OFFLINE="1")
    sys.path.insert(0, str(root / "laya"))
    start = monotonic()
    from laya import Router

    router = Router(device="cpu")
    import_and_router_ms = elapsed(start)
    start = monotonic()
    router.preload(["english"])
    preload_ms = elapsed(start)
    questions = {"worker": {
        "type": "choice",
        "instructions": "Select the best evaluated worker to meet the criteria and address any revision.",
        "criteria": {**WORKERS, "hold": "Choose this when the evidence does not support a worker choice."},
    }}
    predictions = []
    for _ in range(3):
        start = monotonic()
        answer = router.predict(packet, questions, model="english")["answers"]["worker"]
        predictions.append({"elapsed_ms": elapsed(start), "choice": answer["choice"],
                            "confidence": answer["answer_confidence"]})
    save(output / "laya-initialization-profile.json", {
        "import_and_router_ms": import_and_router_ms, "preload_ms": preload_ms,
        "prediction_runs": predictions,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile-laya", action="store_true", help="only measure offline Laya initialization")
    parser.add_argument("--use-jev", action="store_true", help="enable Jev comparison and shadow calls")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    packet = {"task": "Determine one log request outcome", "criteria": CRITERIA,
              "format": "kv", "revision": None}
    if args.profile_laya:
        profile_laya(output, packet)
        return
    cases = json.loads((ROOT / "fixtures/cases.json").read_text(encoding="utf-8"))["cases"]
    start = monotonic()
    model, laya = select_worker(packet, [])
    save(output / "initialization.json", {"laya_probe": laya, "fallback_model": model,
                                        "elapsed_ms": elapsed(start), "candidates": WORKERS})
    observations = []
    for index, case in enumerate(cases):
        request = {"format": "kv", "request_id": case["target_request_id"], "log": case["log"]}
        order = ("AB" if index % 2 == 0 else "BA") if args.use_jev else "A"
        row = {"id": case["id"], "request": request, "packet": packet,
               "laya_candidates": WORKERS, "order": order}
        for arm in order:
            row[arm] = run_case(arm, request, packet, output)
            save(output / f"{case['id']}.json", row)
            print(case["id"], arm, row[arm]["laya"], row[arm]["assignment"], flush=True)
        observations.append(row)
    if args.use_jev and all(row["B"]["jev"] is None for row in observations):
        for row in observations:
            shadow = {"id": row["id"], "jev": ask_jev(row["request"], packet)}
            save(output / f"{row['id']}-shadow.json", shadow)
    answers = json.loads((ROOT / "fixtures/answers.json").read_text(encoding="utf-8"))["answers"]
    expected = {answer["id"]: answer["expected"] for answer in answers}
    scores = {}
    for row in observations:
        correct = expected[row["id"]]
        scores[row["id"]] = {"expected": correct}
        for arm in row["order"]:
            scores[row["id"]][arm] = score(row[arm], correct)
    save(output / "scores.json", scores)


if __name__ == "__main__":
    main()
