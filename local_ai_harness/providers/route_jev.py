"""Optional free Jev routing, adapted from kelpie's paired experiment."""
from http.client import HTTPSConnection, HTTPException
import json
from time import monotonic

from local_ai_harness.log_analysis import MAX_EVIDENCE, assess, elapsed
from local_ai_harness.providers.transports import strict_json

JEV_MODEL = "jev-1.13-free"
CHOICES = {
    "rules": "Use deterministic parsing and exact request ID and event matching.",
    "local_model": "Use the registered local model to verify normalized outcome evidence.",
}


def ask_jev(state):
    from local_ai_harness.providers import gateway
    try:
        with gateway.call(JEV_MODEL, "choose execution method"):
            return _request_jev(state)
    except gateway.UpstreamFailure as error:
        return {"failure": str(error), "elapsed_ms": 0}


def _request_jev(state):
    payload = {
        "model": JEV_MODEL,
        "state": json.dumps(state),
        "questions": {"route": {
            "type": "choice",
            "instructions": "Choose the execution method best suited to meeting the completion criteria.",
            "criteria": CHOICES,
        }},
    }
    start = monotonic()
    try:
        with HTTPSConnection("opencode.ai", timeout=12) as connection:
            connection.request("POST", "/inference/systemone/v1/systemone",
                               json.dumps(payload), {"Content-Type": "application/json"})
            response = connection.getresponse()
            raw = response.read(32769) if response.status == 200 else b""
            if response.status != 200:
                return {"failure": f"http_{response.status}", "elapsed_ms": elapsed(start)}
            if len(raw) > 32768:
                return {"failure": "output_limit", "elapsed_ms": elapsed(start)}
        answer = strict_json(raw)
        route = answer["answers"]["route"]
        usage = answer["usage"]
        probabilities = route["probabilities"]
        confidence = route["confidence"]
        cost = usage["cost"]
        if (answer["model"] != JEV_MODEL or type(cost) not in (int, float) or cost != 0
                or usage["opencode"]["billing_source"] != "free"):
            return {"failure": "unexpected_model_or_billing", "elapsed_ms": elapsed(start)}
        if (route["type"] != "choice" or route["choice"] not in CHOICES
                or type(confidence) not in (int, float) or not 0 <= confidence <= 1
                or not isinstance(probabilities, dict) or probabilities.keys() != CHOICES.keys()
                or any(type(p) not in (int, float) or not 0 <= p <= 1
                       for p in probabilities.values())
                or probabilities[route["choice"]] != max(probabilities.values())):
            return {"failure": "invalid_choice", "elapsed_ms": elapsed(start)}
        return {"choice": route["choice"], "confidence": confidence, "elapsed_ms": elapsed(start)}
    except (OSError, HTTPException, ValueError, KeyError, TypeError, RecursionError) as error:
        return {"failure": type(error).__name__, "elapsed_ms": elapsed(start)}


def execute_choice(choice, request, model, decision, lines, reason):
    verify_with_model = choice == "local_model"
    if verify_with_model and (decision not in ("OK", "FAILED") or not 0 < len(lines) <= MAX_EVIDENCE):
        return None, "local_model_input_limit" if len(lines) > MAX_EVIDENCE else reason
    if not verify_with_model and reason in ("invalid_input", "nested_result"):
        return None, reason

    start = monotonic()
    artifact = assess(request["log"], request["request_id"], request["format"], model=model,
                      verify_with_model=verify_with_model)
    if artifact["needs_review"]:
        return None, artifact["stages"]["ollama"]["reason"]
    return {
        "model": model, "exit": "0", "elapsed_ms": elapsed(start), "artifact": artifact,
        "failure": None, "question": None,
    }, None
