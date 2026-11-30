"""Audit an inference call and evaluate its role with Laya when required."""
from contextlib import contextmanager, suppress
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

import route_laya
from transports import UpstreamFailure


@contextmanager
def call(model, role, *, fixed_local=False):
    """Use fixed_local only after the Ollama transport has validated the request."""
    directory = Path(os.environ.get("HARNESS_GATEWAY_TRACES", Path(__file__).resolve().parent / ".runs" / "gateway"))
    started = monotonic()
    trace = directory / (uuid4().hex + ".jsonl")

    def event(stage, **fields):
        try:
            if stage == "route_start":
                directory.mkdir(parents=True, exist_ok=True)
            with trace.open("x" if stage == "route_start" else "a", encoding="utf-8") as stream:
                stream.write(json.dumps({"event": stage, "model": model, "role": role,
                                         "ms": round((monotonic() - started) * 1000), **fields}) + "\n")
        except OSError as error:
            raise UpstreamFailure("gateway_trace_unavailable") from error

    event("route_start", routing="fixed_local" if fixed_local else "laya")
    if fixed_local:
        event("backend_start", decision=None, policy="fixed_local")
    else:
        try:
            candidates = {model: f"Perform the requested {role} with the evaluated worker."}
            decision = route_laya.predict({"task": role, "criteria": "Perform the requested model inference.",
                                           "candidates": candidates})
        except Exception as error:
            event("route_failure", error=type(error).__name__)
            raise UpstreamFailure("laya_unavailable") from error
        confidence = decision.get("confidence")
        if (decision.get("selected") not in (model, "hold") or type(confidence) not in (float, int)
                or not 0 <= confidence <= 1):
            event("route_hold", decision=decision)
            raise UpstreamFailure("laya_hold")
        _, route = route_laya.resolve_worker(candidates, "0", decision, round((monotonic() - started) * 1000))
        event("backend_start", decision=decision, policy=route["reason"])
    try:
        yield
    except BaseException as error:
        with suppress(UpstreamFailure):
            event("backend_failure", error=type(error).__name__)
        raise
    else:
        event("backend_return")
