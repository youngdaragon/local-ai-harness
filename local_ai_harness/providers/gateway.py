"""Audit an inference call and evaluate its role with Laya when required."""
from contextlib import contextmanager, suppress
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

from local_ai_harness.paths import ROOT, module_command
from local_ai_harness.providers import route_laya
from local_ai_harness.providers.transports import UpstreamFailure, run_bounded, strict_json

LAYA_TIMEOUT = 35


@contextmanager
def call(model, role, *, policy=None, timeout=None):
    """Trace a validated backend or prepare a bounded, caller-supplied adapter."""
    directory = Path(os.environ.get("HARNESS_GATEWAY_TRACES", ROOT / ".runs" / "gateway"))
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

    event("route_start", routing=policy or "laya")
    decision = None
    stage = "backend" if timeout is None else "adapter"
    deadline = started + timeout if timeout is not None else None
    if policy is None:
        candidates = {model: f"Perform the requested {role} with the evaluated worker."}
        packet = {"task": role, "criteria": "Perform the requested model inference.", "candidates": candidates}
        route_timeout = LAYA_TIMEOUT if deadline is None else min(LAYA_TIMEOUT, deadline - monotonic())
        code, output = run_bounded(module_command("local_ai_harness.providers.route_laya"),
                                   json.dumps(packet).encode(), route_timeout, 4096)
        if code != "0":
            failure = "laya_timeout" if code == "timeout" else "laya_unavailable"
            event("route_failure", error=failure)
            raise UpstreamFailure(failure)
        try:
            decision = strict_json(output)
            if not isinstance(decision, dict):
                raise ValueError("invalid route")
        except (ValueError, RecursionError) as error:
            event("route_failure", error=type(error).__name__)
            raise UpstreamFailure("laya_unavailable") from error
        confidence = decision.get("confidence")
        if (decision.get("selected") not in (model, "hold") or type(confidence) not in (float, int)
                or not 0 <= confidence <= 1):
            event("route_hold", decision=decision)
            raise UpstreamFailure("laya_hold")
        _, route = route_laya.resolve_worker(candidates, "0", decision, round((monotonic() - started) * 1000))
        policy = route["reason"]
        if deadline is not None and monotonic() >= deadline:
            event("route_failure", error="laya_timeout")
            raise UpstreamFailure("laya_timeout")
    event(stage + "_start", decision=decision, policy=policy)
    try:
        yield deadline
    except BaseException as error:
        with suppress(UpstreamFailure):
            event(stage + "_failure", error=type(error).__name__)
        raise
    else:
        event(stage + "_return")
