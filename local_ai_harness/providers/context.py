"""Choose num_ctx for one Ollama call: the task's own value when the input fits, a larger one when not.

The task value is a floor. A longer input raises it by doubling, up to the cap: the smaller of the
context the server runs models with (`serving_context_length` from /api/show, set by the PC's
OLLAMA_CONTEXT_LENGTH or the Ollama app) and the model's own maximum. The estimate counts one token
per character. Requests also carry truncate:false and shift:false, so when the estimate is low (Korean,
emoji) Ollama refuses the prompt instead of cutting it, and the call is repeated one step higher.
Past the cap the call holds with `context_limit`; nothing is cut.
"""
from http.client import HTTPException
import json
import os
from pathlib import Path

from local_ai_harness.paths import ROOT
from local_ai_harness.providers.transports import UpstreamFailure, local_json

MARGIN = 256
OVERFLOW = "context_overflow"
LIMIT = "context_limit"
# Request fields that make Ollama refuse an over-long prompt rather than drop part of it.
NO_CUT = {"truncate": False, "shift": False}
# /api/show carries the license and template; gemma4:12b's reply is about 36 KB.
SHOW_LIMIT = 1024 * 1024
SHOW_SECONDS = 10
_CAPS = {}


def cap(model, port):
    """Return min(server context, model maximum) for `model`, or None when the server cannot say."""
    if (model, port) not in _CAPS:
        try:
            shown = local_json("POST", port, "/api/show", json.dumps({"model": model}).encode(),
                                timeout=SHOW_SECONDS, limit=SHOW_LIMIT)
            serving = shown.get("serving_context_length")
            maxima = [value for key, value in (shown.get("model_info") or {}).items()
                      if key.endswith(".context_length")]
            values = [value for value in (serving, *maxima) if type(value) is int and value > 0]
            _CAPS[(model, port)] = min(values) if serving in values and len(values) > 1 else None
        except (UpstreamFailure, OSError, HTTPException, ValueError, AttributeError, RecursionError):
            return None
    return _CAPS[(model, port)]


def _note(record):
    directory = Path(os.environ.get("HARNESS_GATEWAY_TRACES", ROOT / ".runs" / "gateway"))
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "context.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
    except OSError:
        pass


def run(model, base, text, predict, *, port, role, call):
    """Return (result, failure, record) from `call(num_ctx)` at the smallest size that holds `text`.

    `call` returns (result, failure). `record` is None when the task value was used, otherwise
    {role, model, from, to, reason}; it is also appended to context.jsonl beside the gateway traces.
    """
    need, size, reason, record = len(text) + predict + MARGIN, base, "estimate", None
    while True:
        if need > size:
            limit = cap(model, port)
            target = size
            while target < need:
                target *= 2
            if limit is not None and size < limit:
                target = min(target, limit)
            if limit is None or target < need or target > limit:
                held = {"role": role, "model": model, "from": base, "to": size, "reason": LIMIT}
                _note(held)
                return None, LIMIT, held
            size = target
            record = {"role": role, "model": model, "from": base, "to": size, "reason": reason}
            _note(record)
        result, failure = call(size)
        if failure != OVERFLOW:
            return result, failure, record
        need, reason = size + 1, "server_overflow"
