"""One JSON answer from the pinned local guard model, through the GPU queue."""
from time import monotonic

from local_ai_harness.providers.transports import strict_json

MODEL = "gemma4:12b"
PORT = 11434


def ask_json(system, user, schema, *, role, predict, context, port=None, timeout=60, wait=None):
    """Return (value, failure, metrics). `value` is the parsed JSON object, or None on any failure.

    `port=None` means the local Ollama port, read at call time.
    """
    port = PORT if port is None else port
    from local_ai_harness.dispatch.task_runner import generate
    metrics = {}
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "format": schema}
    content, failure, _ = generate(port, MODEL, "chat", body, predict, context, metrics=metrics, role=role,
                                   timeout=timeout, wait=wait, deadline=monotonic() + timeout)
    if failure:
        return None, failure, metrics
    try:
        value = strict_json(content)
    except (ValueError, RecursionError):
        return None, "invalid_output", metrics
    if not isinstance(value, dict):
        return None, "invalid_output", metrics
    return value, None, metrics
