"""Project a review adapter reply onto reportable provider metadata."""
from datetime import timezone
from email.utils import parsedate_to_datetime
import re


ERROR_KINDS = ("provider_rate_limit", "provider_auth", "provider_error")


def count(value):
    return value if type(value) is int and value >= 0 else None


def http_error_status(value):
    return value if type(value) is int and 400 <= value <= 599 else None


def http_provider_error(status, headers, *, kind=None):
    status = http_error_status(status)
    retry_after = retry_at = None
    if isinstance(headers, dict):
        headers = {key.lower(): value for key, value in headers.items()}
        for name, scale in (("retry-after-ms", 1), ("retry-after", 1000)):
            value = headers.get(name)
            if isinstance(value, str) and re.fullmatch(r"[0-9]{1,12}", value):
                retry_after = int(value) * scale
                break
        value = headers.get("retry-after")
        if retry_after is None and isinstance(value, str) and len(value) <= 64:
            try:
                date = parsedate_to_datetime(value)
                if date.tzinfo is None:
                    date = date.replace(tzinfo=timezone.utc)
                retry_at = count(int(date.timestamp() * 1000))
            except (OSError, OverflowError, ValueError):
                pass
    if kind is None:
        kind = {429: "provider_rate_limit", 401: "provider_auth", 403: "provider_auth"}.get(
            status, "provider_error")
    return {"kind": kind, "http_status": status, "retry_after_ms": retry_after, "retry_at_ms": retry_at}


def review_observation(reply):
    """Accept only typed scalar metadata and known error categories."""
    observation = reply.get("provider_observation")
    if not isinstance(observation, dict):
        observation = {}
    model = observation.get("model", reply.get("model"))
    if not isinstance(model, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}", model):
        model = None
    errors = observation.get("errors")
    result = {
        "model": model,
        "errors": [
            {"kind": error["kind"], "http_status": http_error_status(error.get("http_status")),
             "retry_after_ms": count(error.get("retry_after_ms")), "retry_at_ms": count(error.get("retry_at_ms"))}
            for error in errors if isinstance(error, dict) and error.get("kind") in ERROR_KINDS
        ] if isinstance(errors, list) else [],
        "input_tokens": count(observation.get("input_tokens", reply.get("input_tokens"))),
        "output_tokens": count(observation.get("output_tokens", reply.get("output_tokens"))),
    }
    model_source = observation.get("model_source", reply.get("model_source"))
    if model is not None and model_source in ("requested", "reported"):
        result["model_source"] = model_source
    return result


def ollama_observation(response):
    return review_observation({"model": response.get("model"), "model_source": "reported",
                               "input_tokens": response.get("prompt_eval_count"),
                               "output_tokens": response.get("eval_count")})
