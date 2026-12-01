"""Assess request outcomes from log evidence."""
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import monotonic

from local_ai_harness.paths import module_command
from local_ai_harness.providers.transports import HTTP_LIMIT, MODELS, InputError, adapter_env, run_bounded, strict_json


def fields(line, log_format):
    if log_format == "jsonl":
        row = strict_json(line)
        if not isinstance(row, dict):
            raise ValueError("expected object")
        return row

    row = {}
    for token in line.split():
        key, separator, value = token.partition("=")
        if not separator or not key or key in row:
            raise ValueError("invalid field")
        row[key] = value
    return row


def scan(log, request_id, log_format):
    evidence = []
    outcomes = set()
    malformed = False
    nested = False
    for number, line in enumerate(log.split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = fields(line, log_format)
        except (ValueError, RecursionError):
            malformed = True
            continue
        if row.get("req") != request_id or row.get("event") != "request_end":
            continue

        evidence.append(number)
        if log_format == "jsonl" and "result" in row:
            if "outcome" in row or "error" in row or not isinstance(row["result"], dict):
                malformed = True
                continue
            row = row["result"]
            nested = True
        outcome, error = row.get("outcome"), row.get("error")
        if outcome == "ok" and error in (None, ""):
            outcomes.add(("OK", "OK"))
        elif outcome == "failed":
            if error in (None, "", "REDACTED"):
                outcomes.add(("FAILED", None))
            elif isinstance(error, str) and re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", error):
                outcomes.add(("FAILED", error))
            else:
                malformed = True
        else:
            malformed = True

    if malformed:
        return (None, None), evidence, "invalid_input"
    if not evidence:
        return (None, None), evidence, "no_end"
    if len(outcomes) > 1:
        return (None, None), evidence, "conflict"
    outcome = outcomes.pop()
    if outcome[1] is None:
        return outcome, evidence, "missing_error"
    return outcome, evidence, "nested_result" if nested else "explicit_result"


def stage(reason, elapsed_ms=0, calls=0):
    return {
        "reason": reason, "elapsed_ms": elapsed_ms, "calls": calls,
        "input_tokens": None if calls else 0, "output_tokens": None if calls else 0,
    }


def elapsed(start):
    return round((monotonic() - start) * 1000, 2)


def result(status, lines):
    return {"status": status or "UNKNOWN", "evidence_lines": lines, "abstain": status is None}


MODEL = "qwen3.5:4b"
MAX_EVIDENCE = 32
MAX_INPUT_TOKENS = 1024
MAX_OUTPUT_TOKENS = 128


def verify_decision(value, decision, lines):
    if (not isinstance(value, dict) or set(value) != {"decision", "evidence_lines"}
            or value["decision"] not in ("OK", "FAILED", "UNKNOWN")
            or not isinstance(value["evidence_lines"], list)
            or any(type(line) is not int for line in value["evidence_lines"])):
        return "invalid_output"
    if value["decision"] == "UNKNOWN":
        return "abstained"
    if value["decision"] != decision or value["evidence_lines"] != lines:
        return "evidence_mismatch"
    return "verified"


def token(value):
    return value if type(value) is int and value >= 0 else None


def ask_ollama(model, port, timeout, packet, decision, lines):
    start = monotonic()
    if model not in MODELS:
        return stage("model_unapproved", elapsed(start)) | {"model": model}, False

    payload = json.dumps({
        "model": model,
        "prompt": (
            "The input is a JSON array of matching request_end records. "
            "Return JSON only. Put the outcome in decision when all outcomes agree, "
            "or UNKNOWN when they disagree. Set evidence_lines to the list of actual "
            "line_number values from the input, in order. "
            "Example: [{\"line_number\":42,\"outcome\":\"FAILED\"}] "
            "gives {\"decision\":\"FAILED\",\"evidence_lines\":[42]}. "
            "Input: " + json.dumps([
                {"line_number": line, "outcome": outcome} for line, outcome in packet["records"]
            ], separators=(",", ":"))
        ),
        "stream": False,
        "think": False,
        "format": {
            "type": "object", "required": ["decision", "evidence_lines"],
            "properties": {
                "decision": {"enum": ["OK", "FAILED", "UNKNOWN"]},
                "evidence_lines": {"type": "array", "items": {"type": "integer"}},
            },
            "additionalProperties": False,
        },
        "options": {
            "num_ctx": MAX_INPUT_TOKENS, "num_predict": MAX_OUTPUT_TOKENS, "temperature": 0,
        },
    }).encode()
    exit_reason, data = run_bounded(
        module_command("local_ai_harness.providers.transports", str(port), model), payload, timeout, HTTP_LIMIT,
    )
    attempted = data.startswith(b"generate\n") or data.startswith(b"generate\r\n")
    if attempted:
        data = data.split(b"\n", 1)[1]
    metrics = stage(exit_reason, elapsed(start), int(attempted)) | {"model": model}
    if exit_reason != "0":
        return metrics, False

    try:
        message = strict_json(data)
        if not isinstance(message, dict):
            raise ValueError("expected object")
        if set(message) == {"failure"} and isinstance(message["failure"], str):
            metrics["reason"] = message["failure"]
            return metrics, False
        if not attempted or set(message) != {"generation"}:
            raise ValueError("invalid worker message")
        response = message["generation"]
        if not isinstance(response, dict) or "failure" in response:
            raise ValueError("invalid generation")
        metrics["input_tokens"] = token(response.get("prompt_eval_count"))
        metrics["output_tokens"] = token(response.get("eval_count"))
        if response.get("model") != model or response.get("remote_model") or response.get("remote_host"):
            metrics["reason"] = "model_mismatch"
        elif (response.get("done") is not True or response.get("done_reason") != "stop"
              or metrics["input_tokens"] is None or metrics["output_tokens"] is None
              or not 0 < metrics["input_tokens"] <= MAX_INPUT_TOKENS
              or not 0 < metrics["output_tokens"] <= MAX_OUTPUT_TOKENS):
            metrics["reason"] = "incomplete_or_token_limit"
        else:
            verdict = verify_decision(strict_json(response["response"]), decision, lines)
            metrics["reason"] = verdict
            return metrics, verdict == "verified"
    except (ValueError, KeyError, TypeError, RecursionError):
        metrics["reason"] = "invalid_output"
    return metrics, False



FREE_PROVIDERS = ("antigravity", "grok", "copilot", "opencode")
FREE_TIMEOUT = 15
FREE_OUTPUT_BYTES = 4096


def review_packet(records):
    return {
        "version": 1,
        "task": "log_outcome",
        "records": records,
        "limits": {
            "calls": 1, "input_tokens": MAX_INPUT_TOKENS, "output_tokens": MAX_OUTPUT_TOKENS,
            "timeout_seconds": FREE_TIMEOUT, "output_bytes": FREE_OUTPUT_BYTES,
        },
    }


def valid_free_config(config):
    if (not isinstance(config, dict) or set(config) != {"provider", "argv"}
            or config["provider"] not in FREE_PROVIDERS or not isinstance(config["argv"], list)
            or not config["argv"] or any(not isinstance(arg, str) or not arg or "\0" in arg
                                         for arg in config["argv"])):
        return False
    executable = Path(config["argv"][0])
    return executable.is_absolute() and (os.name != "nt" or executable.suffix.lower() == ".exe")


def ask_free(config, packet, decision, lines):
    if config is None:
        return stage("unconfigured"), False
    if not valid_free_config(config):
        return stage("invalid_config"), False

    start = monotonic()
    from local_ai_harness.providers import gateway
    try:
        with TemporaryDirectory() as directory, gateway.call(
                config["provider"], "review log outcome", timeout=FREE_TIMEOUT) as deadline:
            exit_reason, data = run_bounded(
                config["argv"], json.dumps(packet).encode(), deadline - monotonic(), FREE_OUTPUT_BYTES,
                cwd=directory, env={**adapter_env(), "HARNESS_ADAPTER_DEADLINE": str(deadline)}, kill_tree=True,
            )
    except gateway.UpstreamFailure as error:
        return stage(str(error), elapsed(start)) | {"provider": config["provider"]}, False
    except OSError:
        return stage("review_io_failure", elapsed(start)) | {"provider": config["provider"]}, False
    metrics = stage(exit_reason, elapsed(start), int(exit_reason != "launch_failure"))
    metrics["provider"] = config["provider"]
    if exit_reason != "0":
        if exit_reason.isdecimal():
            metrics["reason"] = "adapter_failure"
        return metrics, False

    try:
        response = strict_json(data)
        if (not isinstance(response, dict) or set(response) - {
                "outcome", "result", "input_tokens", "output_tokens",
        }):
            raise ValueError("invalid adapter reply")
        for key in ("input_tokens", "output_tokens"):
            metrics[key] = token(response.get(key))
            if response.get(key) is not None and metrics[key] is None:
                raise ValueError("invalid token count")
        if ((metrics["input_tokens"] or 0) > MAX_INPUT_TOKENS
                or (metrics["output_tokens"] or 0) > MAX_OUTPUT_TOKENS):
            metrics["reason"] = "token_limit"
        elif response["outcome"] in ("denied", "quota", "auth_required") and "result" not in response:
            metrics["reason"] = response["outcome"]
        elif response["outcome"] == "reviewed":
            verdict = verify_decision(response["result"], decision, lines)
            metrics["reason"] = verdict
            return metrics, verdict == "verified"
        else:
            raise ValueError("invalid outcome")
    except (ValueError, KeyError, TypeError, RecursionError):
        metrics["reason"] = "invalid_output"
    return metrics, False


def assess(log, request_id, log_format="kv", *, model=MODEL, ollama_port=11434,
           ollama_timeout=30, free_config=None, verify_with_model=False):
    start = monotonic()
    (decision, status), lines, reason = scan(log, request_id, log_format)
    needs_review = reason in {"invalid_input", "nested_result"}
    stages = {
        "rules": stage(reason, elapsed(start)),
        "ollama": stage("not_needed"),
        "free": stage("not_needed"),
        "paid": stage("disabled"),
    }
    review = None
    if (reason == "nested_result" or verify_with_model) and len(lines) <= MAX_EVIDENCE:
        packet = review_packet([[line, decision] for line in lines])
        stages["ollama"], verified = ask_ollama(model, ollama_port, ollama_timeout, packet, decision, lines)
        needs_review = not verified
        if needs_review:
            stages["free"], verified = ask_free(free_config, packet, decision, lines)
            needs_review = not verified
            if needs_review:
                review = {
                    "failed_stage": "free", "reason": stages["free"]["reason"], "packet": packet,
                    "why": "Neither review produced a verified decision. Inspect the cited local records.",
                }
    elif needs_review:
        if reason == "nested_result":
            stages["ollama"] = stage("input_limit")
        stages["free"] = stage("ineligible")
        review = {
            "failed_stage": "rules" if reason == "invalid_input" else "ollama",
            "reason": reason if reason == "invalid_input" else "input_limit",
            "packet": review_packet([]),
            "why": "Resolve malformed records or inspect the cited records locally before reviewing.",
        }
    return {
        "result": result(None if needs_review else status, lines),
        "stages": stages, "needs_review": needs_review, "review": review,
    }

INPUT_BYTES = 256 * 1024


def read_local(path, limit):
    if not path.is_file():
        raise InputError("unreadable_input")
    with path.open("rb") as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise InputError("input_limit")
    return data.decode("utf-8-sig")
