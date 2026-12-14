"""Assess request outcomes from log evidence."""
import json
import os
from pathlib import Path
import re
from stat import S_ISREG
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from local_ai_harness.paths import ROOT, module_command
from local_ai_harness.providers.observation import ollama_observation, review_observation
from local_ai_harness.providers import context, gpu_queue, memory_watch
from local_ai_harness.providers.transports import (
    HTTP_LIMIT, MODELS, InputError, UpstreamFailure, adapter_env, run_bounded, strict_json,
)
from local_ai_harness.results import RunResult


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


def redaction_record(value):
    """The cost of masking a review packet, as an adapter reports it."""
    if not (isinstance(value, dict) and value.keys() == {"model_calls", "elapsed_ms", "failure"}
            and all(isinstance(value[key], int) and not isinstance(value[key], bool) and value[key] >= 0
                    for key in ("model_calls", "elapsed_ms"))
            and (value["failure"] is None or isinstance(value["failure"], str))):
        raise ValueError("invalid redaction record")
    return value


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
    """Verify the decision with the local model; 1,024 tokens unless the packet needs more."""
    start = monotonic()
    if model not in MODELS:
        return stage("model_unapproved", elapsed(start)) | {"model": model}, False
    prompt = _log_prompt(packet)
    calls = []

    # Each attempt has the model timeout, as one call did; the doubling steps up to the cap bound the attempts.
    def call(size):
        metrics, verified = _ask_ollama_once(model, port, timeout, prompt, size, decision, lines)
        calls.append(metrics["calls"])
        return (metrics, verified), context.OVERFLOW if metrics.get("reason") == context.OVERFLOW else None

    answer, failure, record = context.run(model, MAX_INPUT_TOKENS, prompt, MAX_OUTPUT_TOKENS, port=port,
                                          role="verify log outcome", call=call)
    metrics, verified = answer or (stage(failure, elapsed(start), sum(calls)) | {"model": model, "gpu_queue": None},
                                   False)
    return metrics | {"calls": sum(calls), "context": record}, verified


def _log_prompt(packet):
    return (
        "The input is a JSON array of matching request_end records. "
        "Return JSON only. Put the outcome in decision when all outcomes agree, "
        "or UNKNOWN when they disagree. Set evidence_lines to the list of actual "
        "line_number values from the input, in order. "
        "Example: [{\"line_number\":42,\"outcome\":\"FAILED\"}] "
        "gives {\"decision\":\"FAILED\",\"evidence_lines\":[42]}. "
        "Input: " + json.dumps([
            {"line_number": line, "outcome": outcome} for line, outcome in packet["records"]
        ], separators=(",", ":"))
    )


def _ask_ollama_once(model, port, timeout, prompt, size, decision, lines):
    start = monotonic()
    payload = json.dumps(gpu_queue.place(model, {
        "model": model,
        "prompt": prompt,
        "stream": False,
        **context.NO_CUT,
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
            "num_ctx": size, "num_predict": MAX_OUTPUT_TOKENS, "temperature": 0,
        },
    })).encode()
    try:
        # The transport worker holds the GPU slot; give it time to wait for the slot as well as to run.
        wait_seconds, env = gpu_queue.worker_wait(model)
        exit_reason, data = run_bounded(
            module_command("local_ai_harness.providers.transports", str(port), model), payload,
            timeout + wait_seconds, HTTP_LIMIT + memory_watch.RECORD_LIMIT, env=env,
        )
    except UpstreamFailure as error:
        exit_reason, data = str(error), b""
    attempted = data.startswith(b"generate\n") or data.startswith(b"generate\r\n")
    if attempted:
        data = data.split(b"\n", 1)[1]
    metrics = stage(exit_reason, elapsed(start), int(attempted)) | {"model": model, "gpu_queue": None}
    metrics["provider_observation"] = review_observation({"model": model, "model_source": "requested"})
    if exit_reason != "0":
        return metrics, False

    try:
        message = strict_json(data)
        if not isinstance(message, dict):
            raise ValueError("expected object")
        metrics["gpu_queue"] = message.get("gpu_queue")
        if (isinstance(message.get("failure"), str)
                and message.keys() <= {"failure", "provider_observation", "gpu_queue"}):
            metrics["reason"] = message["failure"]
            if "provider_observation" in message:
                metrics["provider_observation"] = review_observation(message)
            return metrics, False
        if not attempted or "generation" not in message or not message.keys() <= {"generation", "gpu_queue"}:
            raise ValueError("invalid worker message")
        response = message["generation"]
        if not isinstance(response, dict) or "failure" in response:
            raise ValueError("invalid generation")
        observation = ollama_observation(response)
        metrics["provider_observation"] = observation
        metrics["input_tokens"] = observation["input_tokens"]
        metrics["output_tokens"] = observation["output_tokens"]
        if response.get("model") != model or response.get("remote_model") or response.get("remote_host"):
            metrics["reason"] = "model_mismatch"
        elif (response.get("done_reason") == "length" and metrics["input_tokens"] is not None
              and metrics["input_tokens"] + MAX_OUTPUT_TOKENS > size):
            # With shift off, Ollama shortens num_predict to the room the prompt leaves; more context fixes that.
            metrics["reason"] = context.OVERFLOW
        elif (response.get("done") is not True or response.get("done_reason") != "stop"
              or metrics["input_tokens"] is None or metrics["output_tokens"] is None
              or not 0 < metrics["input_tokens"] <= size
              or not 0 < metrics["output_tokens"] <= MAX_OUTPUT_TOKENS):
            metrics["reason"] = "incomplete_or_token_limit"
        else:
            verdict = verify_decision(strict_json(response["response"]), decision, lines)
            metrics["reason"] = verdict
            return metrics, verdict == "verified"
    except (ValueError, KeyError, TypeError, RecursionError):
        metrics["reason"] = "invalid_output"
    return metrics, False



GPU_QUEUE_FAILURES = ("gpu_queue_timeout", "gpu_unload_failed", "gpu_state_unavailable", "gpu_queue_unavailable",
                      "invalid_gpu_wait", "invalid_gpu_queue")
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


BUNDLED_REVIEWER = ROOT / "review_opencode.py"
REVIEWER_BLOCKED = "reviewer_tools_unbounded"


def bounded_reviewer_command(config):
    """Return the command for a reviewer whose tools the harness bounds, or None.

    Only the bundled OpenCode adapter qualifies: the harness runs its own copy with this
    Python, and that copy writes the OpenCode settings that deny every tool. Any other
    adapter, such as one calling Grok, Copilot or Antigravity, gets the tool permissions
    its own arguments allow, and the repository hooks do not reach its temporary folder.
    """
    argv = config["argv"]
    if config["provider"] != "opencode" or len(argv) not in (3, 4) or argv[3:] not in ([], ["--console"]):
        return None
    script, opencode = Path(argv[1]), Path(argv[2])
    if not (script.is_absolute() and opencode.is_absolute()
            and opencode.name.casefold() == ("opencode.exe" if os.name == "nt" else "opencode")):
        return None
    # The path must name the bundled file itself, not a copy or a link anywhere on the way to it.
    # ROOT is already resolved, so a link named review_opencode.py resolves somewhere else.
    # Letter case must match exactly, and a path that cannot be resolved is refused.
    try:
        resolved = os.path.realpath(script, strict=True)
    except OSError:
        return None
    if os.path.abspath(script) != str(BUNDLED_REVIEWER) or resolved != str(BUNDLED_REVIEWER):
        return None
    return [sys.executable, str(BUNDLED_REVIEWER), *argv[2:]]


def ask_free(config, packet, decision, lines):
    if config is None:
        return stage("unconfigured"), False
    if not valid_free_config(config):
        return stage("invalid_config"), False
    command = bounded_reviewer_command(config)
    if command is None:
        return stage(REVIEWER_BLOCKED), False

    start = monotonic()
    from local_ai_harness.providers import gateway
    try:
        with TemporaryDirectory() as directory, gateway.call(
                config["provider"], "review log outcome", timeout=FREE_TIMEOUT) as deadline:
            exit_reason, data = run_bounded(
                command, json.dumps(packet).encode(), deadline - monotonic(), FREE_OUTPUT_BYTES,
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
                "outcome", "result", "input_tokens", "output_tokens", "provider_observation",
                "reason", "model", "model_source", "redaction",
        }):
            raise ValueError("invalid adapter reply")
        if "redaction" in response:
            metrics["redaction"] = redaction_record(response["redaction"])
        observation = review_observation(response)
        metrics["provider_observation"] = observation
        for key in ("input_tokens", "output_tokens"):
            metrics[key] = observation[key]
            if response.get(key) is not None and token(response[key]) is None:
                raise ValueError("invalid token count")
        if ((metrics["input_tokens"] or 0) > MAX_INPUT_TOKENS
                or (metrics["output_tokens"] or 0) > MAX_OUTPUT_TOKENS):
            metrics["reason"] = "token_limit"
        elif response["outcome"] in ("denied", "quota", "auth_required") and "result" not in response:
            metrics["reason"] = (response["reason"] if response.get("reason") in (
                *GPU_QUEUE_FAILURES, "redaction_unavailable") else response["outcome"])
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
        if stages["ollama"]["reason"] in GPU_QUEUE_FAILURES:
            # A busy or unsettled GPU is reported, not routed around to another model.
            stages["free"] = stage("gpu_unavailable")
            review = {"failed_stage": "ollama", "reason": stages["ollama"]["reason"], "packet": packet,
                      "why": "The local GPU queue did not admit the review. Retry when the GPU is free."}
        elif needs_review:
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


def read_local_bytes(path, limit):
    if not path.is_file():
        raise InputError("unreadable_input")
    with path.open("rb") as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise InputError("input_limit")
    return data


def read_local(path, limit):
    return read_local_bytes(path, limit).decode("utf-8-sig")


def _terminal_gap(row, number, log_format):
    if row.get("event") != "request_end":
        return None

    gap = {}
    missing = ["req"] if row.get("req") in (None, "") else []
    outcome_fields = row
    prefix = ""
    if log_format == "jsonl" and "result" in row:
        outcome_fields = row["result"]
        if not isinstance(outcome_fields, dict) or "outcome" in row or "error" in row:
            gap["reason"] = "invalid_result"
            outcome_fields = {}
        prefix = "result."

    if "reason" not in gap:
        outcome = outcome_fields.get("outcome")
        if outcome in (None, ""):
            missing.append(prefix + "outcome")
        if outcome == "failed":
            error = outcome_fields.get("error")
            if error in (None, ""):
                missing.append(prefix + "error")
            elif error == "REDACTED":
                gap["unavailable_fields"] = [prefix + "error"]
    if missing:
        gap["missing_fields"] = missing
    return {"line": number, **gap} if gap else None


def _source_status(path):
    try:
        mode = path.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return "missing"
    except (OSError, ValueError):
        return "stat_failed"
    return "present" if S_ISREG(mode) else "not_file"


def inspect_log(*, log: Path, log_format: str = "kv", source: Path | None = None) -> RunResult:
    """Return line-local observations from a bounded file without inference or side effects."""
    if log_format not in ("kv", "jsonl"):
        return RunResult(1, {"error": "invalid_format"})
    source_details = {}
    if source is not None:
        path = source.absolute()
        status = _source_status(path)
        source_details["source"] = {"path": str(path), "status": status}
        if status != "present":
            source_details["status"] = "blocked"

    try:
        text = read_local(log, INPUT_BYTES)
    except InputError as error:
        return RunResult(1, {"error": str(error), **source_details})
    except (OSError, UnicodeError):
        return RunResult(1, {"error": "unreadable_or_invalid_input", **source_details})

    lines = text.removesuffix("\n").split("\n") if text else []
    observations, gaps = [], []
    for number, line in enumerate(lines, 1):
        line = line.removesuffix("\r")
        if not line.strip():
            continue
        try:
            row = fields(line, log_format)
            if log_format == "jsonl":
                json.dumps(row, allow_nan=False)
        except (ValueError, RecursionError):
            observations.append({"line": number, "text": line})
            gaps.append({"line": number, "reason": "unparsed_line"})
            continue
        observations.append({"line": number, "fields": row})
        if gap := _terminal_gap(row, number, log_format):
            gaps.append(gap)

    if not observations:
        gaps.append({"reason": "no_observations"})
    payload = {
        "result": {"format": log_format, "line_count": len(lines), "gaps": gaps,
                   "uncertainty": ["causality_not_assessed"], "observations": observations},
        "model_calls": 0,
        **source_details,
    }
    return RunResult(2 if gaps or "status" in source_details else 0, payload)


def _save_record(directory, entry):
    from tempfile import NamedTemporaryFile
    from uuid import uuid4

    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{uuid4().hex}.json"
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=directory, suffix=".tmp", delete=False,
    ) as file:
        try:
            json.dump(entry, file, ensure_ascii=True)
            file.write("\n")
            file.close()
            Path(file.name).replace(destination)
        finally:
            Path(file.name).unlink(missing_ok=True)


def _evaluate(model, timeout):
    from local_ai_harness.source_evidence_eval import evaluate_source_evidence

    cases = strict_json(read_local(ROOT / "fixtures/cases.json", INPUT_BYTES))["cases"]
    answers = strict_json(read_local(ROOT / "fixtures/answers.json", INPUT_BYTES))["answers"]
    evidence_fixture = strict_json(read_local(ROOT / "fixtures/source-evidence.json", INPUT_BYTES))
    sample_dir = ROOT / "examples/sora-art-market"
    notice = read_local(sample_dir / "notice.txt", INPUT_BYTES)
    poster = read_local_bytes(sample_dir / "poster.png", INPUT_BYTES)
    source_evidence = evaluate_source_evidence(notice, poster, evidence_fixture)
    expected = {row["id"]: row["expected"] for row in answers}
    inputs, entries = [], []
    for case in cases:
        request_id = case["target_request_id"]
        log = case["log"]
        log_format = "kv"
        if model:
            # Exercise the independently verified path using the same cases and line numbers.
            rows = [fields(line, "kv") for line in log.split("\n")]
            for row in rows:
                if row.get("event") == "request_end":
                    row["result"] = {key: row.pop(key) for key in ("outcome", "error") if key in row}
            log = "\n".join(json.dumps(row) for row in rows)
            log_format = "jsonl"
        inputs.append({"id": case["id"], "request_id": request_id, "format": log_format, "log": log})
        report = assess(log, request_id, log_format, model=model or MODEL, ollama_timeout=timeout)
        entries.append({
            "id": case["id"], "passed": not report["needs_review"] and report["result"] == expected[case["id"]],
            **report,
        })
    return inputs, {
        "passed": sum(entry["passed"] for entry in entries), "total": len(entries), "cases": entries,
        "source_evidence": source_evidence,
    }


def _record_result(records, raw, report, exit_code):
    try:
        _save_record(records, {"input": raw, "report": report})
    except OSError:
        return RunResult(1, {"error": "record_write_failure", "report": report})
    return RunResult(exit_code, report)


def analyze_log(*, log: Path, request_id: str, log_format: str = "kv", model: str = MODEL,
                free_config: Path | None = None, records: Path = ROOT / ".runs",
                ollama_timeout: float = 30) -> RunResult:
    """Analyze one request in a bounded local log file and save its run record."""
    try:
        if log_format not in ("kv", "jsonl"):
            raise InputError("invalid_format")
        if not isinstance(model, str) or model not in MODELS:
            raise InputError("invalid_model")
        if not 0 < ollama_timeout <= 60:
            raise InputError("invalid_timeout")
        if not isinstance(request_id, str) or not 0 < len(request_id) <= 256:
            raise InputError("invalid_request_id")
        text = read_local(log, INPUT_BYTES)
        raw = {"request_id": request_id, "format": log_format, "log": text}
        config = strict_json(read_local(free_config, 4096)) if free_config else None
        if free_config and not valid_free_config(config):
            raise InputError("invalid_config")
        if config and bounded_reviewer_command(config) is None:
            return RunResult(1, {"status": "blocked", "reason": REVIEWER_BLOCKED, "adapter_started": False})
        report = assess(text, request_id, log_format, model=model,
                        ollama_timeout=ollama_timeout, free_config=config)
    except InputError as error:
        return RunResult(1, {"error": str(error)})
    except (OSError, UnicodeError, ValueError, RecursionError):
        return RunResult(1, {"error": "unreadable_or_invalid_input"})
    return _record_result(records, raw, report, 2 if report["needs_review"] else 0)


def evaluate_logs(model, timeout, records):
    try:
        if not 0 < timeout <= 60:
            raise InputError("invalid_timeout")
        raw, report = _evaluate(model, timeout)
    except InputError as error:
        return RunResult(1, {"error": str(error)})
    except (OSError, UnicodeError, ValueError, RecursionError):
        return RunResult(1, {"error": "unreadable_or_invalid_input"})
    evidence = report["source_evidence"]
    failed = report["passed"] != report["total"] or evidence["passed"] != evidence["total"]
    return _record_result(records, raw, report, int(failed))
