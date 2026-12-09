"""Durable, bounded dispatch for local tasks."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic

from local_ai_harness.dispatch import task_runner as dispatch_tasks
from local_ai_harness import log_analysis
from local_ai_harness.guards import injection_flag, policy_screen
from local_ai_harness.log_analysis import INPUT_BYTES, read_local, result, scan, valid_free_config
from local_ai_harness.paths import module_command
from local_ai_harness.providers.observation import ERROR_KINDS, review_observation
from local_ai_harness.providers.route_laya import resolve_worker
from local_ai_harness.providers.route_jev import ask_jev, execute_choice
from local_ai_harness.providers import gpu_queue
from local_ai_harness.providers.transports import InputError, UpstreamFailure, adapter_env, run_bounded, strict_json
from local_ai_harness.results import RunResult
from local_ai_harness.tasks import codegen, document_task

WORKERS = {
    "qwen3.5:4b": "v1 nested JSONL verification 8/8; unpublished raw log evaluation exact match 3/12",
    "gemma3:1b": "v1 nested JSONL verification 7/8; unpublished raw log evaluation exact match 0/12; 806 MB",
}
OLLAMA_PORT = 11434
REVIEW_TIMEOUT = 50
REVIEW_DIAGNOSTICS = (*ERROR_KINDS, "timeout", "invalid_output", "local_catalog_unavailable",
                      "local_model_unavailable", "invalid_adapter_deadline", "gateway_trace_unavailable",
                      "launch_failure", "output_limit", "read_failure", "process_isolation_failure",
                      "process_cleanup_failure", "redaction_unavailable", *log_analysis.GPU_QUEUE_FAILURES)
CRITERIA = (
    "Use only request_end records whose request ID matches exactly. Return the status "
    "(OK, explicit failure code, or UNKNOWN for missing, redacted or conflicting results), "
    "all matching evidence line numbers in order, and whether the result abstained. "
    "A CLI error or needs_review requires revision."
)


def write_job(path, job):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            suffix=".tmp", delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(job, output)
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_job(path):
    try:
        job = strict_json(read_local(path, 2 * 1024 * 1024))
    except (UnicodeError, ValueError, RecursionError) as error:
        raise InputError("invalid_job") from error
    required = {"request", "criteria", "status", "worker", "workers", "worker_history",
                "routing", "reviews", "revision", "reason"}
    if not isinstance(job, dict) or not required <= job.keys():
        raise InputError("invalid_job")
    request = job["request"]
    worker = job["worker"]
    if not isinstance(request, dict):
        raise InputError("invalid_job")
    if "handoff" in request and (request.get("task") != "document"
                                 or not document_handoff_valid(request["handoff"])):
        raise InputError("invalid_job")
    task = request.get("task")
    if task is None:
        valid = (all(isinstance(request.get(key), str) for key in ("format", "log", "request_id"))
                 and request["format"] in ("kv", "jsonl"))
        candidates = WORKERS
    else:
        valid = (dispatch_tasks.valid_request({key: value for key, value in request.items() if key != "handoff"})
                 and dispatch_tasks.bounded_text(job["criteria"], 2048))
        candidates = dispatch_tasks.WORKERS[task] if valid else {}
    if (job["status"] not in ("pending", "dispatching", "reviewing", "awaiting_approval", "approved")
            or not valid
            or not all(isinstance(job[key], list) for key in ("workers", "worker_history", "routing", "reviews"))
            or not all(isinstance(model, str) and model in candidates for model in job["workers"])
            or not all(isinstance(entry, dict) and {"provider", "worker", "outcome"} <= entry.keys()
                       and all(isinstance(entry[key], str) for key in ("provider", "worker", "outcome"))
                       and (not task or entry.get("model") is None or isinstance(entry["model"], str))
                       for entry in job["reviews"])
            or (worker is not None and (not isinstance(worker, dict)
                or not isinstance(worker.get("model"), str) or worker["model"] not in candidates
                or not isinstance(worker.get("exit"), str)
                or not isinstance(worker.get("artifact"), dict)))):
        raise InputError("invalid_job")
    for entry in job["reviews"]:
        legacy = entry.pop("response", None)
        if isinstance(legacy, dict) and "provider_observation" not in entry:
            steps = legacy.get("token_steps")
            if isinstance(steps, list) and len(steps) == 1 and isinstance(steps[0], dict):
                legacy = {"input_tokens": steps[0].get("input"), "output_tokens": steps[0].get("output"), **legacy}
            entry["provider_observation"] = review_observation(legacy)
            if entry["outcome"] != "revise" and entry.get("reason") == legacy.get("reason"):
                if entry.get("reason") not in REVIEW_DIAGNOSTICS:
                    entry["reason"] = None
    return job


def document_handoff_valid(handoff):
    return (isinstance(handoff, dict)
            and handoff.keys() == {"task_id", "source", "actor", "description", "observations"}
            and all(dispatch_tasks.bounded_text(handoff[key], 2048)
                    for key in ("task_id", "source", "actor", "description"))
            and len(handoff["task_id"]) <= 256
            and isinstance(handoff["observations"], list) and len(handoff["observations"]) <= 16
            and all(isinstance(item, dict) and item.keys() == {"line", "quote", "claim"}
                    and type(item["line"]) is int and item["line"] > 0
                    and all(dispatch_tasks.bounded_text(item[key], 2048) for key in ("quote", "claim"))
                    for item in handoff["observations"]))


def document_handoff(input_path, handoff_path, task_id):
    notes = {"actor": "harness", "description": "Read the original and extract text when needed.",
             "observations": []}
    if handoff_path is not None:
        try:
            notes = strict_json(read_local(handoff_path, 8192))
        except (UnicodeError, ValueError, RecursionError) as error:
            raise InputError("invalid_handoff") from error
        if not isinstance(notes, dict) or notes.keys() != {"actor", "description", "observations"}:
            raise InputError("invalid_handoff")
    handoff = {**notes, "task_id": task_id,
               "source": str(input_path.resolve())}
    if not document_handoff_valid(handoff):
        raise InputError("invalid_handoff")
    return handoff


def document_receipt(job):
    request = job["request"]
    handoff = request.get("handoff", {})
    worker = job["worker"]
    candidate = worker["artifact"].get("result") if worker else None
    evidence, unverified = document_task.required_evidence(request, candidate)
    for item in handoff.get("observations", []):
        matched = document_task.source_quote(request["text"], item)
        if matched:
            evidence.append({"line": item["line"], "quote": item["quote"], "kind": "upstream_quote_match"})
        unverified.append({**item, "reason": "upstream_claim_unverified" if matched else "upstream_quote_mismatch"})
    return {"task_id": handoff.get("task_id"), "source": handoff.get("source"),
            "status": job["status"], "result": candidate if job["status"] == "approved" else None,
            "evidence": evidence, "unverified": unverified}


def invoke(command, packet, timeout, limit, cwd=None, env=None, *, kill_tree=False):
    start = monotonic()
    code, output = run_bounded(command, json.dumps(packet).encode(), timeout, limit, cwd=cwd, env=env,
                               kill_tree=kill_tree)
    try:
        value = strict_json(output)
    except (ValueError, RecursionError):
        value = None
    return code, value if isinstance(value, dict) else {}, round((monotonic() - start) * 1000)


def select_worker(packet, attempts, workers=WORKERS):
    candidates = {key: value for key, value in workers.items() if key not in attempts}
    if not candidates:
        return None, {"reason": "worker_limit"}
    code, answer, ms = invoke(
        module_command("local_ai_harness.providers.route_laya"),
        {**packet, "candidates": candidates}, 20, 4096,
    )
    return resolve_worker(candidates, code, answer, ms)


def work(request, packet, model, directory):
    try:
        # The worker may wait for the GPU slot before its model call starts.
        gpu_wait = gpu_queue.worker_wait(model)[0]
    except UpstreamFailure:
        gpu_wait = 0
    with TemporaryDirectory(dir=directory) as isolated:
        root = Path(isolated)
        source = root / "input.log"
        source.write_text(request["log"], encoding="utf-8", newline="")
        code, report, ms = invoke(
            module_command("local_ai_harness.dispatch.worker"),
            {**packet, "request_id": request["request_id"], "model": model},
            40 + gpu_wait, 65536, cwd=root,
        )
    return {
        "model": model, "exit": code, "elapsed_ms": ms, "artifact": report,
        "failure": report.get("error") or (report.get("review") or {}).get("reason")
        or (None if code == "0" else code),
        "question": "Can you provide valid request_end records for this request?"
        if (report.get("review") or {}).get("reason") == "invalid_input" else None,
    }


class _Blocked(Exception):
    pass


def review(config, packet):
    from local_ai_harness.providers import gateway
    start = monotonic()
    command = log_analysis.bounded_reviewer_command(config)
    try:
        if command is None:
            raise _Blocked
        with TemporaryDirectory() as isolated, gateway.call(
                config["provider"], "review dispatch result", timeout=REVIEW_TIMEOUT) as deadline:
            env = {**adapter_env(), "HARNESS_ADAPTER_DEADLINE": str(deadline)}
            code, answer, _ = invoke(command, packet, deadline - monotonic(), 8192, cwd=isolated, env=env,
                                     kill_tree=True)
    except _Blocked:
        code, answer = log_analysis.REVIEWER_BLOCKED, {}
    except gateway.UpstreamFailure as error:
        code, answer = str(error), {}
    except OSError:
        code, answer = "review_io_failure", {}
    ms = round((monotonic() - start) * 1000)
    outcome = answer.get("outcome")
    reason = answer.get("reason")
    if code != "0":
        outcome = "failed"
        reason = code
    elif outcome not in ("approved", "revise", "quota", "auth_required", "denied"):
        outcome = "failed"
        reason = "invalid_output"
    elif outcome == "revise" and not (isinstance(reason, str) and reason.strip()):
        outcome = "failed"
        reason = "missing_revision_reason"
    elif outcome != "revise" and reason not in REVIEW_DIAGNOSTICS:
        reason = None
    entry = {"provider": config["provider"], "outcome": outcome, "reason": reason,
             "elapsed_ms": ms, "provider_observation": review_observation(answer)}
    if "redaction" in answer:
        try:
            entry["redaction"] = log_analysis.redaction_record(answer["redaction"])
        except ValueError:
            entry.update(outcome="failed", reason="invalid_output")
    return entry


# Worker outputs that propose actions or claims of their own. Translations and image answers restate the input.
POLICY_SCREENED = ("codegen", "document")


def run_job(path, job, reviewers, resume, retry, use_jev):
    if job["status"] == "approved" or job["reason"] in (
            "interrupted_review", "revision_limit", "unchanged_artifact", "log_rules_final"):
        return
    if job["status"] == "awaiting_approval" and not resume:
        return
    if job["status"] == "reviewing":
        job.update(status="awaiting_approval", reason="interrupted_review")
        write_job(path, job)
        return
    if job["status"] == "dispatching":
        job.update(status="awaiting_approval", reason="interrupted_worker")
        write_job(path, job)
        if not resume:
            return
    if job["reason"] == "interrupted_worker" and job["revision"] is None:
        job["revision"] = "Previous local worker ended before its artifact was recovered."
    request = job["request"]
    task = request.get("task")
    if task:
        workers = dispatch_tasks.WORKERS[task]
        packet = {"task": task, "criteria": job["criteria"]}
    else:
        workers = WORKERS
        packet = {"task": "Determine one log request outcome", "criteria": CRITERIA,
                  "format": request["format"]}
    while True:
        if job["worker"] is None or job["revision"] is not None:
            previous = job["worker"]
            route_packet = {**packet, "revision": job["revision"]}
            model, route = select_worker(route_packet, job["workers"], workers)
            if model is None:
                job.update(status="awaiting_approval", reason="revision_limit")
                break
            jev = {}
            if not task and use_jev and route.get("failure") == "below_confidence" and not job.get("jev_attempted"):
                job["jev_attempted"] = True
                write_job(path, job)
                (decision, _), lines, reason = scan(request["log"], request["request_id"], request["format"])
                jev = ask_jev({**packet, "scan_reason": reason, "evidence_count": len(lines)})
                route["jev"] = jev
            job["workers"].append(model)
            job["routing"].append({**route, "revision": job["revision"]})
            job.update(status="dispatching", reason=None)
            write_job(path, job)
            selected_worker = None
            if "choice" in jev:
                selected_worker, failure = execute_choice(jev["choice"], request, model, decision, lines, reason)
                if failure:
                    jev["execution_failure"] = failure
                    write_job(path, job)
            if task:
                warning = injection_flag.WARNING if job.get("injection", {}).get("flagged") else None
                job["worker"] = dispatch_tasks.work(request, job["criteria"], job["revision"], model, OLLAMA_PORT,
                                                    warning=warning)
            else:
                job["worker"] = selected_worker or work(request, route_packet, model, path.parent)
            job["worker_history"].append(job["worker"])
            if job["worker"].get("failure") in log_analysis.GPU_QUEUE_FAILURES:
                # A busy GPU goes to a person; it is not routed to another worker or reviewer.
                # Resuming retries the same step: the attempt does not count against a worker, and the
                # previous result and pending revision stay so the unchanged-result check still applies.
                job["workers"].pop()
                job.update(worker=previous, status="awaiting_approval", reason="gpu_unavailable")
                break
            job.update(status="pending", revision=None)
            current_result = job["worker"]["artifact"].get("result")
            if (previous and (not task or current_result is not None)
                    and previous["artifact"].get("result") == current_result):
                before = (previous["exit"], previous["artifact"].get("needs_review"))
                after = (job["worker"]["exit"], job["worker"]["artifact"].get("needs_review"))
                if before == after:
                    job.update(status="awaiting_approval", reason="unchanged_artifact")
                    break
            output_marked = False
            if task in POLICY_SCREENED and isinstance(current_result, str):
                # A mark, or a screen that cannot finish, goes to a person instead of the revision loop.
                # Resuming after that review goes on to the reviewers without screening the same result again.
                job["worker"]["policy_screen"] = policy_screen.screen(current_result, port=OLLAMA_PORT)
                output_marked = job["worker"]["policy_screen"]["needs_review"]
            input_marked = job.get("injection", {}).get("needs_review") and not job.get("injection_held")
            if output_marked:
                # One stop covers both: the person sees the job's input marks with the output marks.
                job.update(status="awaiting_approval", reason="policy_flag")
                if input_marked:
                    job["injection_held"] = True
                break
            if input_marked:
                # Held once: after a person has looked, revisions and resumes do not stop here again.
                job.update(injection_held=True, status="awaiting_approval", reason="injection_flag")
                break
            write_job(path, job)

        worker = job["worker"]
        artifact = worker["artifact"]
        locally_valid = worker["exit"] == "0" and artifact.get("needs_review") is False
        review_key = "provider"
        if task:
            if not locally_valid or not dispatch_tasks.bounded_text(
                    artifact.get("result"), dispatch_tasks.ARTIFACT_LIMIT + 1):
                job["revision"] = worker.get("failure") or "invalid_worker_artifact"
                write_job(path, job)
                continue
            reviewer_model = next((model for model in workers if model != worker["model"]), None)
            reviewers = [{"provider": "ollama", "model": reviewer_model}] if reviewer_model else []
            review_key = "model"
            if task == "document":
                _, missing = document_task.required_evidence(request, artifact["result"])
                if missing:
                    locally_valid = False
                    worker["unverified"] = missing
        else:
            # External review sees selected evidence without IDs, paths or unrelated records.
            (decision, status), lines, scan_reason = scan(
                request["log"], request["request_id"], request["format"])
            evidence = result(status, lines)
            worker_result = artifact.get("result")
            verdict_packet = {**packet, "evidence": evidence, "decision": decision, "scan_reason": scan_reason,
                              "artifact": worker_result, "exit": worker["exit"],
                              "needs_review": artifact.get("needs_review")}
            locally_valid = locally_valid and worker_result == evidence
            if len(json.dumps(verdict_packet)) > 4096:
                job.update(status="awaiting_approval", reason="review_input_limit")
                break
        attempted = {(entry.get(review_key), entry["worker"]) for entry in job["reviews"]}
        temporary_failures = {"quota", "auth_required", "denied", "failed"}
        unavailable = {entry.get(review_key) for entry in job["reviews"]
                       if entry["outcome"] in temporary_failures}
        job["revision"] = None
        eligible = [config for config in reviewers if config[review_key] not in unavailable
                    and (config[review_key], worker["model"]) not in attempted]
        if retry:
            eligible.extend(config for config in reviewers if config[review_key] in unavailable
                            and not any(entry.get(review_key) == config[review_key] and entry.get("retry")
                                        for entry in job["reviews"]))
        for config in eligible:
            entry = {"provider": config["provider"], "worker": worker["model"], "outcome": "started"}
            if task:
                entry["model"] = config["model"]
            if config[review_key] in unavailable:
                entry["retry"] = True
                entry["retry_started_at"] = datetime.now(timezone.utc).isoformat()
            job["reviews"].append(entry)
            job.update(status="reviewing", reason=None)
            write_job(path, job)
            if task:
                entry.update(dispatch_tasks.review(request, job["criteria"], worker, config["model"], OLLAMA_PORT))
            else:
                entry.update(review(config, verdict_packet))
            job["status"] = "pending"
            if entry["outcome"] == "approved" and locally_valid:
                job.update(status="approved", reason=None)
                write_job(path, job)
                return
            if entry["outcome"] in ("revise", "approved"):
                job["revision"] = (entry["reason"] if entry["outcome"] == "revise" else
                                   "CLI artifact failed the local evidence check")
                if not task and locally_valid:
                    job.update(status="awaiting_approval", reason="log_rules_final")
                    write_job(path, job)
                    return
                if worker.get("unverified"):
                    job["revision"] += "\nMissing required source facts: " + json.dumps(
                        worker["unverified"], ensure_ascii=False)
                write_job(path, job)
                break
            write_job(path, job)
        if job["revision"] is None:
            if worker.get("unverified"):
                job.update(status="awaiting_approval", reason="required_source_facts_unverified")
            else:
                job.update(status="awaiting_approval", reason="no_local_review" if task else "no_free_review")
            break
    write_job(path, job)


@contextmanager
def _job_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock = sqlite3.connect(str(path) + ".lock", timeout=0, isolation_level=None)
    except sqlite3.Error as error:
        raise InputError("job_lock_failure") from error
    try:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.Error as error:
            reason = "job_busy" if error.sqlite_errorcode == sqlite3.SQLITE_BUSY else "job_lock_failure"
            raise InputError(reason) from error
        yield
    finally:
        lock.close()


def dispatch(*, job: Path, task: str | None = None, input: Path | None = None,
             source_language: str | None = None, target_language: str | None = None, prompt: str | None = None,
             task_id: str | None = None, handoff: Path | None = None, request_id: str | None = None,
             log: Path | None = None, log_format: str | None = None, reviewers: Path | None = None,
             resume: bool = False, use_jev: bool = False, retry_unavailable: bool = False) -> RunResult:
    """Run or resume one durable dispatch job under an exclusive job lock."""
    try:
        path = job.resolve()
        reviewer_config = reviewers
        if log_format not in (None, "kv", "jsonl"):
            raise InputError("invalid_format")
        request = None
        if retry_unavailable and not resume:
            raise InputError("retry_requires_resume")
        if task != "document" and (handoff is not None or task_id is not None):
            raise InputError("document_task_required")
        if task is not None:
            if not isinstance(task, str) or task not in dispatch_tasks.WORKERS:
                raise InputError("invalid_task")
            if reviewer_config or use_jev or any(value is not None for value in (log, request_id, log_format)):
                raise InputError("conflicting_task_options")
            request = dispatch_tasks.read_request(task, input, source_language, target_language, prompt)
            if task == "document":
                request["handoff"] = document_handoff(input, handoff, task_id if task_id is not None else path.stem)
        elif any(value is not None for value in (input, source_language, target_language, prompt)):
            raise InputError("task_required")
        elif log or request_id:
            if log is None or not isinstance(request_id, str) or not 0 < len(request_id) <= 256:
                raise InputError("invalid_request")
            request = {"request_id": request_id, "format": log_format or "kv",
                       "log": read_local(log, INPUT_BYTES)}
        with _job_lock(path):
            exists = path.exists()
            if exists:
                job = read_job(path)
                if request is not None:
                    match = request == job["request"]
                    if ("handoff" in request and "handoff" not in job["request"]
                            and handoff is None and task_id is None):
                        match = {key: value for key, value in request.items() if key != "handoff"} == job["request"]
                    if not match:
                        raise InputError("job_request_mismatch")
            elif resume or request is None:
                raise InputError("job_missing")
            else:
                job = {"request": request, "criteria": dispatch_tasks.CRITERIA.get(task, CRITERIA),
                       "status": "pending",
                       "worker": None, "workers": [], "worker_history": [], "routing": [], "reviews": [],
                       "revision": None, "reason": None}
                if "text" in request:
                    # Marked lines reach the worker with a warning; the job then waits for a person.
                    job["injection"] = injection_flag.flag(request["text"], file=str(input), port=OLLAMA_PORT)
            if job["request"].get("task") and (reviewer_config or use_jev):
                raise InputError("conflicting_task_options")
            if job["request"].get("task") == "codegen" and job["status"] != "approved":
                codegen.require_python_311()
            reviewers = strict_json(read_local(reviewer_config, 16384)) if reviewer_config else []
            if (not isinstance(reviewers, list) or not all(map(valid_free_config, reviewers))
                    or len({entry["provider"] for entry in reviewers}) != len(reviewers)):
                raise InputError("invalid_reviewers")
            if any(log_analysis.bounded_reviewer_command(entry) is None for entry in reviewers):
                return RunResult(1, {"status": "blocked", "reason": log_analysis.REVIEWER_BLOCKED,
                                     "adapter_started": False})
            if not exists:
                write_job(path, job)
            run_job(path, job, reviewers, resume, retry_unavailable, use_jev)
            response = {key: value for key, value in job.items() if key != "request"}
            if job["request"].get("handoff"):
                response["receipt"] = document_receipt(job)
            return RunResult(0 if job["status"] == "approved" else 2, response)
    except InputError as error:
        return RunResult(1, {"error": str(error)})
    except (OSError, UnicodeError, ValueError, RecursionError):
        return RunResult(1, {"error": "unreadable_or_invalid_input"})
