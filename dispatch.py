"""Durable, bounded dispatch for the log outcome CLI."""
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic

from harness import INPUT_BYTES, ROOT, read_local, result, scan, valid_free_config
from route_jev import ask_jev, execute_choice
from transports import InputError, adapter_env, run_bounded, strict_json

WORKERS = {
    "qwen3.5:4b": "v1 nested JSONL verification 8/8; cuteclaw raw log exact match 3/12",
    "gemma3:1b": "v1 nested JSONL verification 7/8; cuteclaw raw log exact match 0/12; 806 MB",
}
CRITERIA = (
    "Use only request_end records whose request ID matches exactly. Return the status "
    "(OK, explicit failure code, or UNKNOWN for missing, redacted or conflicting results), "
    "all matching evidence line numbers in order, and whether the result abstained. "
    "A CLI error or needs_review requires revision."
)


def add_command(commands):
    parser = commands.add_parser("dispatch", help="dispatch a log assessment and review")
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--request-id")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--format", choices=("kv", "jsonl"), default="kv")
    parser.add_argument("--reviewers", type=Path, help="ordered list of verified free adapters")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--use-jev", action="store_true",
                        help="allow one free Jev routing request on low Laya confidence")
    parser.add_argument("--retry-unavailable", action="store_true",
                        help="on resume, allow one retry of a previously unavailable reviewer")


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
    if (job["status"] not in ("pending", "dispatching", "reviewing", "awaiting_approval", "approved")
            or not isinstance(request, dict)
            or not all(isinstance(request.get(key), str) for key in ("format", "log", "request_id"))
            or request["format"] not in ("kv", "jsonl")
            or not all(isinstance(job[key], list) for key in ("workers", "worker_history", "routing", "reviews"))
            or not all(isinstance(model, str) and model in WORKERS for model in job["workers"])
            or not all(isinstance(entry, dict) and {"provider", "worker", "outcome"} <= entry.keys()
                       and all(isinstance(entry[key], str) for key in ("provider", "worker", "outcome"))
                       for entry in job["reviews"])
            or (worker is not None and (not isinstance(worker, dict)
                or not isinstance(worker.get("model"), str)
                or not isinstance(worker.get("exit"), str)
                or not isinstance(worker.get("artifact"), dict)))):
        raise InputError("invalid_job")
    return job


def invoke(command, packet, timeout, limit, cwd=None, env=None):
    start = monotonic()
    code, output = run_bounded(command, json.dumps(packet).encode(), timeout, limit, cwd=cwd, env=env)
    try:
        value = strict_json(output)
    except (ValueError, RecursionError):
        value = None
    return code, value if isinstance(value, dict) else {}, round((monotonic() - start) * 1000)


def select_worker(packet, attempts):
    candidates = {key: value for key, value in WORKERS.items() if key not in attempts}
    if not candidates:
        return None, {"reason": "worker_limit"}
    code, answer, ms = invoke(
        [sys.executable, str(ROOT / "route_laya.py")],
        {**packet, "candidates": candidates}, 20, 4096,
    )
    selected = answer.get("selected")
    confidence = answer.get("confidence")
    if (code == "0" and isinstance(selected, str) and selected in candidates
            and type(confidence) in (int, float) and 0.65 <= confidence <= 1):
        return selected, {"reason": "laya", "elapsed_ms": ms, "details": answer}
    return next(iter(candidates)), {
        "reason": "evaluated_fallback", "elapsed_ms": ms,
        "failure": answer.get("failure", (
            "below_confidence" if isinstance(selected, str) and selected in candidates
            else "no_choice" if code == "0" else code
        )),
        "details": {key: answer[key] for key in ("selected", "confidence") if key in answer},
    }


def work(request, packet, model, directory):
    with TemporaryDirectory(dir=directory) as isolated:
        root = Path(isolated)
        source = root / "input.log"
        source.write_text(request["log"], encoding="utf-8", newline="")
        code, report, ms = invoke(
            [sys.executable, str(ROOT / "dispatch_worker.py")],
            {**packet, "request_id": request["request_id"], "model": model},
            40, 65536, cwd=root,
        )
    return {
        "model": model, "exit": code, "elapsed_ms": ms, "artifact": report,
        "failure": report.get("error") or (report.get("review") or {}).get("reason")
        or (None if code == "0" else code),
        "question": "Can you provide valid request_end records for this request?"
        if (report.get("review") or {}).get("reason") == "invalid_input" else None,
    }


def review(config, packet):
    with TemporaryDirectory() as isolated:
        code, answer, ms = invoke(config["argv"], packet, 50, 8192, cwd=isolated, env=adapter_env())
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
    return {"provider": config["provider"], "outcome": outcome, "reason": reason,
            "elapsed_ms": ms, "response": answer}


def run_job(path, job, reviewers, resume, retry, use_jev):
    if job["status"] == "approved" or job["reason"] in (
            "interrupted_review", "revision_limit", "unchanged_artifact"):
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
    packet = {"task": "Determine one log request outcome", "criteria": CRITERIA,
              "format": request["format"]}
    while True:
        if job["worker"] is None or job["revision"] is not None:
            previous = job["worker"]
            route_packet = {**packet, "revision": job["revision"]}
            model, route = select_worker(route_packet, job["workers"])
            if model is None:
                job.update(status="awaiting_approval", reason="revision_limit")
                break
            jev = {}
            if use_jev and route.get("failure") == "below_confidence" and not job.get("jev_attempted"):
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
            job["worker"] = selected_worker or work(request, route_packet, model, path.parent)
            job["worker_history"].append(job["worker"])
            job.update(status="pending", revision=None)
            if previous and previous["artifact"].get("result") == job["worker"]["artifact"].get("result"):
                before = (previous["exit"], previous["artifact"].get("needs_review"))
                after = (job["worker"]["exit"], job["worker"]["artifact"].get("needs_review"))
                if before == after:
                    job.update(status="awaiting_approval", reason="unchanged_artifact")
                    break
            write_job(path, job)

        worker = job["worker"]
        artifact = worker["artifact"]
        # Normalize records locally. The external review sees evidence for the requested
        # record and the contract, without the request ID, paths or unrelated raw lines.
        (decision, status), lines, scan_reason = scan(
            request["log"], request["request_id"], request["format"])
        evidence = result(status, lines)
        worker_result = artifact.get("result")
        verdict_packet = {**packet, "evidence": evidence, "decision": decision, "scan_reason": scan_reason,
                          "artifact": worker_result, "exit": worker["exit"],
                          "needs_review": artifact.get("needs_review")}
        locally_valid = (worker["exit"] == "0" and artifact.get("needs_review") is False
                         and worker_result == evidence)
        if len(json.dumps(verdict_packet)) > 4096:
            job.update(status="awaiting_approval", reason="review_input_limit")
            break
        attempted = {(entry["provider"], entry["worker"]) for entry in job["reviews"]}
        temporary_failures = {"quota", "auth_required", "denied", "failed"}
        unavailable = {entry["provider"] for entry in job["reviews"]
                       if entry["outcome"] in temporary_failures}
        job["revision"] = None
        eligible = [config for config in reviewers if config["provider"] not in unavailable
                    and (config["provider"], worker["model"]) not in attempted]
        if retry:
            eligible.extend(config for config in reviewers if config["provider"] in unavailable
                            and not any(entry["provider"] == config["provider"] and entry.get("retry")
                                        for entry in job["reviews"]))
        for config in eligible:
            provider = config["provider"]
            entry = {"provider": provider, "worker": worker["model"], "outcome": "started"}
            if provider in unavailable:
                entry["retry"] = True
            job["reviews"].append(entry)
            job.update(status="reviewing", reason=None)
            write_job(path, job)
            entry.update(review(config, verdict_packet))
            job["status"] = "pending"
            if entry["outcome"] == "approved" and locally_valid:
                job.update(status="approved", reason=None)
                write_job(path, job)
                return
            if entry["outcome"] in ("revise", "approved"):
                job["revision"] = (entry["reason"] if entry["outcome"] == "revise"
                                   else "CLI artifact failed the local evidence check")
                write_job(path, job)
                break
            write_job(path, job)
        if job["revision"] is None:
            job.update(status="awaiting_approval", reason="no_free_review")
            break
    write_job(path, job)


def dispatch(args):
    path = args.job.resolve()
    request = None
    if args.retry_unavailable and not args.resume:
        raise InputError("retry_requires_resume")
    if args.log or args.request_id:
        if args.log is None or not args.request_id or len(args.request_id) > 256:
            raise InputError("invalid_request")
        request = {"request_id": args.request_id, "format": args.format,
                   "log": read_local(args.log, INPUT_BYTES)}
    reviewers = strict_json(read_local(args.reviewers, 16384)) if args.reviewers else []
    if (not isinstance(reviewers, list) or not all(map(valid_free_config, reviewers))
            or len({entry["provider"] for entry in reviewers}) != len(reviewers)):
        raise InputError("invalid_reviewers")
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
        if path.exists():
            job = read_job(path)
            if request is not None and job["request"] != request:
                raise InputError("job_request_mismatch")
        elif args.resume or request is None:
            raise InputError("job_missing")
        else:
            job = {"request": request, "criteria": CRITERIA, "status": "pending",
                   "worker": None, "workers": [], "worker_history": [], "routing": [], "reviews": [],
                   "revision": None, "reason": None}
            write_job(path, job)
        run_job(path, job, reviewers, args.resume, args.retry_unavailable, args.use_jev)
        print(json.dumps({key: value for key, value in job.items() if key != "request"}))
        return 0 if job["status"] == "approved" else 2
    finally:
        lock.close()
