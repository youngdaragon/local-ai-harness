"""Generate, grade and run a single library loan function."""

import ast
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from local_ai_harness.dispatch import runner as dispatch
from local_ai_harness.dispatch import task_runner as dispatch_tasks
from local_ai_harness.providers.transports import InputError, TASK_MODELS, run_bounded, strict_json


HERE = Path(__file__).resolve().parent
MODEL = "ornith-1.5:9b"
IMAGE = "sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34"
PROMPT = "prompts/C-loan_borrow.txt"
PROMPT_SHA = "9231c38e94d4379fca2bab9e927f8179b0ccd0a5ad080a364c3fe0a48b0ed506"
CASES_SHA = "a35a5588d1a3e9bde456941c8c1b95bcf4fc82bcc4a5c6518b38e913fdc89e03"
PROBE_SHA = "615d42ee9f33c7a295ea9dd697c251fe369b944cfdc6e9193f55a634839e0c41"
TOTAL = 12
NEGATIVE = 'def borrow(record, member):\n    return "unavailable"\n'


def read_frozen(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise InputError(f"frozen input changed: {path}")
    return data


def load_suite(suite):
    if suite is None:
        prompt = ("Define only borrow(record, member) for Python 3.11. The dict record has borrower "
                  "(None or member ID) and queue (FIFO list of member IDs). A loan is allowed when "
                  "borrower is None AND (the queue is empty OR the member is queue[0]). For an allowed "
                  "loan, pop index 0 only if queued, set borrower to member, return 'borrowed'. "
                  "For every other case return 'unavailable' without modifying anything.")
        cases = strict_json((HERE / "cases.json").read_bytes())
        return prompt, cases
    prompt = read_frozen(suite / PROMPT, PROMPT_SHA).decode("utf-8")
    cases = strict_json(read_frozen(suite / "hidden_cases.json", CASES_SHA))
    if len(cases) != TOTAL:
        raise InputError("unexpected number of frozen cases")
    return prompt, cases


def check_source(source):
    if not dispatch_tasks.bounded_text(source, dispatch_tasks.ARTIFACT_LIMIT):
        raise InputError("invalid candidate source size")
    try:
        module = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as error:
        raise InputError("invalid candidate syntax") from error
    body = module.body[1:] if ast.get_docstring(module) is not None else module.body
    if len(body) != 1 or not isinstance(body[0], ast.FunctionDef):
        raise InputError("candidate must only define borrow(record, member)")
    function = body[0]
    args = function.args
    if (function.name != "borrow" or [arg.arg for arg in args.args] != ["record", "member"]
            or args.posonlyargs or args.vararg or args.kwonlyargs or args.kwarg or args.defaults
            or function.decorator_list):
        raise InputError("candidate must only define borrow(record, member)")


def probe(stage, packet):
    name = f"library-loan-{uuid4().hex}"
    command = ["docker", "run", "--name", name, "--rm", "-i", "--pull=never",
               "--network=none", "--read-only", "--user=65534:65534", "--cap-drop=ALL",
               "--security-opt=no-new-privileges", "--cpus=0.5", "--memory=96m",
               "--pids-limit=24", "--ulimit", "nofile=64:64", "--ulimit", "fsize=1048576:1048576",
               "--mount", f"type=bind,source={stage.resolve()},target=/candidate,readonly",
               "--workdir=/candidate", IMAGE, "python", "-B", "/candidate/_probe.py"]
    code, output = run_bounded(command, json.dumps(packet).encode(), 12, 65536)
    if code not in ("0", "1", "125", "126", "127", "launch_failure"):
        run_bounded(["docker", "rm", "-f", name], b"", 10, 4096)
    if code != "0":
        raise InputError(f"Docker probe exit {code}: {output.decode(errors='replace')[-3000:]}")
    try:
        value = strict_json(output)
        if (value.keys() != {"results", "snapshot", "input_unchanged"}
                or not isinstance(value["snapshot"], dict) or not isinstance(value["results"], list)
                or type(value["input_unchanged"]) is not bool):
            raise ValueError("unexpected probe result")
    except (AttributeError, ValueError, TypeError, RecursionError) as error:
        raise InputError(f"invalid Docker probe output: {error}") from error
    return value


def read_library():
    return (HERE / "library.py").read_bytes()


def stage_source(stage, source, library):
    probe_bytes = (HERE / "probe.py").read_text(encoding="utf-8").encode("utf-8")
    if sha256(probe_bytes).hexdigest() != PROBE_SHA:
        raise InputError("frozen probe changed")
    (stage / "_probe.py").write_bytes(probe_bytes)
    (stage / "library.py").write_bytes(library)
    (stage / "loan_borrow.py").write_bytes(source.encode("utf-8"))


def evaluate_case(stage, case):
    started = monotonic()
    snapshot = None
    failures = []
    for number, step in enumerate(case["steps"], 1):
        packet = {key: value for key, value in step.items() if key != "expect"}
        try:
            value = probe(stage, {"snapshot": snapshot, **packet})
        except InputError as error:
            failures.append({"step": number, "kind": "runtime", "detail": str(error)})
            break
        snapshot = value["snapshot"]
        if value["results"] != step["expect"] or value["input_unchanged"] is not True:
            failures.append({"step": number, "kind": "assertion", "actual": value["results"],
                             "expected": step["expect"], "input_unchanged": value["input_unchanged"]})
    return {"name": case["name"], "pass": not failures, "failures": failures,
            "elapsed_ms": round((monotonic() - started) * 1000)}


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def score_source(source, cases, run, library):
    with TemporaryDirectory(dir=run) as directory:
        stage = Path(directory)
        stage_source(stage, source, library)
        return [evaluate_case(stage, case) for case in cases]


def run_gate(suite, runs, *, control):
    started = monotonic()
    prompt, cases = load_suite(suite)
    run = runs / uuid4().hex
    run.mkdir(parents=True)
    metrics = {"calls": 0, "review_calls": 0}
    failure = None
    source = NEGATIVE
    if not control:
        request = {"task": "codegen", "text": prompt}
        if not dispatch_tasks.valid_request(request):
            raise InputError("invalid codegen input")
        worker = dispatch_tasks.work(request, dispatch_tasks.CRITERIA["codegen"], None,
                                     MODEL, dispatch.OLLAMA_PORT, codegen_metrics=metrics)
        source, failure = worker["artifact"]["result"], worker["failure"]

    candidate = None
    results = []
    if source is not None:
        library = read_library()
        data = source.encode("utf-8")
        (run / "candidate.py").write_bytes(data)
        candidate = {"sha256": sha256(data).hexdigest(), "library_sha256": sha256(library).hexdigest(),
                     "source": source}
        try:
            check_source(source)
        except InputError as error:
            failure = str(error)
        results = score_source(source, cases, run, library)

    passed = sum(case["pass"] for case in results)
    accepted = not control and failure is None and passed == len(cases)
    report = {"status": "accepted" if accepted else "rejected", "mode": "control" if control else "generate",
              "score": {"passed": passed, "total": len(cases)}, "executed_cases": len(results),
              "failure": failure, "cases": results, "metrics": metrics,
              "model": None if control else MODEL, "model_digest": None if control else TASK_MODELS[MODEL],
              "image": IMAGE, "candidate_sha256": candidate["sha256"] if candidate else None,
              "library_sha256": candidate["library_sha256"] if candidate else None,
              "elapsed_ms": round((monotonic() - started) * 1000), "report": str(run / "report.json")}
    save_json(run / "report.json", report)
    if accepted:
        activation = run / "activation.json"
        save_json(activation, candidate)
        activation.replace(runs / "active.json")
    return report


def generate(suite, runs):
    return run_gate(suite, runs, control=False)


def negative_control(suite, runs):
    return run_gate(suite, runs, control=True)


def apply_active(runs, packet):
    active = strict_json((runs / "active.json").read_bytes())
    source = active["source"]
    check_source(source)
    if sha256(source.encode("utf-8")).hexdigest() != active["sha256"]:
        raise InputError("active source checksum mismatch")
    library = read_library()
    if sha256(library).hexdigest() != active["library_sha256"]:
        raise InputError("fixed library changed since approval")
    with TemporaryDirectory(dir=runs) as directory:
        stage = Path(directory)
        stage_source(stage, source, library)
        return probe(stage, packet)
