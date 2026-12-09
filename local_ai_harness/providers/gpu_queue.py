"""One GPU model at a time across every harness process on this machine.

A model placed on the GPU runs only while its caller holds an OS file lock. The
holder unloads any other model that occupies VRAM before running its own, and
asks Ollama to keep its model only briefly. A model placed on the CPU is sent
with num_gpu=0 and never waits for the lock. Waiting longer than the limit
raises GpuQueueTimeout; nothing falls back to an unqueued call.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

from local_ai_harness.providers.transports import UpstreamFailure, local_json

# Model -> where it runs. Unlisted models run on the GPU through the queue.
# Small models fit in system RAM and run fast enough on the CPU, which keeps
# them from evicting the GPU model another task is using.
PLACEMENT = {
    "gemma3:1b": {"device": "cpu"},
    "qwen3-embedding:0.6b": {"device": "cpu"},
}
KEEP_ALIVE = "2m"
DEFAULT_WAIT_SECONDS = 300
POLL_SECONDS = 0.2
CATALOG_TIMEOUT = 3


class GpuQueueTimeout(UpstreamFailure):
    def __init__(self, info):
        super().__init__("gpu_queue_timeout")
        self.info = info


def queue_dir():
    if configured := os.environ.get("HARNESS_GPU_QUEUE"):
        return Path(configured)
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_STATE_HOME")
    return (Path(base) if base else Path.home() / ".local" / "state") / "local-ai-harness" / "gpu"


def wait_limit():
    raw = os.environ.get("HARNESS_GPU_WAIT_SECONDS")
    if raw is None:
        return DEFAULT_WAIT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value <= 0:
        raise UpstreamFailure("invalid_gpu_wait")
    return value


def placement(model):
    return PLACEMENT.get(model, {"device": "gpu"})


def place(model, body):
    """Return the Ollama request body with the model's placement and a short keep_alive."""
    options = dict(body.get("options") or {})
    if placement(model)["device"] == "cpu":
        options["num_gpu"] = 0
    return {**body, "options": options, "keep_alive": KEEP_ALIVE}


TICKET_LOCK_OFFSET = 1 << 30  # Windows locks are mandatory, so lock a byte past the ticket's content.


def _try_lock(handle, offset=0):
    handle.seek(offset)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(handle, offset=0):
    handle.seek(offset)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _record(directory, event, **fields):
    try:
        with (directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"at": _now(), "pid": os.getpid(), "event": event, **fields}) + "\n")
    except OSError as error:
        raise UpstreamFailure("gpu_queue_unavailable") from error


def _unload_others(model, port, fetch):
    try:
        loaded = fetch("GET", port, "/api/ps", timeout=CATALOG_TIMEOUT).get("models")
    except (HTTPException, OSError, ValueError, UpstreamFailure):
        return [], "ps_unavailable"
    unloaded, failure = [], None
    for entry in loaded if isinstance(loaded, list) else ():
        name = entry.get("name") if isinstance(entry, dict) else None
        vram = entry.get("size_vram") if isinstance(entry, dict) else None
        if not isinstance(name, str) or name == model or type(vram) is not int or vram <= 0:
            continue
        try:
            fetch("POST", port, "/api/generate", json.dumps({"model": name, "keep_alive": 0}).encode(),
                       timeout=60)
            unloaded.append(name)
        except (HTTPException, OSError, ValueError, UpstreamFailure):
            failure = "unload_failed"
    return unloaded, failure


def _waiting_hook():
    """Called once per poll while waiting; tests replace it to act during the wait."""


@contextmanager
def slot(model, port, *, role, wait=None, fetch=local_json):
    """Hold the machine-wide GPU slot for one Ollama call to `model`.

    Yields a dict recording the placement, wait time and models unloaded.
    `fetch` sends the Ollama requests that list and unload models.
    """
    if placement(model)["device"] == "cpu":
        yield {"device": "cpu", "wait_ms": 0, "unloaded": []}
        return
    limit = wait_limit() if wait is None else wait
    directory = queue_dir()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "waiting").mkdir(exist_ok=True)
        lock = (directory / "gpu.lock").open("a+b")
    except OSError as error:
        raise UpstreamFailure("gpu_queue_unavailable") from error
    me = {"pid": os.getpid(), "model": model, "role": role}
    started = monotonic()
    ticket = directory / "waiting" / f"{os.getpid()}-{uuid4().hex}.json"
    marker = None
    try:
        if not _try_lock(lock):
            holder = _read_json(directory / "holder.json")
            _record(directory, "wait", model=model, role=role, holder=holder)
            try:
                # The waiter keeps its own ticket locked so status() can drop tickets of dead processes.
                marker = ticket.open("w+b")
                _try_lock(marker, TICKET_LOCK_OFFSET)
                marker.seek(0)
                marker.write(json.dumps({**me, "since": _now()}).encode())
                marker.flush()
            except OSError as error:
                raise UpstreamFailure("gpu_queue_unavailable") from error
            while not _try_lock(lock):
                waited = monotonic() - started
                if waited >= limit:
                    info = {"device": "gpu", "wait_ms": round(waited * 1000),
                            "holder": _read_json(directory / "holder.json")}
                    _record(directory, "timeout", model=model, role=role, wait_ms=info["wait_ms"],
                            holder=info["holder"])
                    raise GpuQueueTimeout(info)
                _waiting_hook()
                sleep(min(POLL_SECONDS, max(0.0, limit - waited)))
        wait_ms = round((monotonic() - started) * 1000)
        try:
            (directory / "holder.json").write_text(json.dumps({**me, "since": _now()}), encoding="utf-8")
            _record(directory, "acquired", model=model, role=role, wait_ms=wait_ms)
            unloaded, failure = _unload_others(model, port, fetch)
            info = {"device": "gpu", "wait_ms": wait_ms, "unloaded": unloaded}
            if failure:
                info["unload_failure"] = failure
            if unloaded or failure:
                _record(directory, "unload", model=model, unloaded=unloaded, failure=failure)
            yield info
        finally:
            try:
                (directory / "holder.json").unlink(missing_ok=True)
                _record(directory, "released", model=model, role=role)
            finally:
                _unlock(lock)
    finally:
        if marker:
            marker.close()
            ticket.unlink(missing_ok=True)
        lock.close()


def status():
    """Report whether a harness process holds the GPU and which requests wait for it."""
    directory = queue_dir()
    try:
        with (directory / "gpu.lock").open("a+b") as lock:
            locked = not _try_lock(lock)
            if not locked:
                _unlock(lock)
    except OSError:
        locked = False
    waiting = []
    for path in sorted((directory / "waiting").glob("*.json")) if (directory / "waiting").is_dir() else ():
        try:
            with path.open("r+b") as ticket:
                alive = not _try_lock(ticket, TICKET_LOCK_OFFSET)
                if not alive:
                    _unlock(ticket, TICKET_LOCK_OFFSET)
        except OSError:
            continue
        if not alive:
            path.unlink(missing_ok=True)
            continue
        if entry := _read_json(path):
            waiting.append(entry)
    return {"locked": locked, "holder": _read_json(directory / "holder.json") if locked else None,
            "waiting": waiting}
