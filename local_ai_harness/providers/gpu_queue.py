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
UNLOAD_SECONDS = 30
# Time a worker may spend on the catalog and on confirming unloads, on top of its wait and its call.
SETTLE_SECONDS = UNLOAD_SECONDS + 2 * CATALOG_TIMEOUT


class GpuQueueTimeout(UpstreamFailure):
    def __init__(self, info):
        super().__init__("gpu_queue_timeout")
        self.info = info


def queue_dir():
    if configured := os.environ.get("HARNESS_GPU_QUEUE"):
        # Workers run in other folders, so a relative path would name a different lock.
        if not Path(configured).is_absolute():
            raise UpstreamFailure("invalid_gpu_queue")
        return Path(configured)
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_STATE_HOME")
    try:
        root = Path(base) if base else Path.home() / ".local" / "state"
    except RuntimeError as error:  # no home folder in a reduced environment
        raise UpstreamFailure("gpu_queue_unavailable") from error
    return root / "local-ai-harness" / "gpu"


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


def worker_wait(model, wait=None):
    """Return (seconds to add to a worker's call timeout, environment that sets its GPU wait).

    The added time covers the wait for the slot and the time to settle VRAM, so a busy GPU ends
    in a queue reason from the worker rather than in the caller's generic timeout.
    """
    if placement(model)["device"] == "cpu":
        return 0.0, None
    seconds = wait_limit() if wait is None else max(0.001, wait)
    return seconds + SETTLE_SECONDS, {**os.environ, "HARNESS_GPU_WAIT_SECONDS": repr(seconds)}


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


def _gpu_models(model, port, fetch, deadline):
    """Names of other models that hold VRAM now.

    Ollama can leave /api/ps unanswered for seconds while it frees a large model, so a timed-out
    request is asked again until `deadline`, each repeat given no more time than is left; any other failure
    stops at once.
    """
    timeout = CATALOG_TIMEOUT
    while True:
        try:
            loaded = fetch("GET", port, "/api/ps", timeout=timeout).get("models")
            break
        except TimeoutError as error:
            # Give up at once when the pause before the repeat would use up the deadline.
            if deadline - monotonic() <= POLL_SECONDS:
                raise UpstreamFailure("gpu_state_unavailable") from error
            sleep(POLL_SECONDS)
            timeout = min(CATALOG_TIMEOUT, deadline - monotonic())
            if timeout <= 0:  # a late wake-up
                raise UpstreamFailure("gpu_state_unavailable") from error
        except (HTTPException, OSError, ValueError, UpstreamFailure) as error:
            raise UpstreamFailure("gpu_state_unavailable") from error
    # Ollama always reports size_vram; an entry without it leaves VRAM use unknown.
    if not isinstance(loaded, list) or not all(
            isinstance(entry, dict) and isinstance(entry.get("name"), str) and type(entry.get("size_vram")) is int
            for entry in loaded):
        raise UpstreamFailure("gpu_state_unavailable")
    return [entry["name"] for entry in loaded if entry["name"] != model and entry["size_vram"] > 0]


def _unload_others(model, port, fetch):
    """Unload other GPU models and return their names once /api/ps no longer lists them in VRAM.

    Every unload request and the confirmation share one UNLOAD_SECONDS deadline.
    """
    deadline = monotonic() + UNLOAD_SECONDS
    others = _gpu_models(model, port, fetch, deadline)
    for name in others:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise UpstreamFailure("gpu_unload_failed")
        try:
            fetch("POST", port, "/api/generate", json.dumps({"model": name, "keep_alive": 0}).encode(),
                  timeout=remaining)
        except (HTTPException, OSError, ValueError, UpstreamFailure) as error:
            raise UpstreamFailure("gpu_unload_failed") from error
    # Ollama may finish freeing memory after it answers the unload request.
    while others and _gpu_models(model, port, fetch, deadline):
        if monotonic() >= deadline:
            raise UpstreamFailure("gpu_unload_failed")
        sleep(POLL_SECONDS)
    return others


def keep_briefly(model, port, fetch=local_json, *, timeout=CATALOG_TIMEOUT):
    """Set a short keep_alive on a loaded model whose request could not carry one."""
    try:
        fetch("POST", port, "/api/generate", json.dumps({"model": model, "keep_alive": KEEP_ALIVE}).encode(),
              timeout=timeout)
    except (HTTPException, OSError, ValueError, UpstreamFailure):
        return False
    return True


def _remove(path):
    # On Windows, status() reading the file at that moment makes deletion fail; status() ignores stale files.
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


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
            while True:
                _waiting_hook()
                remaining = limit - (monotonic() - started)
                # Retry only when a whole poll interval fits before the limit, so a lock freed at or
                # after the limit is never taken, even with a coarse clock.
                if remaining <= POLL_SECONDS:
                    sleep(max(0.0, remaining))
                    waited = monotonic() - started
                    info = {"device": "gpu", "wait_ms": round(waited * 1000),
                            "holder": _read_json(directory / "holder.json")}
                    _record(directory, "timeout", model=model, role=role, wait_ms=info["wait_ms"],
                            holder=info["holder"])
                    raise GpuQueueTimeout(info)
                sleep(POLL_SECONDS)
                if monotonic() - started >= limit:
                    continue  # a late wake-up past the limit ends in the timeout above
                if _try_lock(lock):
                    break
            marker.close()
            marker = None
            _remove(ticket)
        wait_ms = round((monotonic() - started) * 1000)
        try:
            (directory / "holder.json").write_text(json.dumps({**me, "since": _now()}), encoding="utf-8")
            _record(directory, "acquired", model=model, role=role, wait_ms=wait_ms)
            try:
                unloaded = _unload_others(model, port, fetch)
            except UpstreamFailure as error:
                _record(directory, "unload_failure", model=model, failure=str(error))
                error.info = {"device": "gpu", "wait_ms": wait_ms}
                raise
            if unloaded:
                _record(directory, "unload", model=model, unloaded=unloaded)
            yield {"device": "gpu", "wait_ms": wait_ms, "unloaded": unloaded}
        finally:
            try:
                _remove(directory / "holder.json")
                _record(directory, "released", model=model, role=role)
            finally:
                _unlock(lock)
    finally:
        if marker:
            marker.close()
            _remove(ticket)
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
            _remove(path)
            continue
        if entry := _read_json(path):
            waiting.append(entry)
    return {"locked": locked, "holder": _read_json(directory / "holder.json") if locked else None,
            "waiting": waiting}
