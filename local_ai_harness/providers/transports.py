"""Bounded process and loopback HTTP transports."""
from http.client import HTTPConnection, HTTPException
import ctypes
from ctypes import wintypes
import json
import os
from queue import Empty, Queue
import re
import signal
import subprocess
import sys
from tempfile import TemporaryFile
from threading import Thread
from time import monotonic, sleep

from local_ai_harness.providers.observation import http_provider_error, review_observation

if os.name == "nt":
    import _winapi

MODELS = {
    "gemma3:1b": "97558784bdc9175075a72655bf360b15da17df6b3b9e5182af9f8c0c8e58ba7c",
    "qwen3.5:4b": "d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04",
}
TASK_MODELS = {
    "gemma4:latest": "dc35e8d9c6061baa6f0fa870975ab6932e2542b579b13ea0f199fa4bb7300c9c",
    "gemma4:26b-a4b-it-qat": "2dd70431afed94dd3688d790443768c1487ed086b57147ff083851116ae4c4e4",
    "bonsai-2:27b": "f3c4f42086593225d8be9bb4270658d0e05f5232fb2b5e8faa49ef74d2cc843a",
    "gemma4:12b": "6114515d63c17436a7c0417d82820ac65ad643e2806c5a3c89cb62846436ed0b",
    "ornith-1.5:9b": "e5df7dcdd8a263994df62d610317e07be0d6af23f96fcbd8543273058fce575e",
    "qwen3-embedding:0.6b": "ac6da0dfba84a81fdbfbaf330198c33cd77c4cdfc53e8bc50eb581914a15621d",
}
TASK_PAYLOAD_LIMIT = 768 * 1024
HTTP_LIMIT = 32_768
# One batch of embedding vectors; each 1,024-number vector is about 20 KB as JSON.
EMBED_LIMIT = 1024 * 1024


class InputError(Exception):
    pass


def adapter_env():
    from local_ai_harness.providers import gpu_queue
    keys = ("SYSTEMROOT", "WINDIR", "PATH", "HARNESS_LAYA_ROOT", "HARNESS_GATEWAY_TRACES", "HARNESS_GPU_WAIT_SECONDS")
    # Adapters lack the variables that locate the user's state folder, so pass the queue folder itself.
    env = {key: os.environ[key] for key in keys if key in os.environ}
    try:
        env["HARNESS_GPU_QUEUE"] = str(gpu_queue.queue_dir())
    except UpstreamFailure:
        # Pass the setting on as it is: a GPU call in the adapter reports it, a console call never reads it.
        if "HARNESS_GPU_QUEUE" in os.environ:
            env["HARNESS_GPU_QUEUE"] = os.environ["HARNESS_GPU_QUEUE"]
    return env


def approved_local_tag(tags, model, digest):
    models = tags.get("models")
    return bool(digest and isinstance(models, list) and any(
        isinstance(tag, dict) and tag.get("name") == model and tag.get("digest") == digest
        and not tag.get("remote_model") and not tag.get("remote_host") for tag in models))


def strict_json(data):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError("invalid JSON constant")

    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid_constant)


class WindowsProcessJob:
    CREATE_SUSPENDED = 0x00000004
    ACCOUNTING_INFORMATION_CLASS = 1
    PROCESS_ID_LIST_CLASS = 3
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    ERROR_INVALID_PARAMETER = 87
    ERROR_MORE_DATA = 234
    TERMINATION_GRACE = 0.5
    TERMINATION_POLL = 0.01

    class Accounting(ctypes.Structure):
        _fields_ = [("times", ctypes.c_longlong * 4), ("page_faults", wintypes.DWORD),
                    ("total_processes", wintypes.DWORD), ("active_processes", wintypes.DWORD),
                    ("terminated_processes", wintypes.DWORD)]

    def __init__(self):
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
        self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self.kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        self.kernel.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
        self.kernel.QueryInformationJobObject.argtypes = (
            wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD))
        self.kernel.IsProcessInJob.argtypes = (wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL))
        self.kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        self.handle = self.kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())

    def assign(self, process):
        if not self.kernel.AssignProcessToJobObject(self.handle, int(process._handle)):
            raise ctypes.WinError(ctypes.get_last_error())

    def resume(self, process):
        # Popen closes the primary thread handle, so resume using its process handle.
        try:
            resume_process = ctypes.WinDLL("ntdll").NtResumeProcess
        except AttributeError as error:
            raise OSError("NtResumeProcess is unavailable") from error
        resume_process.argtypes = (wintypes.HANDLE,)
        resume_process.restype = wintypes.LONG
        status = resume_process(int(process._handle))
        if status < 0:
            raise OSError(f"NtResumeProcess failed with NTSTATUS {status & 0xFFFFFFFF:#010x}")

    def process_ids(self, deadline):
        capacity = 16
        while monotonic() < deadline:
            class ProcessIds(ctypes.Structure):
                _fields_ = [("assigned", wintypes.DWORD), ("listed", wintypes.DWORD),
                            ("ids", ctypes.c_size_t * capacity)]

            processes = ProcessIds()
            if self.kernel.QueryInformationJobObject(self.handle, self.PROCESS_ID_LIST_CLASS,
                                                     ctypes.byref(processes), ctypes.sizeof(processes), None):
                return processes.ids[:processes.listed]
            if ctypes.get_last_error() != self.ERROR_MORE_DATA:
                break
            capacity = max(2 * capacity, processes.assigned)
        return None

    def close(self, *, cancel):
        members = []
        try:
            if not cancel:
                return True
            deadline = monotonic() + self.TERMINATION_GRACE
            # Capture handles before termination makes members disappear from the job's PID list.
            process_ids = self.process_ids(deadline)
            captured = process_ids is not None
            for pid in process_ids or ():
                if monotonic() >= deadline:
                    captured = False
                    break
                try:
                    member = _winapi.OpenProcess(_winapi.SYNCHRONIZE | self.PROCESS_QUERY_LIMITED_INFORMATION,
                                                 False, pid)
                except OSError as error:
                    if error.winerror != self.ERROR_INVALID_PARAMETER:  # already exited
                        captured = False
                    continue
                belongs = wintypes.BOOL()
                if not self.kernel.IsProcessInJob(member, self.handle, ctypes.byref(belongs)):
                    captured = False
                if belongs.value:
                    members.append(member)
                else:
                    self.kernel.CloseHandle(member)
            if not self.kernel.TerminateJobObject(self.handle, 1):
                return False
            # Accounting can reach zero before a terminating child releases its working directory.
            for member in members:
                remaining_ms = max(0, int((deadline - monotonic()) * 1000))
                if _winapi.WaitForSingleObject(member, remaining_ms) != _winapi.WAIT_OBJECT_0:
                    return False
            counts = self.Accounting()
            while self.kernel.QueryInformationJobObject(
                    self.handle, self.ACCOUNTING_INFORMATION_CLASS, ctypes.byref(counts), ctypes.sizeof(counts), None):
                if not counts.active_processes:
                    return captured
                if monotonic() >= deadline:
                    break
                sleep(self.TERMINATION_POLL)
            return False
        except OSError:
            return False
        finally:
            for member in members:
                self.kernel.CloseHandle(member)
            self.kernel.CloseHandle(self.handle)


def run_bounded(command, payload, timeout, limit, *, cwd=None, env=None, include_stderr=False, kill_tree=False):
    """Return bounded stdout, including the bytes received before a timeout."""
    if timeout <= 0:
        return "timeout", b""
    output = bytearray()
    completed = Queue(maxsize=1)
    with TemporaryFile() as source:
        source.write(payload)
        source.seek(0)
        try:
            job = WindowsProcessJob() if kill_tree and os.name == "nt" else None
        except OSError:
            return "process_isolation_failure", b""
        try:
            process = subprocess.Popen(
                command, stdin=source, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT if include_stderr else subprocess.DEVNULL,
                cwd=cwd, env=env, start_new_session=kill_tree and os.name != "nt",
                creationflags=WindowsProcessJob.CREATE_SUSPENDED if job else 0,
            )
        except OSError:
            if job:
                job.close(cancel=False)
            return "launch_failure", b""

        def collect():
            try:
                with process.stdout as stream:
                    while len(output) <= limit:
                        chunk = stream.read1(min(4096, limit + 1 - len(output)))
                        if not chunk:
                            completed.put(("exit", process.wait()))
                            return
                        output.extend(chunk)
                    completed.put(("output_limit", None))
            except OSError:
                completed.put(("read_failure", None))

        reason, code = "interrupted", None
        try:
            if job:
                try:
                    # Descendants created before assignment would escape the job.
                    job.assign(process)
                    job.resume(process)
                except OSError:
                    return "process_isolation_failure", b""
            Thread(target=collect, daemon=True).start()
            reason, code = completed.get(timeout=timeout)
        except Empty:
            reason, code = "timeout", None
        finally:
            if job:
                if not job.close(cancel=reason != "exit"):
                    reason = "process_cleanup_failure"
            elif kill_tree and os.name != "nt" and reason != "exit":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if process.poll() is None:
                process.kill()
            process.wait()
        return (str(code) if reason == "exit" else reason), bytes(output)


class UpstreamFailure(Exception):
    def __init__(self, reason, *, provider_error=None):
        super().__init__(reason)
        self.provider_error = provider_error


def local_json(method, port, path, payload=None, *, timeout=60, limit=HTTP_LIMIT):
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request(method, path, payload, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            # Ollama refuses a prompt longer than num_ctx when truncate and shift are off, and on runners that
            # cannot shift context. 0.40.22 says "...exceeds the available context size..." or "...longer than
            # the context length...".
            if response.status == 400 and re.search(rb"context (?:length|size)", response.read(4096)):
                raise UpstreamFailure("context_overflow")
            raise UpstreamFailure(f"http_{response.status}", provider_error=http_provider_error(
                response.status, dict(response.getheaders())))
        data = response.read(limit + 1)
        if len(data) > limit:
            raise UpstreamFailure("output_limit")
        value = strict_json(data)
        if not isinstance(value, dict):
            raise ValueError("expected object")
        return value
    finally:
        connection.close()


def ollama_worker():
    # Parent enforces a wall clock deadline even if the server trickles bytes.
    port = int(sys.argv[1])
    model = sys.argv[2]
    mode = sys.argv[3] if len(sys.argv) > 3 else None
    limit = TASK_PAYLOAD_LIMIT if mode else 4096
    queue = None  # the slot's record, once this process holds it
    payload = sys.stdin.buffer.read(limit + 1)
    if len(payload) > limit:
        print('{"failure":"input_limit"}')
        return
    try:
        tags = local_json("GET", port, "/api/tags")
        if not isinstance(tags.get("models"), list):
            raise ValueError("missing models")
        digest = ({**MODELS, **TASK_MODELS} if mode else MODELS).get(model)
        if not approved_local_tag(tags, model, digest):
            raise UpstreamFailure("model_unapproved")
        from local_ai_harness.providers import gateway
        body = strict_json(payload)
        if not isinstance(body, dict) or body.get("model") != model or mode not in (None, "chat", "generate", "embed"):
            raise UpstreamFailure("model_mismatch")
        from local_ai_harness.providers import gpu_queue
        options = body.get("options")
        if (body.get("keep_alive") != gpu_queue.KEEP_ALIVE
                or gpu_queue.placement(model)["device"] == "cpu"
                and not (isinstance(options, dict) and options.get("num_gpu") == 0)):
            raise UpstreamFailure("placement_mismatch")
        role = sys.argv[4] if len(sys.argv) > 4 else "verify log outcome"
        endpoint = {"chat": "/api/chat", "embed": "/api/embed"}.get(mode, "/api/generate")
        limit = EMBED_LIMIT if mode == "embed" else HTTP_LIMIT
        context_ids = endpoint == "/api/generate"
        num_ctx = options.get("num_ctx") if isinstance(options, dict) else None
        if context_ids:
            # /api/generate returns every prompt token ID as `context`, and only raw mode, which drops the
            # prompt template, turns it off. Allow 8 bytes a token of num_ctx for it, then drop it.
            limit += 8 * num_ctx if type(num_ctx) is int and num_ctx > 0 else 0
        from local_ai_harness.providers import memory_watch
        model_bytes = next((tag.get("size") for tag in tags["models"]
                            if isinstance(tag, dict) and tag.get("name") == model), None)
        # This process sends the request, so it holds the GPU slot for as long as the request can run.
        with gpu_queue.slot(model, port, role=role) as queue:
            with gateway.call(model, role, policy="fixed_local"):
                print("generate", flush=True)
                # Ollama lists a loading model in /api/ps only after the load, so read the system counters.
                with memory_watch.watch(model, port, num_ctx=num_ctx, model_bytes=model_bytes) as queue["memory"]:
                    generation = local_json("POST", port, endpoint, payload, limit=limit)
                if context_ids:
                    generation.pop("context", None)
                    # Measured as Ollama sends it: compact, non-ASCII unescaped.
                    if len(json.dumps(generation, ensure_ascii=False, separators=(",", ":")).encode()) > HTTP_LIMIT:
                        raise UpstreamFailure("output_limit")
        print(json.dumps({"generation": generation, "gpu_queue": queue}))
    except UpstreamFailure as error:
        reply = {"failure": str(error)}
        if getattr(error, "info", None):
            reply["gpu_queue"] = error.info
        if error.provider_error:
            observation = review_observation({"model": model, "model_source": "requested"})
            observation["errors"].append(error.provider_error)
            reply["provider_observation"] = observation
        _fail(reply, queue)
    except TimeoutError:
        _fail({"failure": "timeout"}, queue)
    except (OSError, HTTPException):
        _fail({"failure": "connection_failure"}, queue)
    except (ValueError, RecursionError):
        _fail({"failure": "invalid_output"}, queue)


def _fail(reply, queue):
    # A call that failed after taking the slot still reports the slot and the memory it saw.
    if queue is not None and "gpu_queue" not in reply:
        reply["gpu_queue"] = queue
    print(json.dumps(reply))


if __name__ == "__main__":
    # Share exception types with modules importing transports by its canonical name.
    sys.modules[__spec__.name] = sys.modules[__name__]
    ollama_worker()
