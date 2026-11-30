"""Bounded process and loopback HTTP transports."""
from http.client import HTTPConnection, HTTPException
import json
import os
from queue import Empty, Queue
import subprocess
import sys
from tempfile import TemporaryFile
from threading import Thread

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
}
TASK_PAYLOAD_LIMIT = 768 * 1024
HTTP_LIMIT = 32_768


class InputError(Exception):
    pass


def adapter_env():
    keys = ("SYSTEMROOT", "WINDIR", "PATH", "HARNESS_LAYA_ROOT", "HARNESS_GATEWAY_TRACES")
    return {key: os.environ[key] for key in keys if key in os.environ}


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


def run_bounded(command, payload, timeout, limit, *, cwd=None, env=None, include_stderr=False):
    """Return bounded stdout, including the bytes received before a timeout."""
    output = bytearray()
    completed = Queue(maxsize=1)
    with TemporaryFile() as source:
        source.write(payload)
        source.seek(0)
        try:
            process = subprocess.Popen(
                command, stdin=source, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT if include_stderr else subprocess.DEVNULL,
                cwd=cwd, env=env,
            )
        except OSError:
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

        Thread(target=collect, daemon=True).start()
        try:
            reason, code = completed.get(timeout=timeout)
        except Empty:
            reason, code = "timeout", None
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        return (str(code) if reason == "exit" else reason), bytes(output)


class UpstreamFailure(Exception):
    pass


def local_json(method, port, path, payload=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        connection.request(method, path, payload, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise UpstreamFailure(f"http_{response.status}")
        data = response.read(HTTP_LIMIT + 1)
        if len(data) > HTTP_LIMIT:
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
    payload = sys.stdin.buffer.read(limit + 1)
    if len(payload) > limit:
        print('{"failure":"input_limit"}')
        return
    try:
        tags = local_json("GET", port, "/api/tags")
        models = tags.get("models")
        if not isinstance(models, list):
            raise ValueError("missing models")
        digest = ({**MODELS, **TASK_MODELS} if mode else MODELS).get(model)
        if not digest or not any(isinstance(tag, dict) and tag.get("name") == model
                                 and tag.get("digest") == digest
                                 and not tag.get("remote_model") and not tag.get("remote_host")
                                 for tag in models):
            raise UpstreamFailure("model_unapproved")
        import gateway
        body = strict_json(payload)
        if not isinstance(body, dict) or body.get("model") != model or mode not in (None, "chat", "generate"):
            raise UpstreamFailure("model_mismatch")
        role = sys.argv[4] if len(sys.argv) > 4 else "verify log outcome"
        endpoint = "/api/chat" if mode == "chat" else "/api/generate"
        with gateway.call(model, role, fixed_local=True):
            print("generate", flush=True)
            generation = local_json("POST", port, endpoint, payload)
        print(json.dumps({"generation": generation}))
    except UpstreamFailure as error:
        print(json.dumps({"failure": str(error)}))
    except TimeoutError:
        print('{"failure":"timeout"}')
    except (OSError, HTTPException):
        print('{"failure":"connection_failure"}')
    except (ValueError, RecursionError):
        print('{"failure":"invalid_output"}')


if __name__ == "__main__":
    # Share exception types with modules importing transports by its canonical name.
    sys.modules["transports"] = sys.modules[__name__]
    ollama_worker()
