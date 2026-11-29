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
HTTP_LIMIT = 32_768


class InputError(Exception):
    pass


def adapter_env():
    return {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "PATH") if key in os.environ}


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
    payload = sys.stdin.buffer.read(4097)
    if len(payload) > 4096:
        print('{"failure":"input_limit"}')
        return
    try:
        tags = local_json("GET", port, "/api/tags")
        models = tags.get("models")
        if not isinstance(models, list):
            raise ValueError("missing models")
        if not any(isinstance(tag, dict) and tag.get("name") == model
                   and tag.get("digest") == MODELS[model] for tag in models):
            raise UpstreamFailure("model_unapproved")
        print("generate", flush=True)
        print(json.dumps({"generation": local_json("POST", port, "/api/generate", payload)}))
    except UpstreamFailure as error:
        print(json.dumps({"failure": str(error)}))
    except TimeoutError:
        print('{"failure":"timeout"}')
    except (OSError, HTTPException):
        print('{"failure":"connection_failure"}')
    except (ValueError, RecursionError):
        print('{"failure":"invalid_output"}')


if __name__ == "__main__":
    ollama_worker()
