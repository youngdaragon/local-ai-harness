"""Semantic index and search over a folder's text files, for nightly batch indexing.

Files are split into chunks of at most CHUNK_CHARS characters at line ends and embedded on the CPU with
qwen3-embedding:0.6b, so indexing never takes the GPU from another task. Only files whose content changed
are embedded again. Secrets (.env files, keys) and the harness's run records (.runs/) are never read.
The index lives in `<records>/index/` and holds each chunk's text, place and vector.
"""
from array import array
import base64
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from time import monotonic

from local_ai_harness.paths import ROOT, module_command
from local_ai_harness.providers import gpu_queue
from local_ai_harness.providers.transports import EMBED_LIMIT, UpstreamFailure, run_bounded, strict_json
from local_ai_harness.results import RunResult

MODEL = "qwen3-embedding:0.6b"
PORT = 11434
CHUNK_CHARS = 1200
# A 1,200-character chunk is at most 1,200 tokens; the query instruction adds a few dozen.
CONTEXT = 2048
BATCH = 16
TOP_K = 5
FILE_LIMIT = 256 * 1024
CALL_TIMEOUT = 120
QUERY_PREFIX = "Instruct: Given a question, retrieve the passages of the repository that answer it\nQuery: "
SKIP_DIRS = {".git", ".runs", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache"}
SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx")
SECRET_NAMES = {"id_rsa", "id_ed25519", "id_ecdsa", "credentials.json"}


def _skipped(path):
    name = path.name.lower()
    return name == ".env" or name.startswith(".env.") or name in SECRET_NAMES or name.endswith(SECRET_SUFFIXES)


def _files(root):
    """Yield (relative path, text) for every UTF-8 file the index may read."""
    for directory, folders, names in os.walk(root):
        folders[:] = sorted(folder for folder in folders if folder not in SKIP_DIRS)
        for name in sorted(names):
            path = Path(directory) / name
            if _skipped(path) or path.is_symlink():
                continue
            try:
                if path.stat().st_size > FILE_LIMIT:
                    continue
                text = path.read_bytes().decode("utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if "\x00" not in text and text.strip():
                yield path.relative_to(root).as_posix(), text


def chunks(text):
    """Yield (first line, last line, text) pieces of at most CHUNK_CHARS characters, split at line ends."""
    current, start, number = "", 1, 0
    for number, line in enumerate(text.splitlines(keepends=True), 1):
        while len(line) > CHUNK_CHARS:
            if current:
                yield start, number - 1, current
                current = ""
            yield number, number, line[:CHUNK_CHARS]
            line = line[CHUNK_CHARS:]
        if current and len(current) + len(line) > CHUNK_CHARS:
            yield start, number - 1, current
            current = ""
        if not current:
            start = number
        current += line
    if current.strip():
        yield start, number, current


def embed(texts, *, port=None, timeout=CALL_TIMEOUT):
    """Return (vectors, failure) for `texts` from the pinned embedding model on the CPU."""
    port = PORT if port is None else port
    body = gpu_queue.place(MODEL, {"model": MODEL, "input": list(texts), "truncate": False,
                                   "options": {"num_ctx": CONTEXT}})
    wait_seconds, env = gpu_queue.worker_wait(MODEL)
    try:
        exit_reason, data = run_bounded(
            module_command("local_ai_harness.providers.transports", str(port), MODEL, "embed", "index text"),
            json.dumps(body, ensure_ascii=False).encode(), timeout + wait_seconds, EMBED_LIMIT + 4096, env=env)
    except UpstreamFailure as error:
        return None, str(error)
    if exit_reason != "0":
        return None, exit_reason
    try:
        attempted = data.startswith((b"generate\n", b"generate\r\n"))
        reply = strict_json(data.split(b"\n", 1)[1] if attempted else data)
        if isinstance(reply.get("failure"), str):
            return None, reply["failure"]
        vectors = reply["generation"]["embeddings"]
        if (reply["generation"].get("model") != MODEL or not isinstance(vectors, list) or len(vectors) != len(texts)
                or not all(isinstance(v, list) and v and all(type(x) in (int, float) for x in v) for v in vectors)):
            return None, "invalid_output"
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None, "invalid_output"
    return vectors, None


def _pack(vector):
    return base64.b64encode(array("f", vector).tobytes()).decode()


def _unpack(text):
    values = array("f")
    values.frombytes(base64.b64decode(text))
    return values


def _index_path(root, records):
    key = sha256(str(Path(root).resolve()).lower().encode()).hexdigest()[:16]
    return Path(records) / "index" / f"{key}.json"


def _load(path):
    try:
        index = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return index if isinstance(index, dict) and index.get("model") == MODEL else None


def build(root, *, records=ROOT / ".runs"):
    """Index `root`, embedding only files whose content changed since the last run."""
    started = monotonic()
    root = Path(root)
    if not root.is_dir():
        return RunResult(1, {"error": "invalid_root"})
    path = _index_path(root, records)
    previous = (_load(path) or {}).get("files", {})
    files, indexed, calls = {}, [], 0
    for name, text in _files(root):
        digest = sha256(text.encode()).hexdigest()
        if previous.get(name, {}).get("sha256") == digest:
            files[name] = previous[name]
            continue
        pieces = list(chunks(text))
        vectors = []
        for offset in range(0, len(pieces), BATCH):
            batch, failure = embed([piece[2] for piece in pieces[offset:offset + BATCH]])
            calls += 1
            if failure:
                # The previous index stays as it was; a later run retries.
                return RunResult(1, {"failure": failure, "file": name, "model_calls": calls,
                                     "elapsed_ms": round((monotonic() - started) * 1000)})
            vectors += batch
        files[name] = {"sha256": digest, "chunks": [
            {"start_line": first, "end_line": last, "text": piece, "vector": _pack(vector)}
            for (first, last, piece), vector in zip(pieces, vectors)]}
        indexed.append(name)
    removed = sorted(set(previous) - set(files))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"model": MODEL, "root": str(root.resolve()), "files": files}), encoding="utf-8")
    os.replace(temporary, path)
    return RunResult(0, {"indexed": indexed, "removed": removed, "files": len(files),
                         "chunks": sum(len(entry["chunks"]) for entry in files.values()), "model_calls": calls,
                         "elapsed_ms": round((monotonic() - started) * 1000)})


def _cosine(left, right):
    dot = sum(a * b for a, b in zip(left, right))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norm if norm else 0.0


def search(root, query, *, records=ROOT / ".runs", top=TOP_K):
    """Return the `top` chunks closest to `query`, with their file and line range."""
    started = monotonic()
    index = _load(_index_path(root, records))
    if index is None:
        return RunResult(1, {"error": "index_missing"})
    if not isinstance(query, str) or not query.strip():
        return RunResult(1, {"error": "invalid_query"})
    vectors, failure = embed([QUERY_PREFIX + query])
    if failure:
        return RunResult(1, {"failure": failure, "model_calls": 1})
    scored = [(_cosine(vectors[0], _unpack(chunk["vector"])), name, chunk)
              for name, entry in index["files"].items() for chunk in entry["chunks"]]
    scored.sort(key=lambda item: -item[0])
    return RunResult(0, {"results": [{"path": name, "start_line": chunk["start_line"], "end_line": chunk["end_line"],
                                      "score": round(score, 4), "text": chunk["text"]}
                                     for score, name, chunk in scored[:top]],
                         "model_calls": 1, "elapsed_ms": round((monotonic() - started) * 1000)})
