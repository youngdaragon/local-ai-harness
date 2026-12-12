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
import re
import tempfile
from time import monotonic

from local_ai_harness.paths import ROOT, module_command
from local_ai_harness.providers import context, gpu_queue
from local_ai_harness.providers.transports import EMBED_LIMIT, UpstreamFailure, run_bounded, strict_json
from local_ai_harness.results import RunResult
from local_ai_harness.tool_gate import _inside

MODEL = "qwen3-embedding:0.6b"
PORT = 11434
CHUNK_CHARS = 1200
# A 1,200-character chunk is at most 1,200 tokens; the query instruction adds a few dozen.
CONTEXT = 2048
BATCH = 16
TOP_K = 5
FILE_LIMIT = 256 * 1024
CALL_TIMEOUT = 120
# Vectors are stored as float32; a larger value (or NaN, which fails every comparison) would not survive.
FLOAT32_MAX = 3.4028234663852886e38
# Naming source code keeps Korean questions from drifting to Korean documents (top 5: 35% -> 45% on 40 queries).
QUERY_PREFIX = ("Instruct: Given a question in Korean, retrieve the source code or document passage of the repository "
                "that implements or answers it\nQuery: ")
SKIP_DIRS = {".git", ".runs", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache"}
SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx")
SECRET_NAMES = {"id_rsa", "id_dsa", "id_ed25519", "id_ecdsa", "credentials.json"}
_LINE = re.compile(r"[^\n]*\n|[^\n]+")


def _name(part):
    # Windows ignores trailing dots and spaces and letter case, so ".ENV." names the same file as ".env".
    return part.rstrip(". ").casefold()


def _skipped(name):
    name = _name(name)
    secret_env = (name.endswith(".env") or ".env." in name) and not name.endswith(".env.example")
    return name in SKIP_DIRS or secret_env or name in SECRET_NAMES or name.endswith(SECRET_SUFFIXES)


class _WalkFailed(Exception):
    pass


def _raise(error):
    raise _WalkFailed from error


def _scan(root, records):
    """Yield (relative path, text or None, reason or None) for the files under `root` the index may read.

    A folder or file is left out when its real path leaves `root` (junctions, links), falls in `records`,
    or passes through a skipped or secret name. A folder that cannot be listed raises _WalkFailed at once.
    """
    base, kept_out = os.path.realpath(root), os.path.realpath(records)

    def allowed(path):
        # strict: a path whose real place cannot be found raises OSError instead of passing unresolved.
        real = os.path.realpath(path, strict=True)
        inside = _inside(base, real)
        return (inside is not None and _inside(kept_out, real) is None
                and not any(_skipped(part) for part in Path(inside).parts))

    for directory, folders, names in os.walk(root, onerror=_raise):
        try:
            folders[:] = sorted(folder for folder in folders
                                if not _skipped(folder) and allowed(os.path.join(directory, folder)))
        except OSError as error:
            raise _WalkFailed from error
        for name in sorted(names):
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if _skipped(name):
                continue
            try:
                if path.is_symlink() or not allowed(path):
                    continue
                if path.stat().st_size > FILE_LIMIT:
                    yield relative, None, "too_large"
                    continue
                data = path.read_bytes()
            except OSError:
                yield relative, None, "unreadable"
                continue
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                yield relative, None, "not_utf8"
                continue
            if "\x00" in text:
                yield relative, None, "binary"
            elif text.strip():
                yield relative, text, None


def chunks(text):
    """Yield (first line, last line, text) pieces of at most CHUNK_CHARS characters, split at line ends."""
    current, start, number = "", 1, 0
    for number, match in enumerate(_LINE.finditer(text), 1):
        line = match.group(0)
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
    """Return (vectors, failure) for `texts` from the pinned embedding model on the CPU.

    num_ctx is CONTEXT unless the longest text needs more.
    """
    port = PORT if port is None else port
    texts = list(texts)
    deadline = monotonic() + timeout

    def call(size):
        remaining = deadline - monotonic()
        return (None, "timeout") if remaining <= 0 else _embed_once(texts, port, remaining, size)

    vectors, failure, _ = context.run(MODEL, CONTEXT, max(texts, key=len, default=""), 0, port=port,
                                      role="index text", call=call)
    return vectors, failure


def _embed_once(texts, port, timeout, size):
    body = gpu_queue.place(MODEL, {"model": MODEL, "input": texts, "truncate": False,
                                   "options": {"num_ctx": size}})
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
                or not all(isinstance(v, list) and v and len(v) == len(vectors[0])
                           and all(type(x) in (int, float) and abs(x) <= FLOAT32_MAX for x in v) for v in vectors)):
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
    # realpath spells an existing folder as stored, so letter case alone never merges two roots.
    key = sha256(os.path.realpath(root).encode()).hexdigest()[:16]
    return Path(records) / "index" / f"{key}.json"


def _load(root, records):
    try:
        index = json.loads(_index_path(root, records).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (not isinstance(index, dict) or index.get("model") != MODEL or index.get("root") != os.path.realpath(root)
            or not isinstance(index.get("files"), dict)):
        return None
    # An empty folder has no vectors yet; any other index must say their size.
    if type(index.get("dimension")) is not int and (index.get("dimension") is not None or index["files"]):
        return None
    return index


def _write(path, index):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump(index, file)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def build(root, *, records=ROOT / ".runs"):
    """Index `root`, embedding only files whose content changed since the last run."""
    started = monotonic()
    root = Path(root)
    parts = root.absolute().parts + root.resolve().parts
    if not root.is_dir() or any(_name(part) in {".git", ".runs"} for part in parts):
        return RunResult(1, {"error": "invalid_root"})

    def failed(failure, **more):
        # The previous index stays as it was; a later run retries.
        return RunResult(1, {"failure": failure, **more, "model_calls": calls,
                             "elapsed_ms": round((monotonic() - started) * 1000)})

    calls = 0
    index = _load(root, records) or {}
    previous, dimension = index.get("files", {}), index.get("dimension")
    files, indexed, skipped, pending = {}, [], {}, []

    def flush(size):
        """Embed `size` pending pieces in one call; pieces of several small files share a call."""
        nonlocal calls, dimension
        batch, pending[:] = pending[:size], pending[size:]
        vectors, failure = embed([piece for _, _, _, piece in batch])
        calls += 1
        if not failure and dimension is not None and len(vectors[0]) != dimension:
            failure = "dimension_mismatch"
        if failure:
            return failed(failure, files=sorted({name for name, _, _, _ in batch}))
        dimension = len(vectors[0])
        for (name, first, last, piece), vector in zip(batch, vectors):
            files[name]["chunks"].append(
                {"start_line": first, "end_line": last, "text": piece, "vector": _pack(vector)})
        return None

    try:
        for name, text, reason in _scan(root, records):
            if reason:
                skipped[name] = reason
                if reason == "unreadable" and name in previous:
                    files[name] = previous[name]
                continue
            digest = sha256(text.encode()).hexdigest()
            if previous.get(name, {}).get("sha256") == digest:
                files[name] = previous[name]
                continue
            files[name] = {"sha256": digest, "chunks": []}
            pending += [(name, first, last, piece) for first, last, piece in chunks(text)]
            indexed.append(name)
            while len(pending) >= BATCH:
                if stopped := flush(BATCH):
                    return stopped
    except _WalkFailed:
        return failed("walk_failed")
    if pending and (stopped := flush(len(pending))):
        return stopped
    removed = sorted(set(previous) - set(files))
    _write(_index_path(root, records),
           {"model": MODEL, "root": os.path.realpath(root), "dimension": dimension, "files": files})
    return RunResult(0, {"indexed": indexed, "removed": removed, "skipped": skipped, "files": len(files),
                         "chunks": sum(len(entry["chunks"]) for entry in files.values()), "model_calls": calls,
                         "elapsed_ms": round((monotonic() - started) * 1000)})


def _cosine(left, right):
    dot = sum(a * b for a, b in zip(left, right))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norm if norm else 0.0


def search(root, query, *, records=ROOT / ".runs", top=TOP_K):
    """Return the `top` chunks closest to `query`, with their file and line range."""
    started = monotonic()
    index = _load(root, records)
    if index is None:
        return RunResult(1, {"error": "index_missing"})
    if not isinstance(query, str) or not query.strip():
        return RunResult(1, {"error": "invalid_query"})
    vectors, failure = embed([QUERY_PREFIX + query])
    if failure:
        return RunResult(1, {"failure": failure, "model_calls": 1})
    if index["files"] and len(vectors[0]) != index["dimension"]:
        return RunResult(1, {"failure": "dimension_mismatch", "model_calls": 1})
    scored = []
    try:
        for name, entry in index["files"].items():
            for chunk in entry["chunks"]:
                # One vector is decoded at a time, so a large index does not sit in memory twice.
                vector = _unpack(chunk["vector"])
                if len(vector) != index["dimension"]:
                    return RunResult(1, {"failure": "invalid_index", "model_calls": 1})
                scored.append((_cosine(vectors[0], vector), name, chunk))
    except (ValueError, KeyError, TypeError, AttributeError):
        return RunResult(1, {"failure": "invalid_index", "model_calls": 1})
    scored.sort(key=lambda item: -item[0])
    return RunResult(0, {"results": [{"path": name, "start_line": chunk["start_line"], "end_line": chunk["end_line"],
                                      "score": round(score, 4), "text": chunk["text"]}
                                     for score, name, chunk in scored[:top]],
                         "model_calls": 1, "elapsed_ms": round((monotonic() - started) * 1000)})
