"""Measure system memory around one Ollama call; never change or stop the call.

Ollama lists a model in /api/ps only once it has loaded, so watching /api/ps misses the load itself.
This module reads the system counters instead, before the call, every INTERVAL seconds while it runs,
and after it, and returns one record per call. It sends Ollama no request of its own. After the reply it waits
only for a reading already under way (at most INTERVAL + 1 seconds) and takes one more reading.

- before: free physical RAM (`avail_phys`), commit room left before the commit limit (`avail_commit`,
  GlobalMemoryStatusEx ullAvailPageFile), and the page file in use and allocated (`pagefile_used`,
  `pagefile_size`; a system-managed page file grows its allocation under pressure).
- estimate: `need_bytes` = model file size (/api/tags `size`) + KV cache for num_ctx; `shortfall_bytes` =
  need - free RAM before, at least 0. The need counts the whole model as host memory, an upper bound,
  because Ollama decides how much goes to VRAM only while it loads.
- during: the lowest free RAM and commit room and the largest page file use and size, from readings taken
  every INTERVAL seconds while the request runs (none for a request shorter than INTERVAL).
- after: the RAM the call took (`used_phys` = free RAM before - lowest free RAM during) and
  `need_minus_used` = need - used_phys.

The KV cache (KV_LAYOUT) counts 2 bytes (f16) for each key and value number of each KV head of each layer for
every token of num_ctx, and only `sliding_window` tokens on a sliding-window layer. For gemma4:26b-a4b-it-qat this
gives 378 MB at num_ctx 8192 and 546 MB at 16384; Ollama's log showed 460 MB and 620 MB, so the estimate
runs about 80 MB low, the size of its compute buffers.

Only Windows is measured; elsewhere the record says it was skipped. A failed reading marks the record
failed and leaves the call as it was.
"""
from contextlib import contextmanager
import ctypes
import os
from threading import Event, Thread

WINDOWS = os.name == "nt"
INTERVAL = 0.5
# Room a consumer of the worker's reply allows for the record on top of the Ollama reply.
RECORD_LIMIT = 2048
MAX_BYTES = 2 ** 53  # a larger /api/tags size is not a file size; it also keeps the record short
# Model -> (bytes a token on full-attention layers, bytes a token on sliding-window layers, window tokens),
# from /api/show model_info: per layer, 2 bytes x KV heads x (key + value length). gemma4:26b has 5 full
# layers of 2 heads x (512 + 512) and 25 sliding layers of 8 heads x (256 + 256) with a 1,024-token window;
# gemma4:12b has 8 full layers of 1 head and 40 sliding layers of 8 heads. Other models are left out: hybrid
# (qwen35) and shared-KV layouts need rules of their own, so their estimate counts the model file alone.
KV_LAYOUT = {
    "gemma4:26b-a4b-it-qat": (20_480, 204_800, 1024),
    "gemma4:12b": (16_384, 327_680, 1024),
}
SYSTEM_PAGEFILE_INFORMATION = 18
STATUS_INFO_LENGTH_MISMATCH = 0xC0000004


class _Status(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total_phys", ctypes.c_ulonglong),
                ("avail_phys", ctypes.c_ulonglong), ("total_page_file", ctypes.c_ulonglong),
                ("avail_page_file", ctypes.c_ulonglong), ("total_virtual", ctypes.c_ulonglong),
                ("avail_virtual", ctypes.c_ulonglong), ("avail_extended_virtual", ctypes.c_ulonglong)]


class _PageFile(ctypes.Structure):
    # SYSTEM_PAGEFILE_INFORMATION; sizes are in pages.
    _fields_ = [("next", ctypes.c_ulong), ("total", ctypes.c_ulong), ("in_use", ctypes.c_ulong),
                ("peak", ctypes.c_ulong), ("name_length", ctypes.c_ushort), ("name_max", ctypes.c_ushort),
                ("name", ctypes.c_void_p)]


def _pagefile():
    """Return (bytes in use, bytes allocated) summed over every page file."""
    size = 4096
    while True:
        buffer = ctypes.create_string_buffer(size)
        status = ctypes.windll.ntdll.NtQuerySystemInformation(
            SYSTEM_PAGEFILE_INFORMATION, buffer, size, None) & 0xFFFFFFFF
        if status == STATUS_INFO_LENGTH_MISMATCH and size < 1 << 20:
            size *= 2
            continue
        if status:
            raise OSError(f"NtQuerySystemInformation failed with NTSTATUS {status:#010x}")
        break
    page = _page_size()
    used = allocated = offset = 0
    while True:
        entry = _PageFile.from_buffer(buffer, offset)
        used += entry.in_use * page
        allocated += entry.total * page
        if not entry.next:
            return used, allocated
        offset += entry.next


def _page_size():
    class Info(ctypes.Structure):
        _fields_ = [("arch", ctypes.c_ushort), ("reserved", ctypes.c_ushort), ("page_size", ctypes.c_ulong),
                    ("min_address", ctypes.c_void_p), ("max_address", ctypes.c_void_p),
                    ("mask", ctypes.c_size_t), ("processors", ctypes.c_ulong), ("type", ctypes.c_ulong),
                    ("granularity", ctypes.c_ulong), ("level", ctypes.c_ushort), ("revision", ctypes.c_ushort)]

    info = Info()
    ctypes.windll.kernel32.GetSystemInfo(ctypes.byref(info))
    return info.page_size


def read():
    """Return the system memory counters in bytes (Windows only)."""
    status = _Status()
    status.length = ctypes.sizeof(_Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    used, allocated = _pagefile()
    return {"total_phys": status.total_phys, "avail_phys": status.avail_phys,
            "commit_limit": status.total_page_file, "avail_commit": status.avail_page_file,
            "pagefile_used": used, "pagefile_size": allocated}


def kv_bytes(model, num_ctx):
    """KV cache bytes for num_ctx, or None for a model whose layer layout is not in KV_LAYOUT."""
    layout = KV_LAYOUT.get(model)
    if layout is None:
        return None
    full, sliding, window = layout
    return full * num_ctx + sliding * min(num_ctx, window)


@contextmanager
def watch(model, *, num_ctx=None, model_bytes=None):
    """Yield a dict that holds the memory record of the call run inside the block once it ends."""
    record = {}
    if not WINDOWS:
        record.update(status="skipped", reason="not_windows")
        yield record
        return
    stop, during, stage = None, {"samples": 0}, ["before"]
    keys = (("min_avail_phys", "avail_phys", min), ("min_avail_commit", "avail_commit", min),
            ("max_pagefile_used", "pagefile_used", max), ("max_pagefile_size", "pagefile_size", max))

    def fail(error, at):
        record.clear()
        record.update(status="failed", stage=at, error=type(error).__name__)

    def sampler():
        try:
            while not stop.wait(INTERVAL) and not stop.is_set():
                reading = read()
                if stop.is_set():  # the request ended while this reading ran
                    return
                during["samples"] += 1
                for key, source, pick in keys:
                    during[key] = pick(during.get(key, reading[source]), reading[source])
        except Exception as error:  # a reading must never reach the call
            if not stop.is_set():  # one that ended after the request does not count either way
                during["error"] = error

    thread = None
    try:
        stop = Event()
        before = read()
        model_bytes = model_bytes if type(model_bytes) is int and 0 <= model_bytes < MAX_BYTES else None
        kv = kv_bytes(model, num_ctx) if type(num_ctx) is int and num_ctx > 0 else None
        need = None if model_bytes is None else model_bytes + (kv or 0)
        record.update(status="measured", interval_s=INTERVAL, before=before, estimate={
            "model_bytes": model_bytes, "num_ctx": num_ctx if type(num_ctx) is int else None, "kv_bytes": kv,
            "need_bytes": need, "shortfall_bytes": None if need is None else max(0, need - before["avail_phys"])})
        stage[0] = "during"
        thread = Thread(target=sampler, daemon=True)
        thread.start()
    except Exception as error:
        fail(error, stage[0])
        thread = None
    try:
        yield record
    finally:
        if thread is not None:
            try:
                stop.set()
                thread.join(INTERVAL + 1)  # a reading that hangs must not hold the reply
                if thread.is_alive():
                    raise TimeoutError("reading did not finish")
                if "error" in during:
                    fail(during["error"], "during")
                else:
                    stage[0] = "after"
                    now = read()
                    for key, _, _ in keys:
                        during.setdefault(key, None)
                    record["during"] = dict(during)
                    lowest = during["min_avail_phys"]
                    used = None if lowest is None else before["avail_phys"] - lowest
                    need = record["estimate"]["need_bytes"]
                    record["after"] = {"avail_phys": now["avail_phys"], "avail_commit": now["avail_commit"],
                                       "pagefile_used": now["pagefile_used"], "pagefile_size": now["pagefile_size"],
                                       "used_phys": used,
                                       "need_minus_used": None if need is None or used is None else need - used}
            except Exception as error:
                fail(error, stage[0])
