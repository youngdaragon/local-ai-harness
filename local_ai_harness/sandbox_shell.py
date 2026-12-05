"""Run a POSIX shell and its children under a Linux file allowlist."""
import ctypes
import errno
import os
from pathlib import Path
import platform
import stat
import sys

_UNSHARE = "/usr/bin/unshare"
_PYTHON = "/usr/bin/python3"
_SHELL = "/bin/dash"
_READY = b"landlock-ready\n"
_BAD_INPUT = b"landlock-invalid-input\n"
_BAD_FILESYSTEM = b"landlock-unsupported-filesystem\n"
_EXECUTE, _READ_FILE = 1 << 0, 1 << 2
_RUNTIME = {
    _SHELL: _READ_FILE | _EXECUTE,
    "/usr/bin/cat": _READ_FILE | _EXECUTE,
    "/lib64/ld-linux-x86-64.so.2": _READ_FILE | _EXECUTE,
    "/lib/x86_64-linux-gnu/libc.so.6": _READ_FILE,
}


class _PathRule(ctypes.Structure):
    _pack_ = 1  # struct landlock_path_beneath_attr is packed in the Linux ABI.
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class _UnsupportedFilesystem(Exception):
    pass


def _check_filesystem(libc, fd):
    # Linux x86_64 struct statfs starts with a long f_type. Reserve space for the rest.
    stats = (ctypes.c_long * 32)()
    if libc.fstatfs(fd, ctypes.byref(stats)) != 0:
        raise OSError("could not identify input filesystem")
    if stats[0] not in (0xEF53, 0x01021994):  # ext family, tmpfs
        raise _UnsupportedFilesystem


def _enforce(runtime, inputs):
    libc = ctypes.CDLL(None, use_errno=True)
    seccomp = ctypes.CDLL("libseccomp.so.2")
    libc.syscall.restype = ctypes.c_long
    create_ruleset, add_rule, restrict_self = 444, 445, 446  # Linux x86_64
    abi = libc.syscall(create_ruleset, None, 0, 1)  # LANDLOCK_CREATE_RULESET_VERSION
    if abi < 3:
        raise OSError("Landlock ABI 3 is required")
    # Handle every ABI 3 filesystem access, including REFER and TRUNCATE.
    accesses = ctypes.c_uint64((1 << 15) - 1)
    ruleset = libc.syscall(create_ruleset, ctypes.byref(accesses), ctypes.sizeof(accesses), 0)
    if ruleset < 0:
        raise OSError("could not create Landlock ruleset")
    try:
        for path, rights in (*runtime.items(), *((path, _READ_FILE) for path in inputs)):
            fd = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or (path in inputs and info.st_nlink != 1):
                    raise ValueError("invalid file")
                if path in inputs:
                    _check_filesystem(libc, fd)
                rule = _PathRule(rights, fd)
                if libc.syscall(add_rule, ruleset, 1, ctypes.byref(rule), 0) != 0:
                    raise OSError("could not apply Landlock file rule")
            finally:
                os.close(fd)
        if libc.prctl(38, 1, 0, 0, 0) != 0 or libc.syscall(restrict_self, ruleset, 0) != 0:
            raise OSError("could not enter Landlock ruleset")
    finally:
        os.close(ruleset)

    _apply_seccomp(seccomp)


def _apply_seccomp(seccomp):
    # Keep host brokers and asynchronous syscall submission outside the sandbox.
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_rule_add.argtypes = (ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint)
    seccomp.seccomp_load.argtypes = (ctypes.c_void_p,)
    seccomp.seccomp_release.argtypes = (ctypes.c_void_p,)
    policy = seccomp.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not policy:
        raise OSError("could not create seccomp filter")
    try:
        deny = 0x00050000 | errno.EPERM  # SCMP_ACT_ERRNO(EPERM)
        for name in (b"socket", b"io_uring_setup"):
            syscall = seccomp.seccomp_syscall_resolve_name(name)
            if syscall < 0 or seccomp.seccomp_rule_add(policy, deny, syscall, 0) != 0:
                raise OSError("could not add seccomp rule")
        if seccomp.seccomp_load(policy) != 0:
            raise OSError("could not load seccomp filter")
    finally:
        seccomp.seccomp_release(policy)


def run_sandbox_shell(script, inputs):
    """Execute a local shell script with read-only positional input paths."""
    from local_ai_harness.providers.transports import run_bounded
    from local_ai_harness.results import RunResult

    if sys.platform != "linux" or platform.machine() != "x86_64":
        return RunResult(1, {"status": "blocked", "reason": "sandbox_unsupported"})
    if os.geteuid() == 0:
        return RunResult(1, {"status": "blocked", "reason": "sandbox_unavailable"})
    paths = [str(Path(path).absolute()) for path in inputs]
    command = [
        _UNSHARE, "--user", "--map-current-user", "--net", "--ipc", "--mount",
        "--pid", "--fork", "--kill-child", "--", _PYTHON, "-I", "-B",
        str(Path(__file__).resolve()), *paths,
    ]
    source = b"printf 'landlock-ready\\n'\n" + script.encode("utf-8")
    status, data = run_bounded(command, source, 15, 64 * 1024,
                               cwd="/", env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
                               include_stderr=True, kill_tree=True)
    if not data.startswith(_READY):
        setup_errors = {_BAD_INPUT: "invalid_sandbox_input", _BAD_FILESYSTEM: "sandbox_input_filesystem_unsupported"}
        return RunResult(1, {"status": "blocked", "reason": setup_errors.get(data, "sandbox_unavailable")})
    return RunResult(int(status != "0"), {
        "status": "ok" if status == "0" else "error", "shell_exit": status,
        "sandbox": "linux_landlock", "output": data[len(_READY):].decode("utf-8", errors="replace"),
    })


def _launch(paths):
    try:
        designated = [Path(path).resolve(strict=True) for path in paths]
    except (OSError, RuntimeError):
        os.write(1, _BAD_INPUT)
        return 125
    try:
        runtime = {Path(path).resolve(strict=True): rights for path, rights in _RUNTIME.items()}
        _enforce(runtime, designated)
    except ValueError:
        os.write(1, _BAD_INPUT)
        return 125
    except _UnsupportedFilesystem:
        os.write(1, _BAD_FILESYSTEM)
        return 125
    except OSError:
        return 125
    try:
        # Confirm that the kernel can open every designated file under the applied policy.
        for path in designated:
            os.close(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW))
    except OSError:
        os.write(1, _BAD_INPUT)
        return 125
    os.execv(_SHELL, ["sh", "-s", "--", *(str(path) for path in designated)])


if __name__ == "__main__":
    sys.exit(_launch(sys.argv[1:]))
