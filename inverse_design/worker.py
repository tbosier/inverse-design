"""Staged process for trusted discovery code. No imports from the host package."""

import ctypes
import os
import platform
import sys

from .wire import receive, send


def restrict_files():
    """Deny new filesystem reads and writes using Linux Landlock, ABI 1 rights."""
    if sys.platform != "linux" or platform.machine() not in ("x86_64", "aarch64"):
        raise RuntimeError("Blind runs need Linux x86_64/aarch64 and Landlock")
    libc = ctypes.CDLL(None, use_errno=True)

    def check(status):
        if status < 0:
            raise OSError(
                ctypes.get_errno(), "Cannot restrict this worker using Landlock"
            )
        return status

    rights = ctypes.c_uint64((1 << 13) - 1)
    fd = check(libc.syscall(444, ctypes.byref(rights), ctypes.sizeof(rights), 0))
    try:
        check(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
        check(libc.syscall(446, fd, 0))
    finally:
        os.close(fd)
    try:
        with open(__file__, "rb"):
            raise RuntimeError("File read succeeded inside a blind worker")
    except PermissionError:
        return "Landlock (file denial verified)"


def run(role, portable):
    if role == "search":
        from .networks import optimize_network
        from .tracks import optimize_track

        jobs = {"pipes": optimize_network, "track": optimize_track}
    elif role == "regression":
        from .regression import infer_change, infer_junction, infer_path

        jobs = {"junction": infer_junction, "change": infer_change, "path": infer_path}
    else:
        raise ValueError(role)

    source, sink = sys.stdin.buffer, sys.stdout.buffer
    isolation = "Portable (no file restrictions)" if portable else restrict_files()
    send(sink, {"isolation": isolation})

    def oracle(x):
        send(sink, {"query": x})
        result = receive(source)
        if "gradient" in result:
            return result["cost"], result["gradient"]
        return result["cost"]

    while True:
        packet = receive(source)
        op = packet.pop("op")
        if op == "stop":
            return
        if role == "search":
            packet["oracle"] = oracle
        send(sink, jobs[op](**packet))
