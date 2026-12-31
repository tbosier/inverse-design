"""Local worker protocol. JSON objects with optional top-level numeric arrays."""

import json

import numpy as np


def send(stream, packet):
    data, arrays = {}, {}
    for name, value in packet.items():
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "buif":
                raise ValueError(value.dtype)
            arrays[name] = (value.dtype.str, value.shape)
        else:
            data[name] = value
    stream.write(json.dumps([data, arrays], allow_nan=False).encode() + b"\n")
    for name in arrays:
        stream.write(packet[name].tobytes())
    stream.flush()


def receive(stream):
    line = stream.readline()
    if not line:
        raise EOFError("Worker connection closed")
    packet, arrays = json.loads(line)
    for name, (dtype, shape) in arrays.items():
        dt = np.dtype(dtype)
        if dt.kind not in "buif":
            raise ValueError(dtype)
        size = int(np.prod(shape)) * dt.itemsize
        packet[name] = np.frombuffer(stream.read(size), dtype=dt).reshape(shape)
    return packet
