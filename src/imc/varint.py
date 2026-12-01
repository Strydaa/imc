import numpy as np

from imc.errors import FormatError

MAX_GROUP_BYTES = 9
CHUNK = 1 << 20


def encode(values) -> bytes:
    a = np.asarray(values)
    if a.size == 0:
        return b""
    if a.dtype.kind not in "iu":
        raise ValueError(f"varint needs integers, got {a.dtype}")
    if a.dtype.kind == "i" and a.min() < 0:
        raise ValueError("varint cannot encode negative values")
    if a.dtype.kind == "u" and a.max() > np.iinfo(np.int64).max:
        raise ValueError("varint values must fit in int64")
    return b"".join(
        _encode_chunk(a[start : start + CHUNK].astype(np.uint64))
        for start in range(0, len(a), CHUNK)
    )


def _encode_chunk(a) -> bytes:
    size = np.ones(len(a), dtype=np.int64)
    for k in range(1, MAX_GROUP_BYTES):
        size += a >= (1 << (7 * k))
    start = np.cumsum(size) - size
    out = np.zeros(int(size.sum()), dtype=np.uint8)
    for k in range(int(size.max())):
        m = size > k
        more = (size[m] > k + 1).astype(np.uint64) << np.uint64(7)
        out[start[m] + k] = ((a[m] >> np.uint64(7 * k)) & np.uint64(127)) | more
    return out.tobytes()


def decode(buf) -> np.ndarray:
    b = np.frombuffer(buf, dtype=np.uint8)
    if len(b) == 0:
        return np.zeros(0, dtype=np.int64)
    last = b < 128
    if not last[-1]:
        raise FormatError("varint stream is truncated")
    start = np.flatnonzero(np.r_[True, last[:-1]])
    length = np.diff(np.r_[start, len(b)])
    if length.max() > MAX_GROUP_BYTES:
        raise FormatError("varint value is too long for int64")
    position = np.arange(len(b)) - np.repeat(start, length)
    parts = (b & 127).astype(np.int64) << (7 * position)
    return np.add.reduceat(parts, start)
