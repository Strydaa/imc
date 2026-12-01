import lzma
import struct

import numpy as np
import pandas as pd

from imc import varint
from imc.errors import FormatError, InputError
from imc.io import REQUIRED_COLUMNS

MAGIC = b"IMC0"
HEADER = struct.Struct("<QB")
STREAM_NAMES = ("ids", "perm", "degree", "sign", "gap", "count")
LZMA_PRESET = 6


def rows(pre, post, count, sign, perm, n):
    """Relabel by perm, sort into rows, and delta-code the targets inside each row."""
    rank = np.empty(n, dtype=np.int64)
    rank[perm] = np.arange(n)
    r, c = rank[pre], rank[post]
    order = np.lexsort((c, r))
    r = r[order]
    c = c[order]
    w = count[order]
    s = sign[order]
    del order

    degree = np.bincount(r, minlength=n)
    first = np.ones(len(r), dtype=bool)
    first[1:] = r[1:] != r[:-1]
    shifted = np.zeros(len(c), dtype=np.int64)
    shifted[1:] = c[:-1]
    delta = c - shifted
    del shifted
    delta -= 1
    gap = np.where(first, c, delta)
    del delta

    row_sign = np.ones(n, dtype=np.int8)
    row_sign[r] = s
    if (row_sign[r] != s).any():
        raise InputError("sign differs within one presynaptic neuron")
    return degree, row_sign, gap, w - 1


def encode_single(ids, df, perm, order_code) -> tuple[bytes, dict]:
    n = len(ids)
    degree, row_sign, gap, count_minus_one = rows(
        df["Presynaptic_Index"].to_numpy(),
        df["Postsynaptic_Index"].to_numpy(),
        df["Connectivity"].to_numpy(),
        df["Excitatory"].to_numpy(),
        perm,
        n,
    )
    raw = (
        np.asarray(ids, dtype="<i8").tobytes(),
        varint.encode(perm),
        varint.encode(degree),
        np.packbits(row_sign < 0).tobytes(),
        varint.encode(gap),
        varint.encode(count_minus_one),
    )
    parts = [MAGIC, HEADER.pack(n, order_code)]
    sizes = {}
    for name, data in zip(STREAM_NAMES, raw):
        packed = lzma.compress(data, preset=LZMA_PRESET)
        sizes[name] = len(packed)
        parts.append(struct.pack("<Q", len(packed)))
        parts.append(packed)
    return b"".join(parts), sizes


def _read_streams(blob):
    view = memoryview(blob)
    if bytes(view[:4]) != MAGIC:
        raise FormatError("bad magic number, not an IMC0 blob")
    if len(view) < 4 + HEADER.size:
        raise FormatError("blob is truncated in the header")
    n, order_code = HEADER.unpack_from(view, 4)
    offset = 4 + HEADER.size
    streams = []
    for name in STREAM_NAMES:
        if len(view) < offset + 8:
            raise FormatError(f"blob is truncated before stream {name!r}")
        (size,) = struct.unpack_from("<Q", view, offset)
        offset += 8
        if len(view) < offset + size:
            raise FormatError(f"blob is truncated inside stream {name!r}")
        try:
            streams.append(lzma.decompress(view[offset : offset + size]))
        except lzma.LZMAError as exc:
            raise FormatError(f"stream {name!r} is corrupt: {exc}") from exc
        offset += size
    if offset != len(view):
        raise FormatError("blob has trailing bytes")
    return n, order_code, streams


def _expect_length(name, actual, expected):
    if actual != expected:
        raise FormatError(f"stream {name!r} has {actual} entries, expected {expected}")


def targets(degree, gap):
    """Undo the delta coding: absolute target (new numbering) of every edge."""
    run = np.cumsum(gap + 1)
    row_start = np.cumsum(degree) - degree
    base = np.repeat(np.r_[0, run][row_start], degree)
    return run - base - 1


def assemble(ids, perm, degree, negative, gap, weight) -> pd.DataFrame:
    n = len(ids)
    r = np.repeat(np.arange(n), degree)
    c = targets(degree, gap)
    if len(c) and (c.min() < 0 or c.max() >= n):
        raise FormatError("decoded target is outside the neuron range")

    pre, post = perm[r], perm[c]
    order = np.lexsort((post, pre))
    pre, post, weight = pre[order], post[order], weight[order]
    sign = np.where(negative[r], -1, 1).astype(np.int64)[order]
    columns = {
        "Presynaptic_ID": ids[pre],
        "Postsynaptic_ID": ids[post],
        "Presynaptic_Index": pre,
        "Postsynaptic_Index": post,
        "Connectivity": weight,
        "Excitatory": sign,
        "Excitatory x Connectivity": sign * weight,
    }
    return pd.DataFrame({name: columns[name] for name in REQUIRED_COLUMNS})


def parse_globals(n, raw_ids, raw_perm, raw_degree, raw_sign):
    _expect_length("ids", len(raw_ids), 8 * n)
    ids = np.frombuffer(raw_ids, dtype="<i8").astype(np.int64)
    perm = varint.decode(raw_perm)
    _expect_length("perm", len(perm), n)
    if n and (perm.max() >= n or np.bincount(perm, minlength=n).max() != 1):
        raise FormatError("stream 'perm' is not a permutation")
    degree = varint.decode(raw_degree)
    _expect_length("degree", len(degree), n)
    _expect_length("sign", len(raw_sign), (n + 7) // 8)
    negative = np.unpackbits(np.frombuffer(raw_sign, dtype=np.uint8), count=n).astype(bool)
    return ids, perm, degree, negative


def decode_single(blob) -> tuple[np.ndarray, pd.DataFrame]:
    n, _, (raw_ids, raw_perm, raw_degree, raw_sign, raw_gap, raw_count) = _read_streams(blob)
    ids, perm, degree, negative = parse_globals(n, raw_ids, raw_perm, raw_degree, raw_sign)
    edges = int(degree.sum())
    gap = varint.decode(raw_gap)
    _expect_length("gap", len(gap), edges)
    weight = varint.decode(raw_count) + 1
    _expect_length("count", len(weight), edges)
    return ids, assemble(ids, perm, degree, negative, gap, weight)
