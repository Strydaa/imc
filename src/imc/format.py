import lzma
import os
import struct
import zlib
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import zstandard

from imc import codec, varint
from imc.errors import FormatError, InputError
from imc.io import load
from imc.order import ANNOTATION_ORDERS, ORDERS, compute_order, read_annotations

MAGIC = b"IMC1"
VERSION = 1
HEADER = struct.Struct("<4sHBBQQIIQII12sI")
HEADER_BODY_SIZE = HEADER.size - 4
INDEX_ENTRY = struct.Struct("<QQI")
LENGTH = struct.Struct("<Q")
COMPRESSORS = {"lzma": 1, "zstd": 2}
LZMA_PRESET = 6
ZSTD_LEVEL = 19
MAX_BLOCK_SIZE = 2**32 - 1
GLOBAL_STREAMS = ("ids", "perm", "degree", "sign")
BLOCK_STREAMS = ("gap", "count")


class Header(NamedTuple):
    compressor: int
    order: int
    n: int
    e: int
    block_size: int
    n_blocks: int
    index_pos: int
    crc_global: int
    crc_index: int


def _compress(code, data):
    if code == COMPRESSORS["lzma"]:
        return lzma.compress(data, preset=LZMA_PRESET)
    return zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(data)


def _decompress(code, data, what):
    try:
        if code == COMPRESSORS["lzma"]:
            return lzma.decompress(data)
        return zstandard.ZstdDecompressor().decompress(data)
    except (lzma.LZMAError, zstandard.ZstdError) as exc:
        raise FormatError(f"{what} is corrupt: {exc}") from exc


def _validate_settings(block_size, compressor):
    if compressor not in COMPRESSORS:
        raise InputError(f"unknown compressor {compressor!r}, expected one of {tuple(COMPRESSORS)}")
    if not isinstance(block_size, (int, np.integer)) or not 1 <= block_size <= MAX_BLOCK_SIZE:
        raise InputError(f"block_size must be an integer in [1, {MAX_BLOCK_SIZE}], got {block_size!r}")


def write(path, ids, df, perm, order_code, block_size, compressor) -> None:
    _validate_settings(block_size, compressor)
    if not 0 <= order_code < len(ORDERS):
        raise InputError(f"order code must be in [0, {len(ORDERS)}), got {order_code}")
    code = COMPRESSORS[compressor]
    n = len(ids)
    degree, row_sign, gap, count_minus_one = codec.rows(
        df["Presynaptic_Index"].to_numpy(),
        df["Postsynaptic_Index"].to_numpy(),
        df["Connectivity"].to_numpy(),
        df["Excitatory"].to_numpy(),
        perm,
        n,
    )

    raw_globals = (
        np.asarray(ids, dtype="<i8").tobytes(),
        varint.encode(perm),
        varint.encode(degree),
        np.packbits(row_sign < 0).tobytes(),
    )
    packed = (_compress(code, raw) for raw in raw_globals)
    global_bytes = b"".join(LENGTH.pack(len(z)) + z for z in packed)

    n_blocks = (n + block_size - 1) // block_size
    edge_start = np.r_[0, np.cumsum(degree)]
    position = HEADER.size + len(global_bytes)
    blocks, entries = [], []
    for k in range(n_blocks):
        lo = k * block_size
        hi = min(lo + block_size, n)
        first, last = edge_start[lo], edge_start[hi]
        parts = []
        for values in (gap[first:last], count_minus_one[first:last]):
            z = _compress(code, varint.encode(values))
            parts += [LENGTH.pack(len(z)), z]
        block = b"".join(parts)
        blocks.append(block)
        entries.append(INDEX_ENTRY.pack(position, len(block), zlib.crc32(block)))
        position += len(block)
    index = b"".join(entries)

    body = HEADER.pack(
        MAGIC, VERSION, code, order_code, n, len(df), block_size, n_blocks, position,
        zlib.crc32(global_bytes), zlib.crc32(index), bytes(12), 0,
    )[:HEADER_BODY_SIZE]
    header = body + struct.pack("<I", zlib.crc32(body))

    tmp = Path(str(path) + ".tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(header)
            f.write(global_bytes)
            for block in blocks:
                f.write(block)
            f.write(index)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _pread(f, position, length, what):
    f.seek(position)
    data = f.read(length)
    if len(data) != length:
        raise FormatError(f"{what}: file is truncated")
    return data


def read_header(f) -> Header:
    raw = _pread(f, 0, HEADER.size, "header")
    if raw[:4] != MAGIC:
        raise FormatError("bad magic number, not an IMC file")
    (version,) = struct.unpack_from("<H", raw, 4)
    if version != VERSION:
        raise FormatError(f"unsupported version {version}")
    _, _, code, order, n, e, block_size, n_blocks, index_pos, crc_global, crc_index, reserved, crc = (
        HEADER.unpack(raw)
    )
    if zlib.crc32(raw[:HEADER_BODY_SIZE]) != crc:
        raise FormatError("header CRC mismatch")
    if code not in COMPRESSORS.values():
        raise FormatError(f"header has unknown compressor code {code}")
    if order >= len(ORDERS):
        raise FormatError(f"header has unknown order code {order}")
    if reserved != bytes(12):
        raise FormatError("header reserved bytes are not zero")
    if block_size < 1 or n_blocks != (n + block_size - 1) // block_size:
        raise FormatError("header block count does not match neuron count and block size")
    return Header(code, order, n, e, block_size, n_blocks, index_pos, crc_global, crc_index)


def _split_streams(data, names, code, where):
    view = memoryview(data)
    offset = 0
    streams = []
    for name in names:
        if offset + LENGTH.size > len(view):
            raise FormatError(f"{where} is truncated before stream {name!r}")
        (length,) = LENGTH.unpack_from(view, offset)
        offset += LENGTH.size
        if offset + length > len(view):
            raise FormatError(f"{where} is truncated inside stream {name!r}")
        streams.append(_decompress(code, view[offset : offset + length], f"{where} stream {name!r}"))
        offset += length
    if offset != len(view):
        raise FormatError(f"{where} has trailing bytes")
    return streams


class Container(NamedTuple):
    header: Header
    entries: list
    ids: np.ndarray
    perm: np.ndarray
    degree: np.ndarray
    negative: np.ndarray


def read_container(f) -> Container:
    header = read_header(f)
    f.seek(0, os.SEEK_END)
    size = f.tell()
    expected = header.index_pos + INDEX_ENTRY.size * header.n_blocks
    if header.index_pos < HEADER.size or size != expected:
        raise FormatError(
            f"file size {size} does not match header (expected {expected}): "
            "truncated or trailing data"
        )

    index_raw = _pread(f, header.index_pos, size - header.index_pos, "block index")
    if zlib.crc32(index_raw) != header.crc_index:
        raise FormatError("block index CRC mismatch")
    entries = [
        INDEX_ENTRY.unpack_from(index_raw, k * INDEX_ENTRY.size) for k in range(header.n_blocks)
    ]

    global_end = entries[0][0] if entries else header.index_pos
    if not HEADER.size <= global_end <= header.index_pos:
        raise FormatError("block index entry 0 is out of bounds")
    position = global_end
    for k, (start, length, _) in enumerate(entries):
        if start != position or start + length > header.index_pos:
            raise FormatError(f"block {k} is out of bounds or not contiguous")
        position += length
    if position != header.index_pos:
        raise FormatError("blocks do not reach the block index")

    global_raw = _pread(f, HEADER.size, global_end - HEADER.size, "global streams")
    if zlib.crc32(global_raw) != header.crc_global:
        raise FormatError("global streams CRC mismatch")
    raw_ids, raw_perm, raw_degree, raw_sign = _split_streams(
        global_raw, GLOBAL_STREAMS, header.compressor, "global streams"
    )
    ids, perm, degree, negative = codec.parse_globals(
        header.n, raw_ids, raw_perm, raw_degree, raw_sign
    )
    if int(degree.sum()) != header.e:
        raise FormatError(f"degrees add up to {int(degree.sum())} edges, header says {header.e}")
    return Container(header, entries, ids, perm, degree, negative)


def read_block(f, container, k):
    header = container.header
    start, length, crc = container.entries[k]
    block = _pread(f, start, length, f"block {k}")
    if zlib.crc32(block) != crc:
        raise FormatError(f"block {k} CRC mismatch")
    raw_gap, raw_count = _split_streams(block, BLOCK_STREAMS, header.compressor, f"block {k}")
    lo = k * header.block_size
    hi = min(lo + header.block_size, header.n)
    edges = int(container.degree[lo:hi].sum())
    gap, count = varint.decode(raw_gap), varint.decode(raw_count)
    if len(gap) != edges or len(count) != edges:
        raise FormatError(
            f"block {k} holds {len(gap)} gaps and {len(count)} counts, expected {edges}"
        )
    return gap, count


def read(path):
    with open(path, "rb") as f:
        container = read_container(f)
        blocks = [read_block(f, container, k) for k in range(container.header.n_blocks)]

    gap = np.concatenate([g for g, _ in blocks]) if blocks else np.zeros(0, dtype=np.int64)
    count = np.concatenate([c for _, c in blocks]) if blocks else np.zeros(0, dtype=np.int64)
    ids, perm = container.ids, container.perm
    df = codec.assemble(ids, perm, container.degree, container.negative, gap, count + 1)
    return container.header, ids, df


def compress(
    conn_path,
    neurons_path,
    out,
    order="side-class-type",
    annotations=None,
    block_size=1024,
    compressor="lzma",
) -> None:
    _validate_settings(block_size, compressor)
    if order not in ORDERS:
        raise InputError(f"unknown order {order!r}, expected one of {ORDERS}")
    needs_annotations = order in ANNOTATION_ORDERS
    if needs_annotations and annotations is None:
        raise InputError(f"order {order!r} needs annotations: pass annotations=<tsv path>")

    ids, df = load(conn_path, neurons_path)
    table = read_annotations(annotations, ids) if needs_annotations else None
    perm = compute_order(
        order,
        df["Presynaptic_Index"].to_numpy(),
        df["Postsynaptic_Index"].to_numpy(),
        len(ids),
        table,
    )
    write(out, ids, df, perm, ORDERS.index(order), block_size, compressor)


def decompress(path) -> pd.DataFrame:
    return read(path)[2]
