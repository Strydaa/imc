"""Frozen copies of the pre-optimisation implementations.

Used as oracles: the memory-lean code must return exactly what these return.
"""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from imc.errors import InputError
from imc.io import REQUIRED_COLUMNS

MAX_GROUP_BYTES = 9


def _reject_where(mask: np.ndarray, message: str) -> None:
    if mask.any():
        first = int(np.flatnonzero(mask)[0])
        raise InputError(f"{message}: {int(mask.sum())} row(s), first at row {first}")


def original_read_connections(path, ids: np.ndarray) -> pd.DataFrame:
    try:
        present = pq.read_schema(path).names
        missing = [c for c in REQUIRED_COLUMNS if c not in present]
        if missing:
            raise InputError(f"{path}: missing column(s): {missing}")
        table = pq.read_table(path, columns=list(REQUIRED_COLUMNS))
    except pa.ArrowException as exc:
        raise InputError(f"{path}: not a readable Parquet file: {exc}") from exc

    columns = {}
    for name in REQUIRED_COLUMNS:
        column = table.column(name)
        if column.null_count:
            raise InputError(f"{path}: column {name!r} has {column.null_count} null value(s)")
        if not pa.types.is_integer(column.type):
            raise InputError(f"{path}: column {name!r} must be an integer type, got {column.type}")
        try:
            columns[name] = column.cast(pa.int64()).to_numpy()
        except pa.ArrowInvalid as exc:
            raise InputError(f"{path}: column {name!r} does not fit in int64") from exc

    n = len(ids)
    pre = columns["Presynaptic_Index"]
    post = columns["Postsynaptic_Index"]
    for name, index in (("Presynaptic_Index", pre), ("Postsynaptic_Index", post)):
        _reject_where((index < 0) | (index >= n), f"{name} out of range [0, {n})")

    for id_name, index_name, index in (
        ("Presynaptic_ID", "Presynaptic_Index", pre),
        ("Postsynaptic_ID", "Postsynaptic_Index", post),
    ):
        _reject_where(
            ids[index] != columns[id_name], f"{id_name} does not match {index_name} + neuron list"
        )

    keys = np.sort(pre * n + post)
    same_as_previous = keys[1:] == keys[:-1]
    if same_as_previous.any():
        duplicate_pre, duplicate_post = divmod(int(keys[1:][same_as_previous][0]), n)
        raise InputError(
            f"{path}: duplicate pair ({duplicate_pre}, {duplicate_post}) by index; "
            f"{int(same_as_previous.sum())} extra row(s)"
        )

    connectivity = columns["Connectivity"]
    excitatory = columns["Excitatory"]
    _reject_where(connectivity < 1, "Connectivity < 1")
    _reject_where((excitatory != 1) & (excitatory != -1), "Excitatory must be +1 or -1")

    has_positive = np.zeros(n, dtype=bool)
    has_negative = np.zeros(n, dtype=bool)
    has_positive[pre[excitatory == 1]] = True
    has_negative[pre[excitatory == -1]] = True
    mixed = np.flatnonzero(has_positive & has_negative)
    if mixed.size:
        raise InputError(
            f"{path}: {mixed.size} presynaptic neuron(s) have mixed sign, "
            f"first at index {int(mixed[0])}"
        )

    _reject_where(
        columns["Excitatory x Connectivity"] != excitatory * connectivity,
        "'Excitatory x Connectivity' is not the product of Excitatory and Connectivity",
    )

    order = np.lexsort((post, pre))
    return pd.DataFrame({name: columns[name][order] for name in REQUIRED_COLUMNS})


def original_rows(pre, post, count, sign, perm, n):
    """Relabel by perm, sort into rows, and delta-code the targets inside each row."""
    rank = np.empty(n, dtype=np.int64)
    rank[perm] = np.arange(n)
    r, c = rank[pre], rank[post]
    order = np.lexsort((c, r))
    r, c, w, s = r[order], c[order], count[order], sign[order]

    degree = np.bincount(r, minlength=n)
    first = np.ones(len(r), dtype=bool)
    first[1:] = r[1:] != r[:-1]
    previous = np.zeros(len(c), dtype=np.int64)
    previous[1:] = c[:-1]
    gap = np.where(first, c, c - previous - 1)

    row_sign = np.ones(n, dtype=np.int8)
    row_sign[r] = s
    if (row_sign[r] != s).any():
        raise InputError("sign differs within one presynaptic neuron")
    return degree, row_sign, gap, w - 1


def original_varint_encode(values) -> bytes:
    a = np.asarray(values)
    if a.size == 0:
        return b""
    if a.dtype.kind not in "iu":
        raise ValueError(f"varint needs integers, got {a.dtype}")
    if a.dtype.kind == "i" and a.min() < 0:
        raise ValueError("varint cannot encode negative values")
    if a.dtype.kind == "u" and a.max() > np.iinfo(np.int64).max:
        raise ValueError("varint values must fit in int64")
    a = a.astype(np.uint64)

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

