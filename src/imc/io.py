import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from imc.errors import InputError

REQUIRED_COLUMNS = (
    "Presynaptic_ID",
    "Postsynaptic_ID",
    "Presynaptic_Index",
    "Postsynaptic_Index",
    "Connectivity",
    "Excitatory",
    "Excitatory x Connectivity",
)


def _reject_where(mask: np.ndarray, message: str) -> None:
    if mask.any():
        first = int(np.flatnonzero(mask)[0])
        raise InputError(f"{message}: {int(mask.sum())} row(s), first at row {first}")


def read_neurons(path) -> np.ndarray:
    try:
        frame = pd.read_csv(path, usecols=[0])
    except pd.errors.EmptyDataError as exc:
        raise InputError(f"{path}: neuron list is empty") from exc
    column = frame.iloc[:, 0]
    if column.isna().any():
        raise InputError(f"{path}: root_id has {int(column.isna().sum())} null value(s)")
    if not pd.api.types.is_integer_dtype(column):
        raise InputError(f"{path}: root_id must be an integer type, got {column.dtype}")
    ids = column.to_numpy(dtype=np.int64)
    duplicated = pd.Series(ids).duplicated()
    if duplicated.any():
        example = int(ids[np.flatnonzero(duplicated)[0]])
        raise InputError(
            f"{path}: duplicate root_id, {int(duplicated.sum())} extra row(s), e.g. {example}"
        )
    return ids


def read_connections(path, ids: np.ndarray) -> pd.DataFrame:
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


def load(conn_path, neurons_path) -> tuple[np.ndarray, pd.DataFrame]:
    ids = read_neurons(neurons_path)
    return ids, read_connections(conn_path, ids)
