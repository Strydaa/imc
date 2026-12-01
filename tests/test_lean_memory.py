import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import oracle
import pandas as pd
import pytest
from helpers import make_annotations, make_graph, write_file
from hypothesis import given, settings, strategies as st

from imc import codec, varint
from imc.errors import InputError
from imc.io import read_connections

MEASURE_SCRIPT = Path(__file__).resolve().parent / "measure_load.py"

# SHA-256 of .imc files written by the implementation before the memory work.
GOLDEN = {
    ("g60", "rcm", 4, "lzma"): "162da2e9ceec204c1f70ef6be5aaf5b59fe1b9e27a3f621f6276cc4e2a8f1650",
    ("g60", "rcm", 4, "zstd"): "402019b3d68ae18830c9e1dbe7b15c4b9e62122f053dce26e20b3ca0052affac",
    ("g60", "original", 1000, "lzma"): "47c59d2bc35ccd52c1230bd9ecebebc73237b2f8d517e645d17b26f3fad77e39",
    ("g200", "rcm", 16, "zstd"): "5bcc6db8bc33c32d01a54fd526c951a9eea651e892d022c74bcf9e8e5fa1b665",
    ("g200", "side-class-type", 16, "lzma"): "ec1e3c4010fb69bcf6ee1d831cc1321557c7881e661ea909a15c35261a9b68a2",
    ("g12", "rcm", 3, "zstd"): "60bc3269b6eb658b9992153a9c9385803d6038a5a80d0ba8f5de3fc5a7e86fc8",
}
GRAPHS = {"g60": (60, 400, 7), "g200": (200, 3000, 3), "g12": (12, 40, 1)}
DAMAGES = ("none", "duplicate-row", "connectivity-zero", "mixed-sign", "wrong-id", "product",
           "index-out-of-range", "null", "float-column", "float-before-null")


@pytest.mark.parametrize("case", list(GOLDEN), ids=lambda c: "-".join(map(str, c)))
def test_file_bytes_are_unchanged(tmp_path, case):
    name, order, block_size, compressor = case
    n, e, seed = GRAPHS[name]
    ids, df = make_graph(n, e, seed=seed)
    annotations = make_annotations(ids, seed=seed) if order == "side-class-type" else None
    path = write_file(tmp_path / "x.imc", ids, df, order, block_size, compressor, annotations)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == GOLDEN[case]


def damage(df, ids, kind):
    df = df.copy()
    if len(df) == 0 or kind == "none":
        return df
    if kind == "duplicate-row":
        return pd.concat([df, df.iloc[[0]]], ignore_index=True)
    if kind == "connectivity-zero":
        df.loc[0, "Connectivity"] = 0
        df.loc[0, "Excitatory x Connectivity"] = 0
    elif kind == "mixed-sign":
        counts = df["Presynaptic_Index"].value_counts()
        if counts.iloc[0] < 2:
            return df
        row = df.index[df["Presynaptic_Index"] == counts.index[0]][0]
        df.loc[row, "Excitatory"] = -df.loc[row, "Excitatory"]
        df.loc[row, "Excitatory x Connectivity"] = -df.loc[row, "Excitatory x Connectivity"]
    elif kind == "wrong-id":
        df.loc[0, "Presynaptic_ID"] += 1
    elif kind == "product":
        df.loc[0, "Excitatory x Connectivity"] += 1
    elif kind == "index-out-of-range":
        df.loc[0, "Presynaptic_Index"] = len(ids)
    elif kind == "null":
        df["Connectivity"] = df["Connectivity"].astype("Int64")
        df.loc[0, "Connectivity"] = pd.NA
    elif kind == "float-column":
        df["Postsynaptic_Index"] = df["Postsynaptic_Index"].astype(float)
    elif kind == "float-before-null":
        df["Postsynaptic_Index"] = df["Postsynaptic_Index"].astype(float)
        df["Connectivity"] = df["Connectivity"].astype("Int64")
        df.loc[0, "Connectivity"] = pd.NA
    return df


def outcome(function, path, ids):
    try:
        return ("ok", function(path, ids))
    except InputError as exc:
        return ("error", type(exc).__name__, str(exc))


@settings(deadline=None, max_examples=80)
@given(
    n=st.integers(1, 20),
    density=st.floats(0, 1),
    seed=st.integers(0, 2**31),
    shuffle=st.booleans(),
    kind=st.sampled_from(DAMAGES),
    row_group_size=st.sampled_from([None, 1, 3, 7]),
)
def test_read_connections_matches_the_original(n, density, seed, shuffle, kind, row_group_size):
    ids, df = make_graph(n, int(density * n * n), seed=seed)
    if shuffle:
        df = df.sample(frac=1, random_state=seed % 1000).reset_index(drop=True)
    df = damage(df, ids, kind)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "conn.parquet"
        df.to_parquet(path, index=False, row_group_size=row_group_size)
        new = outcome(read_connections, path, ids)
        old = outcome(oracle.original_read_connections, path, ids)
    assert new[0] == old[0]
    if old[0] == "ok":
        pd.testing.assert_frame_equal(new[1], old[1])
        assert all(dtype == np.int64 for dtype in new[1].dtypes)
    else:
        assert new[1:] == old[1:]


@settings(deadline=None, max_examples=80)
@given(
    n=st.integers(1, 25),
    density=st.floats(0, 1),
    seed=st.integers(0, 2**31),
    per_edge_sign=st.booleans(),
)
def test_rows_matches_the_original(n, density, seed, per_edge_sign):
    ids, df = make_graph(n, int(density * n * n), seed=seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n).astype(np.int64)
    sign = df["Excitatory"].to_numpy()
    if per_edge_sign:
        sign = rng.choice(np.array([-1, 1], dtype=np.int64), size=len(df))
    args = (
        df["Presynaptic_Index"].to_numpy(), df["Postsynaptic_Index"].to_numpy(),
        df["Connectivity"].to_numpy(), sign, perm, n,
    )

    def result(function):
        try:
            return ("ok", function(*args))
        except InputError as exc:
            return ("error", str(exc))

    new, old = result(codec.rows), result(oracle.original_rows)
    assert new[0] == old[0]
    if old[0] == "ok":
        for a, b in zip(new[1], old[1]):
            np.testing.assert_array_equal(a, b)
    else:
        assert new[1] == old[1]


@settings(deadline=None, max_examples=150)
@given(
    st.lists(st.integers(0, 2**63 - 1), max_size=60),
    st.lists(st.integers(0, 62), min_size=60, max_size=60),
    st.integers(1, 9),
)
def test_varint_encode_matches_the_original_across_chunk_boundaries(values, shifts, chunk):
    array = np.array([v >> s for v, s in zip(values, shifts)], dtype=np.int64)
    with mock.patch.object(varint, "CHUNK", chunk):
        assert varint.encode(array) == oracle.original_varint_encode(array)


def measure(mode, folder):
    done = subprocess.run(
        [sys.executable, str(MEASURE_SCRIPT), mode, str(folder)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(done.stdout)["increment_bytes"]


@pytest.fixture(scope="module")
def table_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("lean")
    ids, df = make_graph(2000, 600_000, seed=1)
    df.to_parquet(folder / "conn.parquet", index=False, row_group_size=40_000)
    pd.DataFrame({"root_id": ids}).to_csv(folder / "neurons.csv", index=False)
    return folder


def test_loading_uses_far_less_peak_memory_than_the_original(table_folder):
    old = measure("load-original", table_folder)
    new = measure("load-new", table_folder)
    assert new <= 0.5 * old, f"new {new / 1e6:.0f} MB vs original {old / 1e6:.0f} MB"


def test_compress_path_uses_less_peak_memory_than_the_original_loader_alone(table_folder):
    old = measure("load-original", table_folder)
    new = measure("compress", table_folder)
    assert new <= 0.6 * old, f"compress {new / 1e6:.0f} MB vs original loader {old / 1e6:.0f} MB"
