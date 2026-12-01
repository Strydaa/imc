import time

import numpy as np
import pandas as pd
import pytest

from imc import REQUIRED_COLUMNS, InputError, load, read_connections, read_neurons


def assert_rejected(graph, write_inputs, mutate, match):
    ids, df = graph
    conn_path, neurons_path = write_inputs(ids, mutate(df.copy(), ids))
    with pytest.raises(InputError, match=match):
        load(conn_path, neurons_path)


def test_happy_path_returns_canonical_order(graph, write_inputs):
    ids, df = graph
    shuffled = df.sample(frac=1, random_state=0).reset_index(drop=True)
    conn_path, neurons_path = write_inputs(ids, shuffled)

    out_ids, out = load(conn_path, neurons_path)

    np.testing.assert_array_equal(out_ids, ids)
    assert out_ids.dtype == np.int64
    assert list(out.columns) == list(REQUIRED_COLUMNS)
    pd.testing.assert_frame_equal(out, df[list(REQUIRED_COLUMNS)])
    assert all(dtype == np.int64 for dtype in out.dtypes)


def test_extra_parquet_columns_are_ignored(graph, write_inputs):
    ids, df = graph
    df = df.assign(extra="x")
    conn_path, neurons_path = write_inputs(ids, df)
    _, out = load(conn_path, neurons_path)
    assert list(out.columns) == list(REQUIRED_COLUMNS)


def test_row_number_is_index(graph, write_inputs):
    ids, df = graph
    conn_path, neurons_path = write_inputs(ids, df)
    np.testing.assert_array_equal(read_neurons(neurons_path), ids)
    out = read_connections(conn_path, ids)
    np.testing.assert_array_equal(
        out["Presynaptic_ID"].to_numpy(), ids[out["Presynaptic_Index"].to_numpy()]
    )


def test_zero_connections(make_graph, write_inputs):
    ids, df = make_graph(5, 0)
    conn_path, neurons_path = write_inputs(ids, df)
    out_ids, out = load(conn_path, neurons_path)
    assert len(out_ids) == 5
    assert len(out) == 0
    assert list(out.columns) == list(REQUIRED_COLUMNS)


def test_single_neuron(make_graph, write_inputs):
    ids, df = make_graph(1, 1)
    conn_path, neurons_path = write_inputs(ids, df)
    out_ids, out = load(conn_path, neurons_path)
    assert len(out_ids) == 1
    assert len(out) == 1


def test_missing_column(graph, write_inputs):
    assert_rejected(
        graph, write_inputs, lambda df, ids: df.drop(columns=["Connectivity"]), "missing column"
    )


@pytest.mark.parametrize("column", ["Connectivity", "Presynaptic_ID", "Excitatory"])
def test_null_value(graph, write_inputs, column):
    def mutate(df, ids):
        df[column] = df[column].astype("Int64")
        df.loc[3, column] = pd.NA
        return df

    assert_rejected(graph, write_inputs, mutate, "null")


@pytest.mark.parametrize("column", ["Connectivity", "Postsynaptic_Index"])
def test_non_integer_type(graph, write_inputs, column):
    def mutate(df, ids):
        df[column] = df[column].astype(float)
        return df

    assert_rejected(graph, write_inputs, mutate, "integer")


@pytest.mark.parametrize(
    "column, value", [("Presynaptic_Index", 50), ("Postsynaptic_Index", -1)]
)
def test_index_out_of_range(graph, write_inputs, column, value):
    def mutate(df, ids):
        df.loc[0, column] = value
        return df

    assert_rejected(graph, write_inputs, mutate, "out of range")


@pytest.mark.parametrize(
    "id_column, index_column",
    [
        ("Presynaptic_ID", "Presynaptic_Index"),
        ("Postsynaptic_ID", "Postsynaptic_Index"),
    ],
)
def test_id_does_not_match_index(graph, write_inputs, id_column, index_column):
    def mutate(df, ids):
        df.loc[0, id_column] = ids[(df.loc[0, index_column] + 1) % len(ids)]
        return df

    assert_rejected(graph, write_inputs, mutate, "does not match")


def test_duplicate_pair(graph, write_inputs):
    assert_rejected(
        graph,
        write_inputs,
        lambda df, ids: pd.concat([df, df.iloc[[0]]], ignore_index=True),
        "duplicate pair",
    )


def test_connectivity_below_one(graph, write_inputs):
    def mutate(df, ids):
        df.loc[0, "Connectivity"] = 0
        df.loc[0, "Excitatory x Connectivity"] = 0
        return df

    assert_rejected(graph, write_inputs, mutate, "Connectivity < 1")


def test_sign_outside_plus_minus_one(graph, write_inputs):
    def mutate(df, ids):
        df.loc[0, "Excitatory"] = 2
        return df

    assert_rejected(graph, write_inputs, mutate, "Excitatory must be")


def test_mixed_sign_on_one_presynaptic_neuron(graph, write_inputs):
    def mutate(df, ids):
        pre = df["Presynaptic_Index"].value_counts().idxmax()
        row = df.index[df["Presynaptic_Index"] == pre][0]
        df.loc[row, "Excitatory"] = -df.loc[row, "Excitatory"]
        df.loc[row, "Excitatory x Connectivity"] = (
            df.loc[row, "Excitatory"] * df.loc[row, "Connectivity"]
        )
        return df

    assert_rejected(graph, write_inputs, mutate, "mixed sign")


def test_product_column_mismatch(graph, write_inputs):
    def mutate(df, ids):
        df.loc[0, "Excitatory x Connectivity"] += 1
        return df

    assert_rejected(graph, write_inputs, mutate, "product")


def test_duplicate_root_id(graph, write_inputs):
    ids, df = graph
    dup = ids.copy()
    dup[1] = dup[0]
    conn_path, neurons_path = write_inputs(dup, df)
    with pytest.raises(InputError, match="duplicate root_id"):
        load(conn_path, neurons_path)


@pytest.mark.parametrize(
    "content, match",
    [
        ("root_id,group\n1,x\n,y\n", "null"),
        ("root_id\n1\nabc\n", "integer"),
        ("root_id\n1.5\n2\n", "integer"),
    ],
)
def test_bad_neuron_csv(tmp_path, content, match):
    path = tmp_path / "neurons.csv"
    path.write_text(content)
    with pytest.raises(InputError, match=match):
        read_neurons(path)


@pytest.mark.real
def test_real_flywire_data(real_data):
    conn_path, neurons_path = real_data
    start = time.perf_counter()
    ids, df = load(conn_path, neurons_path)
    elapsed = time.perf_counter() - start
    print(f"\nload: {elapsed:.1f} s, N={len(ids)}, E={len(df)}")

    assert len(ids) == 138_639
    assert len(df) == 15_091_983
    assert int(df["Connectivity"].sum()) == 54_492_922


def test_connection_file_that_is_not_parquet(tmp_path):
    path = tmp_path / "conn.parquet"
    path.write_bytes(b"this is not a parquet file\n" * 10)
    with pytest.raises(InputError, match="Parquet"):
        read_connections(path, np.arange(3))


def test_neuron_file_with_binary_garbage(tmp_path):
    path = tmp_path / "neurons.csv"
    path.write_bytes(bytes(range(256)) * 8)
    with pytest.raises(InputError):
        read_neurons(path)
