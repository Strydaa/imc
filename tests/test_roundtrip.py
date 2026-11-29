import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st
from helpers import make_annotations, make_graph

from imc import (
    ORDERS,
    REQUIRED_COLUMNS,
    FormatError,
    compute_order,
    decode_single,
    encode_single,
)

HEADER_SIZE = 13


def roundtrip(ids, df, name, annotations=None):
    perm = compute_order(
        name,
        df["Presynaptic_Index"].to_numpy(),
        df["Postsynaptic_Index"].to_numpy(),
        len(ids),
        annotations,
    )
    blob, sizes = encode_single(ids, df, perm, ORDERS.index(name))
    return blob, sizes, decode_single(blob)


def assert_same(ids, df, decoded):
    out_ids, out = decoded
    np.testing.assert_array_equal(out_ids, ids)
    assert list(out.columns) == list(REQUIRED_COLUMNS)
    pd.testing.assert_frame_equal(out, df[list(REQUIRED_COLUMNS)])


@pytest.mark.parametrize("name", ORDERS)
def test_roundtrip_every_order(name):
    ids, df = make_graph(80, 600, seed=7)
    _, _, decoded = roundtrip(ids, df, name, make_annotations(ids, seed=7))
    assert_same(ids, df, decoded)


def test_neurons_without_outgoing_edges():
    ids, df = make_graph(20, 100, seed=8)
    df = df[df["Presynaptic_Index"] < 5].reset_index(drop=True)
    _, _, decoded = roundtrip(ids, df, "original")
    assert_same(ids, df, decoded)


def test_single_neuron():
    ids, df = make_graph(1, 1)
    _, _, decoded = roundtrip(ids, df, "rcm")
    assert_same(ids, df, decoded)


def test_zero_connections():
    ids, df = make_graph(6, 0)
    _, _, decoded = roundtrip(ids, df, "rcm")
    assert_same(ids, df, decoded)
    assert len(decoded[1]) == 0


def test_row_connected_to_every_neuron():
    ids, df = make_graph(9, 81, seed=9)
    assert len(df) == 81
    _, _, decoded = roundtrip(ids, df, "rcm")
    assert_same(ids, df, decoded)


def test_same_input_gives_same_bytes():
    ids, df = make_graph(50, 300, seed=10)
    ann = make_annotations(ids, seed=10)
    first, _, _ = roundtrip(ids, df, "side-class-type", ann)
    second, _, _ = roundtrip(ids, df, "side-class-type", ann)
    assert first == second


@settings(deadline=None, max_examples=60)
@given(
    n=st.integers(1, 25),
    density=st.floats(0, 1),
    seed=st.integers(0, 2**31),
    name=st.sampled_from(ORDERS),
)
def test_roundtrip_random_graphs(n, density, seed, name):
    ids, df = make_graph(n, int(density * n * n), seed=seed)
    _, _, decoded = roundtrip(ids, df, name, make_annotations(ids, seed=seed))
    assert_same(ids, df, decoded)


def test_wrong_magic_rejected():
    ids, df = make_graph(10, 30)
    blob, _, _ = roundtrip(ids, df, "original")
    with pytest.raises(FormatError, match="magic"):
        decode_single(b"XXXX" + blob[4:])


@pytest.mark.parametrize("cut", [0, 3, HEADER_SIZE - 1, HEADER_SIZE + 4, -1, -50])
def test_truncated_blob_rejected(cut):
    ids, df = make_graph(30, 150)
    blob, _, _ = roundtrip(ids, df, "original")
    with pytest.raises(FormatError):
        decode_single(blob[:cut])


def test_streams_match_reference_codec(monkeypatch):
    path = Path(__file__).resolve().parent.parent / "reference" / "immortal_codec.py"
    spec = importlib.util.spec_from_file_location("immortal_codec", path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)

    ids, df = make_graph(70, 500, seed=11)
    perm = np.random.default_rng(11).permutation(len(ids)).astype(np.int64)
    monkeypatch.setattr(ref, "reverse_cuthill_mckee", lambda *a, **k: perm)
    expected, _ = ref.encode(
        ids,
        df["Presynaptic_Index"].to_numpy(),
        df["Postsynaptic_Index"].to_numpy(),
        df["Connectivity"].to_numpy(),
        df["Excitatory"].to_numpy(),
        reorder=True,
    )

    ours, _ = encode_single(ids, df, perm, 0)

    assert ours[:4] == expected[:4] == b"IMC0"
    assert ours[HEADER_SIZE:] == expected[HEADER_SIZE:]


@pytest.mark.real
@pytest.mark.parametrize("name", ORDERS)
def test_real_flywire_roundtrip(name, real_loaded, real_annotations):
    ids, df = real_loaded
    perm = compute_order(
        name,
        df["Presynaptic_Index"].to_numpy(),
        df["Postsynaptic_Index"].to_numpy(),
        len(ids),
        real_annotations,
    )
    start = time.perf_counter()
    blob, sizes = encode_single(ids, df, perm, ORDERS.index(name))
    encode_seconds = time.perf_counter() - start
    start = time.perf_counter()
    out_ids, out = decode_single(blob)
    decode_seconds = time.perf_counter() - start

    np.testing.assert_array_equal(out_ids, ids)
    for column in REQUIRED_COLUMNS:
        np.testing.assert_array_equal(out[column].to_numpy(), df[column].to_numpy())

    synapses = int(df["Connectivity"].sum())
    print(
        f"\n{name:16s} total {len(blob) / 1e6:6.2f} MB  "
        f"{8 * len(blob) / len(df):5.2f} bit/connection  {8 * len(blob) / synapses:5.2f} bit/synapse  "
        f"encode {encode_seconds:.0f}s decode {decode_seconds:.0f}s  "
        + " ".join(f"{k}={v / 1e6:.2f}" for k, v in sizes.items())
    )
