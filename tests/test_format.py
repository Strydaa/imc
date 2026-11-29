import struct
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from helpers import make_annotations, make_graph, write_annotation_tsv
from hypothesis import given, settings, strategies as st

from imc import (
    ORDERS,
    REQUIRED_COLUMNS,
    FormatError,
    InputError,
    compress,
    compute_order,
    decompress,
    load,
)
from imc import format as imc_format

HEADER = struct.Struct("<4sHBBQQIIQII12sI")
INDEX_ENTRY = struct.Struct("<QQI")
COMPRESSORS = ("lzma", "zstd")


def write_file(path, ids, df, order="original", block_size=4, compressor="lzma", annotations=None):
    perm = compute_order(
        order,
        df["Presynaptic_Index"].to_numpy(),
        df["Postsynaptic_Index"].to_numpy(),
        len(ids),
        annotations,
    )
    imc_format.write(path, ids, df, perm, ORDERS.index(order), block_size, compressor)
    return path


def assert_same(out, df):
    pd.testing.assert_frame_equal(out, df[list(REQUIRED_COLUMNS)])


def parse(path):
    raw = path.read_bytes()
    fields = HEADER.unpack_from(raw, 0)
    entries = [
        INDEX_ENTRY.unpack_from(raw, fields[8] + i * INDEX_ENTRY.size) for i in range(fields[7])
    ]
    return raw, fields, entries


def fix_header_crc(data):
    data[60:64] = struct.pack("<I", zlib.crc32(bytes(data[:60])))


def graph_case(case):
    if case == "no-outgoing":
        ids, df = make_graph(20, 100, seed=8)
        return ids, df[df["Presynaptic_Index"] < 5].reset_index(drop=True)
    return {
        "random": lambda: make_graph(60, 400, seed=7),
        "single": lambda: make_graph(1, 1),
        "empty": lambda: make_graph(6, 0),
        "complete": lambda: make_graph(9, 81, seed=9),
    }[case]()


@pytest.fixture
def small_file(tmp_path):
    ids, df = make_graph(30, 150, seed=3)
    path = write_file(tmp_path / "g.imc", ids, df, block_size=4)
    return path, ids, df


@pytest.mark.parametrize("compressor", COMPRESSORS)
@pytest.mark.parametrize("block_size", [1, 7, 12, 60, 61, 1000])
@pytest.mark.parametrize("case", ["random", "no-outgoing", "single", "empty", "complete"])
def test_file_roundtrip(tmp_path, case, block_size, compressor):
    ids, df = graph_case(case)
    path = write_file(tmp_path / "g.imc", ids, df, "rcm", block_size, compressor)

    _, out_ids, out = imc_format.read(path)

    np.testing.assert_array_equal(out_ids, ids)
    assert_same(out, df)


@pytest.mark.parametrize("compressor", COMPRESSORS)
@pytest.mark.parametrize("order", ORDERS)
def test_api_roundtrip(tmp_path, write_inputs, order, compressor):
    ids, df = make_graph(60, 400, seed=7)
    conn, neurons = write_inputs(ids, df)
    tsv = tmp_path / "ann.tsv"
    write_annotation_tsv(tsv, make_annotations(ids, seed=7))
    out = tmp_path / "o.imc"

    compress(conn, neurons, out, order=order, annotations=tsv, block_size=7, compressor=compressor)

    assert_same(decompress(out), load(conn, neurons)[1])


@settings(deadline=None, max_examples=40)
@given(
    n=st.integers(1, 25),
    density=st.floats(0, 1),
    seed=st.integers(0, 2**31),
    block_size=st.integers(1, 40),
    compressor=st.sampled_from(COMPRESSORS),
    order=st.sampled_from(ORDERS),
)
def test_random_graphs(n, density, seed, block_size, compressor, order):
    ids, df = make_graph(n, int(density * n * n), seed=seed)
    with tempfile.TemporaryDirectory() as directory:
        path = write_file(
            Path(directory) / "g.imc",
            ids,
            df,
            order,
            block_size,
            compressor,
            make_annotations(ids, seed=seed),
        )
        _, out_ids, out = imc_format.read(path)
    np.testing.assert_array_equal(out_ids, ids)
    assert_same(out, df)


@pytest.mark.parametrize("compressor", COMPRESSORS)
def test_same_input_gives_same_bytes(tmp_path, compressor):
    ids, df = make_graph(50, 300, seed=10)
    ann = make_annotations(ids, seed=10)
    first = write_file(tmp_path / "a.imc", ids, df, "side-class-type", 5, compressor, ann)
    second = write_file(tmp_path / "b.imc", ids, df, "side-class-type", 5, compressor, ann)
    assert first.read_bytes() == second.read_bytes()


@pytest.mark.parametrize("compressor, code", [("lzma", 1), ("zstd", 2)])
def test_header_and_index_layout(tmp_path, compressor, code):
    ids, df = make_graph(30, 150, seed=3)
    path = write_file(tmp_path / "g.imc", ids, df, "rcm", 4, compressor)
    raw, fields, entries = parse(path)
    magic, version, comp, order, n, e, b, n_blocks, index_pos, crc_global, crc_index = fields[:11]
    reserved, crc_header = fields[11:]

    assert HEADER.size == 64
    assert (magic, version, comp, order, n, e, b, n_blocks) == (
        b"IMC1",
        1,
        code,
        1,
        30,
        len(df),
        4,
        8,
    )
    assert reserved == bytes(12)
    assert crc_header == zlib.crc32(raw[:60])
    assert len(raw) == index_pos + INDEX_ENTRY.size * n_blocks
    assert crc_index == zlib.crc32(raw[index_pos:])
    assert crc_global == zlib.crc32(raw[64 : entries[0][0]])
    position = entries[0][0]
    for start, length, crc in entries:
        assert start == position
        assert crc == zlib.crc32(raw[start : start + length])
        position += length
    assert position == index_pos


def test_zero_neurons_have_no_blocks(tmp_path):
    ids, df = make_graph(1, 0)
    path = write_file(tmp_path / "g.imc", ids[:0], df.iloc[:0], "original", 4)
    _, fields, entries = parse(path)
    assert fields[4] == 0 and fields[7] == 0 and entries == []
    _, out_ids, out = imc_format.read(path)
    assert len(out_ids) == 0 and len(out) == 0


@pytest.mark.parametrize(
    "section, match",
    [
        ("header", "header"),
        ("global", "global streams"),
        ("block", "block 3"),
        ("index", "block index"),
    ],
)
def test_flipped_byte_is_detected(small_file, section, match):
    path, _, _ = small_file
    raw, fields, entries = parse(path)
    position = {
        "header": 20,
        "global": 64 + 5,
        "block": entries[3][0] + entries[3][1] // 2,
        "index": fields[8] + 7,
    }[section]
    data = bytearray(raw)
    data[position] ^= 0xFF
    path.write_bytes(bytes(data))

    with pytest.raises(FormatError, match=match):
        imc_format.read(path)


@pytest.mark.parametrize("cut", [0, 10, 63, 64, 100, -20, -1])
def test_truncated_file_is_rejected(small_file, cut):
    path, _, _ = small_file
    path.write_bytes(path.read_bytes()[:cut])
    with pytest.raises(FormatError):
        imc_format.read(path)


def test_trailing_bytes_are_rejected(small_file):
    path, _, _ = small_file
    path.write_bytes(path.read_bytes() + b"\x00")
    with pytest.raises(FormatError, match="file size"):
        imc_format.read(path)


def test_wrong_magic(small_file):
    path, _, _ = small_file
    path.write_bytes(b"XXXX" + path.read_bytes()[4:])
    with pytest.raises(FormatError, match="magic"):
        imc_format.read(path)


def test_unsupported_version(small_file):
    path, _, _ = small_file
    data = bytearray(path.read_bytes())
    data[4:6] = struct.pack("<H", 2)
    fix_header_crc(data)
    path.write_bytes(bytes(data))
    with pytest.raises(FormatError, match="unsupported version"):
        imc_format.read(path)


def test_index_position_outside_file_with_valid_crc(small_file):
    path, _, _ = small_file
    data = bytearray(path.read_bytes())
    data[32:40] = struct.pack("<Q", 2**50)
    fix_header_crc(data)
    path.write_bytes(bytes(data))
    with pytest.raises(FormatError, match="file size"):
        imc_format.read(path)


def test_index_entry_outside_file_with_valid_crcs(small_file):
    path, _, _ = small_file
    raw, fields, _ = parse(path)
    data = bytearray(raw)
    entry = fields[8] + 2 * INDEX_ENTRY.size
    data[entry + 8 : entry + 16] = struct.pack("<Q", 2**40)
    data[44:48] = struct.pack("<I", zlib.crc32(bytes(data[fields[8] :])))
    fix_header_crc(data)
    path.write_bytes(bytes(data))
    with pytest.raises(FormatError, match="out of bounds"):
        imc_format.read(path)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"compressor": "gzip"}, "compressor"),
        ({"block_size": 0}, "block_size"),
        ({"block_size": 2**32}, "block_size"),
        ({"order": "alphabetical"}, "unknown order"),
        ({"order": "celltype"}, "annotations"),
    ],
)
def test_compress_rejects_bad_settings(tmp_path, write_inputs, graph, kwargs, match):
    conn, neurons = write_inputs(*graph)
    out = tmp_path / "o.imc"
    with pytest.raises(InputError, match=match):
        compress(conn, neurons, out, **{"order": "original", **kwargs})
    assert not out.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_default_order_needs_annotations(tmp_path, write_inputs, graph):
    conn, neurons = write_inputs(*graph)
    with pytest.raises(InputError, match="annotations"):
        compress(conn, neurons, tmp_path / "o.imc")


def test_existing_output_is_overwritten_and_no_temp_file_remains(tmp_path, write_inputs, graph):
    conn, neurons = write_inputs(*graph)
    out = tmp_path / "o.imc"
    out.write_bytes(b"old")
    compress(conn, neurons, out, order="original")
    assert out.read_bytes()[:4] == b"IMC1"
    assert list(tmp_path.glob("*.tmp")) == []


def test_failed_write_keeps_old_file_and_removes_temp(tmp_path, small_file, monkeypatch):
    path, ids, df = small_file
    before = path.read_bytes()

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(imc_format.os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        write_file(path, ids, df, "original", 4)

    assert path.read_bytes() == before
    assert list(path.parent.glob("*.tmp")) == []


@pytest.mark.real
@pytest.mark.parametrize("compressor", COMPRESSORS)
def test_real_flywire_file(compressor, tmp_path, real_data, real_loaded, real_annotations_path):
    ids, df = real_loaded
    out = tmp_path / "fly.imc"

    start = time.perf_counter()
    compress(
        *real_data,
        out,
        order="side-class-type",
        annotations=real_annotations_path,
        block_size=1024,
        compressor=compressor,
    )
    compress_seconds = time.perf_counter() - start
    start = time.perf_counter()
    result = decompress(out)
    decompress_seconds = time.perf_counter() - start

    for column in REQUIRED_COLUMNS:
        np.testing.assert_array_equal(result[column].to_numpy(), df[column].to_numpy())

    size = out.stat().st_size
    synapses = int(df["Connectivity"].sum())
    print(
        f"\n{compressor}: {size / 1e6:.2f} MB  {8 * size / len(df):.2f} bit/connection  "
        f"{8 * size / synapses:.2f} bit/synapse  "
        f"compress {compress_seconds:.0f}s (incl. loading)  decompress {decompress_seconds:.0f}s"
    )
