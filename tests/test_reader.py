import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from helpers import graph_case, make_annotations, make_graph, parse, write_file
from hypothesis import given, settings, strategies as st

import imc
from imc import ORDERS, FormatError, ImcError, InputError, UnknownIdError, compute_order
from imc import format as imc_format

COMPRESSORS = ("lzma", "zstd")
MEASURE_SCRIPT = Path(__file__).resolve().parent / "measure_reader.py"
MEDIAN_TARGET_SECONDS = 0.050


def expected(df, root_id):
    rows = df[df["Presynaptic_ID"] == root_id]
    return pd.DataFrame(
        {
            "post_id": rows["Postsynaptic_ID"].to_numpy(),
            "count": rows["Connectivity"].to_numpy(),
            "sign": rows["Excitatory"].to_numpy(),
        }
    )


def assert_all_neighbors(graph, ids, df):
    for root_id in ids:
        pd.testing.assert_frame_equal(graph.neighbors(root_id), expected(df, root_id))


def ranks_for(order, ids, df, annotations=None):
    perm = compute_order(
        order,
        df["Presynaptic_Index"].to_numpy(),
        df["Postsynaptic_Index"].to_numpy(),
        len(ids),
        annotations,
    )
    rank = np.empty(len(ids), dtype=np.int64)
    rank[perm] = np.arange(len(ids))
    return rank


@pytest.mark.parametrize("compressor", COMPRESSORS)
@pytest.mark.parametrize("block_size", [1, 7, 60, 1000])
@pytest.mark.parametrize("case", ["random", "no-outgoing", "single", "empty", "complete"])
def test_neighbors_match_pandas(tmp_path, case, block_size, compressor):
    ids, df = graph_case(case)
    path = write_file(tmp_path / "g.imc", ids, df, "rcm", block_size, compressor)
    with imc.open(path) as graph:
        assert_all_neighbors(graph, ids, df)


@pytest.mark.parametrize("order", ORDERS)
def test_neighbors_match_pandas_for_every_order(tmp_path, order):
    ids, df = make_graph(60, 400, seed=7)
    path = write_file(
        tmp_path / "g.imc", ids, df, order, 5, "lzma", make_annotations(ids, seed=7)
    )
    with imc.open(path) as graph:
        assert_all_neighbors(graph, ids, df)


@settings(deadline=None, max_examples=30)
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
        with imc.open(path) as graph:
            assert_all_neighbors(graph, ids, df)


def test_attributes(tmp_path):
    ids, df = make_graph(40, 300, seed=12)
    path = write_file(tmp_path / "g.imc", ids, df, "original", 5)
    with imc.open(path) as graph:
        assert graph.n_neurons == 40
        assert graph.n_connections == len(df)


def test_neuron_without_outgoing_edges(tmp_path):
    ids, df = make_graph(20, 100, seed=8)
    df = df[df["Presynaptic_Index"] < 5].reset_index(drop=True)
    path = write_file(tmp_path / "g.imc", ids, df, "original", 4)
    with imc.open(path) as graph:
        result = graph.neighbors(int(ids[10]))
    assert list(result.columns) == ["post_id", "count", "sign"]
    assert len(result) == 0
    assert all(dtype == np.int64 for dtype in result.dtypes)


def test_only_the_relevant_block_is_read_and_opened(tmp_path, monkeypatch):
    ids, df = make_graph(40, 300, seed=12)
    df = df[df["Presynaptic_Index"] < 30].reset_index(drop=True)
    block_size = 5
    path = write_file(tmp_path / "g.imc", ids, df, "rcm", block_size)
    _, _, entries = parse(path)
    rank = ranks_for("rcm", ids, df)
    has_edges = np.zeros(len(ids), dtype=bool)
    has_edges[df["Presynaptic_Index"].unique()] = True
    assert (~has_edges).any() and has_edges.any()

    reads, decompressions = [], []
    real_pread, real_decompress = imc_format._pread, imc_format._decompress

    def spy_pread(f, position, length, what):
        reads.append((position, length))
        return real_pread(f, position, length, what)

    def spy_decompress(code, data, what):
        decompressions.append(what)
        return real_decompress(code, data, what)

    with imc.open(path) as graph:
        monkeypatch.setattr(imc_format, "_pread", spy_pread)
        monkeypatch.setattr(imc_format, "_decompress", spy_decompress)
        for index in range(len(ids)):
            reads.clear()
            decompressions.clear()
            graph.neighbors(int(ids[index]))
            if has_edges[index]:
                block = rank[index] // block_size
                assert reads == [(entries[block][0], entries[block][1])]
                assert len(decompressions) == 2
            else:
                assert reads == [] and decompressions == []


def test_corrupt_block_only_breaks_its_own_neurons(tmp_path):
    ids, df = make_graph(40, 300, seed=12)
    block_size, broken_block = 5, 2
    path = write_file(tmp_path / "g.imc", ids, df, "rcm", block_size)
    raw, _, entries = parse(path)
    data = bytearray(raw)
    data[entries[broken_block][0] + entries[broken_block][1] // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    rank = ranks_for("rcm", ids, df)
    has_edges = np.zeros(len(ids), dtype=bool)
    has_edges[df["Presynaptic_Index"].unique()] = True

    broken = 0
    with imc.open(path) as graph:
        for index in range(len(ids)):
            root_id = int(ids[index])
            if rank[index] // block_size == broken_block and has_edges[index]:
                broken += 1
                with pytest.raises(FormatError, match=f"block {broken_block} CRC mismatch"):
                    graph.neighbors(root_id)
            else:
                pd.testing.assert_frame_equal(graph.neighbors(root_id), expected(df, root_id))
    assert broken > 0


@pytest.mark.parametrize(
    "section, position",
    [("header", lambda fields, entries: 20), ("global streams", lambda f, e: 64 + 5),
     ("block index", lambda fields, entries: fields[8] + 7)],
)
def test_open_checks_header_global_and_index_crc(tmp_path, section, position):
    ids, df = make_graph(30, 150, seed=3)
    path = write_file(tmp_path / "g.imc", ids, df, "original", 4)
    raw, fields, entries = parse(path)
    data = bytearray(raw)
    data[position(fields, entries)] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(FormatError, match=section.split()[0]):
        imc.open(path)


def test_failed_open_does_not_leak_the_file(tmp_path):
    ids, df = make_graph(30, 150, seed=3)
    path = write_file(tmp_path / "g.imc", ids, df, "original", 4)
    data = bytearray(path.read_bytes())
    data[20] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(FormatError):
        imc.open(path)
    path.unlink()


def test_unknown_root_id(tmp_path):
    ids, df = make_graph(30, 150, seed=3)
    path = write_file(tmp_path / "g.imc", ids, df, "original", 4)
    missing = int(ids.max()) + 1
    with imc.open(path) as graph:
        with pytest.raises(UnknownIdError, match=str(missing)):
            graph.neighbors(missing)
    assert issubclass(UnknownIdError, InputError)


@pytest.mark.parametrize("bad", ["abc", 1.5, None])
def test_root_id_must_be_an_integer(tmp_path, bad):
    ids, df = make_graph(30, 150, seed=3)
    path = write_file(tmp_path / "g.imc", ids, df, "original", 4)
    with imc.open(path) as graph:
        with pytest.raises(InputError, match="integer"):
            graph.neighbors(bad)


def test_accepts_numpy_integer_ids(tmp_path):
    ids, df = make_graph(30, 150, seed=3)
    path = write_file(tmp_path / "g.imc", ids, df, "original", 4)
    with imc.open(path) as graph:
        pd.testing.assert_frame_equal(graph.neighbors(ids[0]), expected(df, ids[0]))


def test_closed_graph_rejects_queries_and_releases_the_file(tmp_path):
    ids, df = make_graph(30, 150, seed=3)
    path = write_file(tmp_path / "g.imc", ids, df, "original", 4)
    with imc.open(path) as graph:
        pass
    with pytest.raises(ImcError, match="closed"):
        graph.neighbors(int(ids[0]))
    graph.close()
    path.unlink()
    assert not path.exists()


def test_measure_script_reports_three_increasing_points(tmp_path):
    ids, df = make_graph(40, 300, seed=12)
    path = write_file(tmp_path / "g.imc", ids, df, "original", 5)
    ids_path = tmp_path / "ids.npy"
    np.save(ids_path, ids)

    done = subprocess.run(
        [sys.executable, str(MEASURE_SCRIPT), str(path), str(ids_path)],
        capture_output=True,
        text=True,
        check=True,
    )

    report = json.loads(done.stdout)
    assert report["queries"] == 40
    assert 0 < report["baseline"] <= report["after_open"] <= report["after_queries"]


@pytest.fixture(scope="session", params=COMPRESSORS)
def real_imc(request, tmp_path_factory, real_data, real_annotations_path):
    out = tmp_path_factory.mktemp("real") / f"fly_{request.param}.imc"
    imc.compress(
        *real_data,
        out,
        order="side-class-type",
        annotations=real_annotations_path,
        block_size=1024,
        compressor=request.param,
    )
    return request.param, out


@pytest.fixture(scope="session")
def real_sample(real_loaded):
    ids, df = real_loaded
    rng = np.random.default_rng(0)
    out_degree = np.bincount(df["Presynaptic_Index"].to_numpy(), minlength=len(ids))
    groups = {
        "random": ids[rng.choice(len(ids), size=1000, replace=False)],
        "top-degree": ids[np.argsort(out_degree)[::-1][:5]],
        "no-outgoing": ids[np.flatnonzero(out_degree == 0)[:200]],
    }
    wanted = {int(i) for group in groups.values() for i in group}
    frames = {root_id: expected(df, root_id) for root_id in wanted}
    return groups, frames


@pytest.mark.real
def test_real_neighbors_match_pandas(real_imc, real_sample):
    compressor, path = real_imc
    groups, frames = real_sample
    report = []
    mismatches = 0
    with imc.open(path) as graph:
        for name, group in groups.items():
            same = 0
            for root_id in group:
                try:
                    pd.testing.assert_frame_equal(graph.neighbors(int(root_id)), frames[int(root_id)])
                    same += 1
                except AssertionError:
                    mismatches += 1
            report.append(f"{name} {same}/{len(group)}")
    print(f"\n{compressor}: identical to the pandas filter: " + ", ".join(report))
    if not len(groups["no-outgoing"]):
        print(f"{compressor}: the real data has no neuron without outgoing edges")
    assert mismatches == 0


@pytest.fixture(scope="session")
def real_timing(real_imc, real_sample):
    _, path = real_imc
    groups, _ = real_sample
    opens = []
    for _ in range(3):
        start = time.perf_counter()
        graph = imc.open(path)
        opens.append(time.perf_counter() - start)
        graph.close()
    queries = []
    with imc.open(path) as graph:
        for root_id in groups["random"]:
            start = time.perf_counter()
            graph.neighbors(int(root_id))
            queries.append(time.perf_counter() - start)
    return opens, np.array(queries)


@pytest.mark.real
def test_real_query_time_meets_the_target(real_imc, real_timing):
    compressor, path = real_imc
    opens, queries = real_timing
    median, p95 = np.percentile(queries, [50, 95])
    print(
        f"\n{compressor}: file {path.stat().st_size / 1e6:.2f} MB  "
        f"open first {opens[0] * 1e3:.0f} ms, then {opens[1] * 1e3:.0f} / {opens[2] * 1e3:.0f} ms  "
        f"query median {median * 1e3:.1f} ms  p95 {p95 * 1e3:.1f} ms  "
        f"max {queries.max() * 1e3:.1f} ms  ({len(queries)} random neurons)"
    )
    assert median < MEDIAN_TARGET_SECONDS


@pytest.mark.real
def test_real_reader_peak_memory(real_imc, real_sample, tmp_path):
    compressor, path = real_imc
    groups, _ = real_sample
    ids_path = tmp_path / "ids.npy"
    np.save(ids_path, groups["random"])

    done = subprocess.run(
        [sys.executable, str(MEASURE_SCRIPT), str(path), str(ids_path)],
        capture_output=True,
        text=True,
        check=True,
    )

    report = json.loads(done.stdout)
    mb = {key: value / 1e6 for key, value in report.items() if key != "queries"}
    print(
        f"\n{compressor}: peak working set  after imports {mb['baseline']:.0f} MB, "
        f"after open {mb['after_open']:.0f} MB (+{mb['after_open'] - mb['baseline']:.0f}), "
        f"after {report['queries']} queries {mb['after_queries']:.0f} MB "
        f"(+{mb['after_queries'] - mb['baseline']:.0f})"
    )
