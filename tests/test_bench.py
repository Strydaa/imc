import json
import os
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from helpers import make_annotations, make_graph, write_annotation_tsv

import imc
from imc import bench, cli, compare

GIB = 1024**3


@pytest.fixture
def world(tmp_path, write_inputs):
    ids, df = make_graph(60, 400, seed=7)
    conn, neurons = write_inputs(ids, df)
    tsv = tmp_path / "ann.tsv"
    write_annotation_tsv(tsv, make_annotations(ids, seed=7))
    return SimpleNamespace(
        ids=ids,
        df=df,
        conn=conn,
        neurons=neurons,
        tsv=tsv,
        work=tmp_path / "work",
        results=tmp_path / "results.jsonl",
        report=tmp_path / "RESULTS.md",
        tmp=tmp_path,
    )


@pytest.fixture
def fake_memory(monkeypatch):
    monkeypatch.setattr(bench, "memory_status", lambda: {"total": 64 * GIB, "available": 48 * GIB})


@pytest.fixture
def inprocess(monkeypatch, fake_memory):
    calls = []

    def spawn(task, timeout):
        calls.append(task["key"])
        return bench.run_task(task)

    monkeypatch.setattr(bench, "spawn_worker", spawn)
    return calls


def argv(world, *extra, with_sources=True):
    base = ["bench"]
    if with_sources:
        base += [world.conn, world.neurons, "--annotations", world.tsv]
    base += [
        "--work-dir", world.work,
        "--results", world.results,
        "--report-out", world.report,
        "--block-sizes", "4,8",
        "--n-queries", "20",
    ]
    return [str(a) for a in base + list(extra)]


def run(capsys, *args):
    code = cli.main(list(args))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def stored(world, kind=None):
    records = bench.ResultStore(world.results).records()
    return [r for r in records if kind is None or r["kind"] == kind]


def test_store_roundtrip_and_truncated_tail(tmp_path):
    store = bench.ResultStore(tmp_path / "r.jsonl")
    assert store.records() == []
    store.append({"kind": "a", "key": "1", "status": "ok"})
    store.append({"kind": "a", "key": "2", "status": "failed"})
    with open(store.path, "ab") as f:
        f.write(b'{"kind": "a", "key": "3", "sta')
    assert [r["key"] for r in store.records()] == ["1", "2"]
    store.append({"kind": "a", "key": "4", "status": "ok"})
    assert [r["key"] for r in store.records()] == ["1", "2", "4"]


def test_latest_ok_ignores_failed_records(tmp_path):
    store = bench.ResultStore(tmp_path / "r.jsonl")
    store.append({"kind": "a", "key": "k", "status": "failed"})
    assert store.latest_ok("k") is None
    store.append({"kind": "a", "key": "k", "status": "ok", "v": 1})
    store.append({"kind": "a", "key": "k", "status": "ok", "v": 2})
    assert store.latest_ok("k")["v"] == 2


def test_required_free_memory_uses_guess_then_measurement_then_override():
    assert bench.required_free_bytes("compress", [], None) == int(2.0 * GIB)
    records = [
        {"kind": "compress", "status": "ok", "peak_bytes": 2 * 10**9},
        {"kind": "compress", "status": "failed", "peak_bytes": 9 * 10**9},
        {"kind": "verify", "status": "ok", "peak_bytes": 7 * 10**9},
    ]
    assert bench.required_free_bytes("compress", records, None) == int(1.3 * 2 * 10**9)
    assert bench.required_free_bytes("compress", records, 1.0) == int(1.0 * GIB)
    assert bench.required_free_bytes("competitor", records, None) == int(3.5 * GIB)


def test_low_memory_blocks_a_heavy_stage_without_side_effects(capsys, world, monkeypatch):
    monkeypatch.setattr(bench, "memory_status", lambda: {"total": 8 * GIB, "available": 1 * GIB})
    spawned = []
    monkeypatch.setattr(bench, "spawn_worker", lambda *a, **k: spawned.append(a))

    code, out, err = run(capsys, *argv(world, "--stage", "compress"))

    assert code == 2 and "running" not in out
    assert err.startswith("imc: error:") and "memory" in err and "GiB" in err
    assert spawned == []
    assert not world.results.exists()
    assert not world.work.exists()


def test_unreadable_system_memory_blocks_unless_overridden(capsys, world, monkeypatch):
    monkeypatch.setattr(bench, "memory_status", lambda: None)
    monkeypatch.setattr(bench, "spawn_worker", lambda task, timeout: bench.run_task(task))
    code, _, err = run(capsys, *argv(world, "--stage", "compress", "--only", "4:lzma"))
    assert code == 2 and "memory" in err
    code, _, err = run(
        capsys, *argv(world, "--stage", "compress", "--only", "4:lzma", "--min-free-gb", "0")
    )
    assert code == 0, err


def test_without_stage_only_prints_the_plan(capsys, world, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("a worker was started")

    monkeypatch.setattr(bench, "spawn_worker", forbidden)
    code, out, err = run(capsys, *argv(world))
    assert code == 0 and err == ""
    lines = out.splitlines()
    assert sum(line.startswith("compress ") and "pending" in line for line in lines) == 4
    assert sum(line.startswith("competitor ") and "pending" in line for line in lines) == 3
    assert any(line.startswith("query ") for line in lines)
    assert any(line.startswith("verify ") for line in lines)
    assert not world.results.exists()
    assert not world.work.exists()


def test_compress_stage_records_every_grid_task(capsys, world, inprocess):
    code, out, err = run(capsys, *argv(world, "--stage", "compress"))
    assert code == 0, err
    records = stored(world, "compress")
    assert len(records) == 4 and all(r["status"] == "ok" for r in records)
    assert {(r["block_size"], r["compressor"]) for r in records} == {
        (4, "lzma"), (4, "zstd"), (8, "lzma"), (8, "zstd"),
    }
    assert stored(world, "environment")
    for r in records:
        assert (world.work / r["file"]).stat().st_size == r["size_bytes"]
    assert "next required free" in out


def test_finished_tasks_are_skipped_on_the_next_run(capsys, world, inprocess):
    assert run(capsys, *argv(world, "--stage", "compress"))[0] == 0
    inprocess.clear()
    assert run(capsys, *argv(world, "--stage", "compress"))[0] == 0
    assert inprocess == []


def test_interrupted_stage_resumes_where_it_stopped(capsys, world, monkeypatch, fake_memory):
    calls = []

    def flaky(task, timeout):
        calls.append(task["key"])
        if len(calls) == 3:
            raise bench.WorkerError("worker killed")
        return bench.run_task(task)

    monkeypatch.setattr(bench, "spawn_worker", flaky)
    code, _, err = run(capsys, *argv(world, "--stage", "compress"))
    assert code == 2 and "worker killed" in err
    statuses = [r["status"] for r in stored(world, "compress")]
    assert statuses == ["ok", "ok", "failed"]

    calls.clear()
    monkeypatch.setattr(
        bench, "spawn_worker", lambda task, timeout: (calls.append(task["key"]), bench.run_task(task))[1]
    )
    assert run(capsys, *argv(world, "--stage", "compress"))[0] == 0
    assert len(calls) == 2
    ok = [r for r in stored(world, "compress") if r["status"] == "ok"]
    assert len({r["key"] for r in ok}) == 4


def test_only_selects_one_grid_cell(capsys, world, inprocess):
    assert run(capsys, *argv(world, "--stage", "compress", "--only", "8:zstd"))[0] == 0
    assert len(inprocess) == 1 and "B=8" in inprocess[0] and "zstd" in inprocess[0]


def test_changed_source_files_make_old_results_stale(capsys, world, inprocess):
    assert run(capsys, *argv(world, "--stage", "compress"))[0] == 0
    with open(world.tsv, "ab") as f:
        f.write(b"\n")
    code, out, _ = run(capsys, *argv(world))
    assert sum(line.startswith("compress ") and "pending" in line for line in out.splitlines()) == 4


def test_each_task_runs_in_its_own_process(capsys, world, fake_memory):
    code, _, err = run(capsys, *argv(world, "--stage", "compress", "--only", "4:lzma,8:lzma"))
    assert code == 0, err
    pids = [r["pid"] for r in stored(world, "compress")]
    assert len(pids) == 2 and len(set(pids)) == 2 and os.getpid() not in pids


def test_compress_worker_output_is_identical_to_imc_compress(world, tmp_path):
    fp = bench.fingerprint({"conn": world.conn, "neurons": world.neurons, "annotations": world.tsv})
    tasks = bench.build_tasks(
        "compress", conn=world.conn, neurons=world.neurons, annotations=world.tsv,
        work_dir=world.work, block_sizes=(4, 8), files=[], fp_id=fp["id"], n_queries=20, only=None,
    )
    task = next(t for t in tasks if t["block_size"] == 8 and t["compressor"] == "zstd")
    result = bench.run_task(task)

    expected = tmp_path / "expected.imc"
    imc.compress(world.conn, world.neurons, expected, order="side-class-type",
                 annotations=world.tsv, block_size=8, compressor="zstd")
    out = world.work / result["file"]
    assert out.read_bytes() == expected.read_bytes()

    synapses = int(world.df["Connectivity"].sum())
    assert result["size_bytes"] == expected.stat().st_size
    assert result["n_neurons"] == 60 and result["n_connections"] == len(world.df)
    assert result["n_synapses"] == synapses
    assert result["bits_per_connection"] == pytest.approx(8 * result["size_bytes"] / len(world.df))
    assert result["bits_per_synapse"] == pytest.approx(8 * result["size_bytes"] / synapses)
    assert result["baseline_bytes"] <= result["peak_after_load_bytes"] <= result["peak_bytes"]
    for field in ("load_s", "order_s", "write_s"):
        assert result[field] >= 0
    assert result["pid"] == os.getpid()


def competitor_task(world, name):
    fp = bench.fingerprint({"conn": world.conn, "neurons": world.neurons})
    tasks = bench.build_tasks(
        "competitors", conn=world.conn, neurons=world.neurons, annotations=None,
        work_dir=world.work, block_sizes=(4,), files=[], fp_id=fp["id"], n_queries=20, only=None,
    )
    return next(t for t in tasks if t["name"] == name)


def source_arrays(df):
    return {
        "pre": df["Presynaptic_Index"].to_numpy(),
        "post": df["Postsynaptic_Index"].to_numpy(),
        "count": df["Connectivity"].to_numpy(),
        "sign": df["Excitatory"].to_numpy(),
    }


@pytest.mark.parametrize("name", ["parquet-zstd", "gzip-csv", "scipy-npz"])
def test_competitor_files_hold_the_same_information(world, name):
    task = competitor_task(world, name)
    result = bench.run_task(task)
    folder = world.work / result["folder"]
    on_disk = sum(p.stat().st_size for p in folder.iterdir())
    assert result["size_bytes"] == on_disk
    assert result["roundtrip_ok"] is True and result["problem"] is None
    expected = source_arrays(world.df)

    if name == "parquet-zstd":
        edges = pd.read_parquet(folder / "edges.parquet")
        ids = pd.read_parquet(folder / "ids.parquet")["root_id"].to_numpy()
        got = {k: edges[k].to_numpy() for k in expected}
    elif name == "gzip-csv":
        edges = pd.read_csv(folder / "edges.csv.gz")
        ids = pd.read_csv(folder / "ids.csv.gz")["root_id"].to_numpy()
        got = {k: edges[k].to_numpy() for k in expected}
    else:
        matrix = sp.load_npz(folder / "matrix.npz").tocoo()
        ids = np.load(folder / "ids.npz")["root_id"]
        order = np.lexsort((matrix.col, matrix.row))
        got = {
            "pre": matrix.row[order],
            "post": matrix.col[order],
            "count": np.abs(matrix.data[order]),
            "sign": np.sign(matrix.data[order]),
        }
    np.testing.assert_array_equal(ids, world.ids)
    for key, value in expected.items():
        np.testing.assert_array_equal(got[key], value)
    assert result["bits_per_connection"] == pytest.approx(8 * on_disk / len(world.df))
    assert result["baseline_bytes"] <= result["peak_after_load_bytes"] <= result["peak_bytes"]


def test_same_information_check_catches_one_changed_value():
    a = {"ids": np.arange(5), "pre": np.arange(8), "count": np.arange(8) + 1}
    assert compare.first_array_difference(a, {k: v.copy() for k, v in a.items()}) is None
    b = {k: v.copy() for k, v in a.items()}
    b["count"][5] += 1
    message = compare.first_array_difference(a, b)
    assert "count" in message and "5" in message
    c = {k: v.copy() for k, v in a.items()}
    c["pre"] = c["pre"][:-1]
    assert "pre" in compare.first_array_difference(a, c)


def test_competitors_stage_records_all_three(capsys, world, inprocess):
    code, _, err = run(capsys, *argv(world, "--stage", "competitors"))
    assert code == 0, err
    names = sorted(r["name"] for r in stored(world, "competitor"))
    assert names == ["gzip-csv", "parquet-zstd", "scipy-npz"]
    assert all(r["roundtrip_ok"] for r in stored(world, "competitor"))


def make_grid(capsys, world):
    assert run(capsys, *argv(world, "--stage", "compress"))[0] == 0


def test_query_stage_measures_every_file(capsys, world, inprocess):
    make_grid(capsys, world)
    code, _, err = run(capsys, *argv(world, "--stage", "query"))
    assert code == 0, err
    records = stored(world, "query")
    assert len(records) == 4
    for r in records:
        assert len(r["open_s"]) == 3 and r["n_queries"] == 20
        assert 0 <= r["median_s"] <= r["p95_s"] <= r["max_s"]
        assert r["baseline_bytes"] <= r["peak_after_open_bytes"] <= r["peak_bytes"]
        assert r["compressor"] in ("lzma", "zstd") and r["block_size"] in (4, 8)
        assert len(r["sha256"]) == 64
    inprocess.clear()
    assert run(capsys, *argv(world, "--stage", "query"))[0] == 0
    assert inprocess == []


def test_query_stage_without_files_says_what_to_run_first(capsys, world, inprocess):
    code, _, err = run(capsys, *argv(world, "--stage", "query"))
    assert code == 2 and "run --stage compress first" in err
    assert inprocess == []


def test_summarize_percentiles():
    times = [i / 1000 for i in range(1, 101)]
    stats = bench.summarize(times)
    assert stats["median_s"] == pytest.approx(0.0505)
    assert stats["p95_s"] == pytest.approx(0.09505)
    assert stats["max_s"] == pytest.approx(0.1)


def test_file_content_not_name_identifies_a_measurement(capsys, world, inprocess):
    make_grid(capsys, world)
    assert run(capsys, *argv(world, "--stage", "query"))[0] == 0
    original = next(world.work.glob("*.imc"))
    copy = world.tmp / "renamed_copy.imc"
    shutil.copy(original, copy)
    inprocess.clear()
    code, _, err = run(capsys, *argv(world, "--stage", "info-query", "--file", copy))
    assert code == 0, err
    assert len(inprocess) == 1 and inprocess[0].startswith("smoke|")
    smoke = stored(world, "smoke")[0]
    assert smoke["info_exit"] == 0 and smoke["query_exit"] == 0


def test_info_query_needs_a_file(capsys, world, inprocess):
    code, _, err = run(capsys, *argv(world, "--stage", "info-query"))
    assert code == 2 and "--file" in err


def test_verify_stage_confirms_every_file(capsys, world, inprocess):
    make_grid(capsys, world)
    code, _, err = run(capsys, *argv(world, "--stage", "verify"))
    assert code == 0, err
    records = stored(world, "verify")
    assert len(records) == 4 and all(r["ok"] and r["problem"] is None for r in records)
    for r in records:
        assert r["baseline_bytes"] <= r["peak_after_read_bytes"] <= r["peak_bytes"]
        assert r["read_s"] >= 0 and r["load_s"] >= 0


def test_verify_stage_reports_a_different_source_with_exit_1(capsys, world, inprocess, write_inputs):
    make_grid(capsys, world)
    ids, df = make_graph(60, 400, seed=8)
    conn, neurons = write_inputs(ids, df, subdir="other")
    other = SimpleNamespace(**{**vars(world), "conn": conn, "neurons": neurons})
    code, _, _ = run(capsys, *argv(other, "--stage", "verify"))
    assert code == 1
    records = stored(world, "verify")
    assert len(records) == 4 and not any(r["ok"] for r in records)
    assert all("differ" in r["problem"] for r in records)


def test_verify_stage_reports_a_damaged_file_with_exit_1(capsys, world, inprocess):
    make_grid(capsys, world)
    victim = sorted(world.work.glob("*.imc"))[0]
    data = bytearray(victim.read_bytes())
    data[len(data) // 2] ^= 0xFF
    victim.write_bytes(bytes(data))
    code, _, _ = run(capsys, *argv(world, "--stage", "verify"))
    assert code == 1
    verdicts = {r["ok"] for r in stored(world, "verify")}
    assert verdicts == {True, False}
    assert any("damaged" in (r["problem"] or "") for r in stored(world, "verify"))


def test_environment_probe_fills_fields_and_marks_unmeasurable_ones(monkeypatch):
    env = bench.environment()
    for key in ("cpu", "cores", "ram_total_bytes", "os", "python", "numpy", "pandas",
                "pyarrow", "scipy", "zstandard", "imc", "git_commit", "git_dirty", "env_id"):
        assert key in env
    assert env["python"] == sys.version.split()[0]

    def broken():
        raise OSError("no access")

    monkeypatch.setattr(bench, "memory_status", broken)
    env = bench.environment()
    assert env["ram_total_bytes"] == "ölçülmedi"


def test_peak_memory_is_positive_and_never_decreases():
    first = bench.peak_memory()
    block = np.ones(20_000_000)
    second = bench.peak_memory()
    del block
    assert 0 < first <= second <= bench.peak_memory()


@pytest.mark.parametrize(
    "extra, match",
    [
        (["--block-sizes", "abc"], "block"),
        (["--block-sizes", "0"], "block"),
        (["--only", "nonsense"], "only"),
    ],
)
def test_bad_bench_options_exit_2(capsys, world, extra, match):
    code, out, err = run(capsys, *argv(world, "--stage", "compress", *extra))
    assert code == 2 and match in err and out == ""


def test_bench_usage_errors(capsys, world):
    assert run(capsys, *argv(world, "--stage", "nonsense"))[0] == 2
    code, _, err = run(capsys, *argv(world, with_sources=False))
    assert code == 2 and "CONN" in err
    code, _, err = run(
        capsys, "bench", str(world.conn), str(world.neurons), "--stage", "compress",
        "--work-dir", str(world.work), "--results", str(world.results),
    )
    assert code == 2 and "annotations" in err


def test_report_option_needs_no_source_files(capsys, world):
    store = bench.ResultStore(world.results)
    store.append({"kind": "environment", "status": "ok", "env_id": "e1", "cpu": "TestCPU"})
    code, out, err = run(capsys, *argv(world, "--report", with_sources=False))
    assert code == 0, err
    assert "TestCPU" in world.report.read_text(encoding="utf-8")
    json.loads(world.results.read_text().splitlines()[0])


def test_only_accepts_a_competitor_name(capsys, world, inprocess):
    code, _, err = run(capsys, *argv(world, "--stage", "competitors", "--only", "scipy-npz"))
    assert code == 0, err
    assert len(inprocess) == 1 and inprocess[0].startswith("competitor|scipy-npz|")


def test_only_with_competitor_names_leaves_the_grid_unfiltered(capsys, world, inprocess):
    code, _, err = run(capsys, *argv(world, "--stage", "compress", "--only", "scipy-npz"))
    assert code == 0, err
    assert len(inprocess) == 4


def test_only_with_grid_pairs_leaves_competitors_unfiltered(capsys, world, inprocess):
    code, _, err = run(capsys, *argv(world, "--stage", "competitors", "--only", "4:lzma"))
    assert code == 0, err
    assert len(inprocess) == 3


def test_only_rejects_an_unknown_competitor_name(capsys, world):
    code, _, err = run(capsys, *argv(world, "--stage", "competitors", "--only", "winzip"))
    assert code == 2 and "only" in err
