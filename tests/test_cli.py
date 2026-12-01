import json
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest
from helpers import expected, make_annotations, make_graph, parse, write_annotation_tsv

import imc
from imc import ORDERS, REQUIRED_COLUMNS, cli, load
from imc import format as imc_format


class Env(NamedTuple):
    ids: np.ndarray
    df: pd.DataFrame
    conn: Path
    neurons: Path
    tsv: Path
    good: Path
    corrupt: Path
    text: Path
    tmp: Path


@pytest.fixture
def env(tmp_path, write_inputs):
    ids, df = make_graph(60, 400, seed=7)
    conn, neurons = write_inputs(ids, df)
    tsv = tmp_path / "ann.tsv"
    write_annotation_tsv(tsv, make_annotations(ids, seed=7))
    good = tmp_path / "good.imc"
    imc.compress(conn, neurons, good, order="rcm", block_size=7)
    corrupt = tmp_path / "corrupt.imc"
    data = bytearray(good.read_bytes())
    data[20] ^= 0xFF
    corrupt.write_bytes(bytes(data))
    text = tmp_path / "text.txt"
    text.write_text("this is not an imc file\n" * 20)
    return Env(ids, df, conn, neurons, tsv, good, corrupt, text, tmp_path)


def run(capsys, *args):
    code = cli.main([str(a) for a in args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def squash(text):
    return " ".join(text.split())


def top_of(df, root_id, k):
    frame = expected(df, root_id)
    order = np.argsort(-frame["count"].to_numpy(), kind="stable")[:k]
    return frame.iloc[order].reset_index(drop=True)


def test_compress_writes_file_and_reports_measured_facts(capsys, env):
    out = env.tmp / "o.imc"
    code, stdout, stderr = run(
        capsys, "compress", env.conn, env.neurons, "-o", out,
        "--order", "spatial", "--annotations", env.tsv,
        "--block-size", 7, "--compressor", "zstd",
    )
    assert code == 0 and stderr == ""
    assert out.exists()
    for fragment in ("60 neurons", f"{len(env.df)} connections", "order spatial",
                     "block size 7", "zstd"):
        assert fragment in stdout
    pd.testing.assert_frame_equal(imc.decompress(out), load(env.conn, env.neurons)[1])


def test_compress_default_order_needs_annotations(capsys, env):
    out = env.tmp / "o.imc"
    code, stdout, stderr = run(capsys, "compress", env.conn, env.neurons, "-o", out)
    assert code == 2 and stdout == ""
    assert stderr.startswith("imc: error:") and "annotations" in stderr
    assert not out.exists()


def test_info_reports_header_fields_and_says_blocks_are_not_checked(capsys, env):
    _, fields, entries = parse(env.good)
    size = env.good.stat().st_size
    code, stdout, stderr = run(capsys, "info", env.good)
    assert code == 0 and stderr == ""
    for line in (
        "format version: 1",
        "compressor: lzma",
        "order: rcm",
        "neurons: 60",
        f"connections: {len(env.df)}",
        "block size: 7",
        f"blocks: {len(entries)}",
        f"bits per connection: {8 * size / len(env.df):.2f}",
    ):
        assert line in stdout.splitlines()
    assert "block CRCs are not checked" in squash(stdout)
    assert "imc verify" in stdout


def test_info_help_says_blocks_are_not_checked(capsys):
    code, stdout, _ = run(capsys, "info", "--help")
    assert code == 0
    assert "block CRCs are not checked" in squash(stdout)
    assert "verify" in stdout


def test_decompress_roundtrip(capsys, env):
    out = env.tmp / "out.parquet"
    code, stdout, stderr = run(capsys, "decompress", env.good, "-o", out)
    assert code == 0 and stderr == ""
    pd.testing.assert_frame_equal(pd.read_parquet(out), load(env.conn, env.neurons)[1])
    assert list(pd.read_parquet(out).columns) == list(REQUIRED_COLUMNS)
    assert list(env.tmp.glob("*.tmp")) == []


def test_decompress_overwrites_existing_output(capsys, env):
    out = env.tmp / "out.parquet"
    out.write_bytes(b"old")
    assert run(capsys, "decompress", env.good, "-o", out)[0] == 0
    assert len(pd.read_parquet(out)) == len(env.df)


def test_verify_accepts_matching_source(capsys, env):
    code, stdout, stderr = run(capsys, "verify", env.good, env.conn, env.neurons)
    assert code == 0 and stderr == ""
    assert "identical" in stdout


@pytest.mark.parametrize("change", ["count", "dropped-row", "other-graph"])
def test_verify_exits_1_when_file_is_intact_but_differs_from_source(
    capsys, env, write_inputs, change
):
    ids, df = env.ids, env.df
    if change == "count":
        df = df.copy()
        df.loc[0, "Connectivity"] += 1
        df.loc[0, "Excitatory x Connectivity"] = df.loc[0, "Excitatory"] * df.loc[0, "Connectivity"]
    elif change == "dropped-row":
        df = df.iloc[1:].reset_index(drop=True)
    else:
        ids, df = make_graph(60, 400, seed=8)
    conn, neurons = write_inputs(ids, df, subdir="other")
    imc_format.read(env.good)

    code, stdout, stderr = run(capsys, "verify", env.good, conn, neurons)

    assert code == 1 and stdout == ""
    assert "does not match the source" in stderr and "intact" in stderr
    assert "CRC" not in stderr
    assert run(capsys, "info", env.good)[0] == 0


ERROR_CASES = {
    "info-missing": (lambda e: ["info", e.tmp / "nope.imc"], 2),
    "info-not-imc": (lambda e: ["info", e.text], 1),
    "info-corrupt": (lambda e: ["info", e.corrupt], 1),
    "query-unknown-id": (lambda e: ["query", e.good, 123], 2),
    "query-corrupt": (lambda e: ["query", e.corrupt, 123], 1),
    "decompress-bad-path": (
        lambda e: ["decompress", e.good, "-o", e.tmp / "nodir" / "x.parquet"],
        2,
    ),
    "decompress-corrupt": (lambda e: ["decompress", e.corrupt, "-o", e.tmp / "x.parquet"], 1),
    "compress-missing-input": (
        lambda e: ["compress", e.tmp / "nope.parquet", e.neurons, "-o", e.tmp / "o.imc",
                   "--order", "original"],
        2,
    ),
    "compress-not-parquet": (
        lambda e: ["compress", e.text, e.neurons, "-o", e.tmp / "o.imc", "--order", "original"],
        2,
    ),
    "compress-bad-block-size": (
        lambda e: ["compress", e.conn, e.neurons, "-o", e.tmp / "o.imc",
                   "--order", "original", "--block-size", 0],
        2,
    ),
    "verify-corrupt-file": (lambda e: ["verify", e.corrupt, e.conn, e.neurons], 1),
    "verify-missing-source": (lambda e: ["verify", e.good, e.tmp / "nope.parquet", e.neurons], 2),
}


@pytest.mark.parametrize("name", ERROR_CASES)
def test_errors_are_one_line_messages_with_the_right_exit_code(capsys, env, name):
    build, expected_code = ERROR_CASES[name]
    code, stdout, stderr = run(capsys, *build(env))
    assert code == expected_code
    assert stdout == ""
    assert stderr.startswith("imc: error:")
    assert "Traceback" not in stderr
    assert len(stderr.strip().splitlines()) == 1
    assert not (env.tmp / "o.imc").exists()
    assert not (env.tmp / "x.parquet").exists()


def test_corrupt_file_message_names_the_problem(capsys, env):
    code, _, stderr = run(capsys, "verify", env.corrupt, env.conn, env.neurons)
    assert code == 1 and "CRC" in stderr


def test_info_on_a_non_imc_file_says_so(capsys, env):
    _, _, stderr = run(capsys, "info", env.text)
    assert "not an IMC file" in stderr


def test_query_text_output(capsys, env):
    root_id = int(env.df["Presynaptic_ID"].iloc[0])
    frame = expected(env.df, root_id)
    code, stdout, stderr = run(capsys, "query", env.good, root_id, "--top", 3)
    assert code == 0 and stderr == ""
    lines = stdout.splitlines()
    sign = int(frame["sign"].iloc[0])
    assert lines[0].startswith(
        f"root_id {root_id}: {len(frame)} outputs, {int(frame['count'].sum())} synapses, "
        f"sign {sign:+d}"
    )
    rows = [line.split() for line in lines[2:]]
    shown = top_of(env.df, root_id, 3)
    assert [int(r[0]) for r in rows] == shown["post_id"].tolist()
    assert [int(r[1]) for r in rows] == shown["count"].tolist()
    assert [int(r[2]) for r in rows] == shown["sign"].tolist()


def test_query_default_shows_at_most_twenty(capsys, env):
    root_id = int(env.df["Presynaptic_ID"].value_counts().index[0])
    k = min(20, len(expected(env.df, root_id)))
    _, stdout, _ = run(capsys, "query", env.good, root_id)
    assert len(stdout.splitlines()) == 2 + k


def test_query_json(capsys, env):
    root_id = int(env.df["Presynaptic_ID"].iloc[0])
    frame = expected(env.df, root_id)
    code, stdout, stderr = run(capsys, "query", env.good, root_id, "--top", 4, "--json")
    assert code == 0 and stderr == ""
    payload = json.loads(stdout)
    assert payload["root_id"] == root_id
    assert payload["n_outputs"] == len(frame)
    assert payload["n_synapses"] == int(frame["count"].sum())
    shown = top_of(env.df, root_id, 4)
    assert payload["neighbors"] == [
        {"post_id": int(a), "count": int(b), "sign": int(c)}
        for a, b, c in zip(shown["post_id"], shown["count"], shown["sign"])
    ]


def test_query_neuron_without_outputs(capsys, tmp_path, write_inputs):
    ids, df = make_graph(20, 100, seed=8)
    df = df[df["Presynaptic_Index"] < 5].reset_index(drop=True)
    conn, neurons = write_inputs(ids, df)
    path = tmp_path / "g.imc"
    imc.compress(conn, neurons, path, order="original", block_size=4)

    code, stdout, _ = run(capsys, "query", path, int(ids[10]))
    assert code == 0 and "0 outputs" in stdout

    code, stdout, _ = run(capsys, "query", path, int(ids[10]), "--json")
    payload = json.loads(stdout)
    assert code == 0 and payload["n_outputs"] == 0 and payload["neighbors"] == []


@pytest.mark.parametrize("args", [["query", "FILE", "abc"], ["query", "FILE", "1", "--top", "0"]])
def test_query_usage_errors_exit_2(capsys, env, args):
    code, stdout, stderr = run(capsys, *[env.good if a == "FILE" else a for a in args])
    assert code == 2 and stdout == ""
    assert "error" in stderr and "Traceback" not in stderr


def test_usage_errors(capsys, env):
    assert run(capsys)[0] == 2
    assert run(capsys, "frobnicate", env.conn, env.neurons)[0] == 2
    assert run(capsys, "decompress", env.good)[0] == 2
    code, stdout, _ = run(capsys, "--help")
    assert code == 0
    for command in ("compress", "decompress", "verify", "info", "query"):
        assert command in stdout


def test_unexpected_exception_is_one_line_unless_debug(capsys, env, monkeypatch):
    def boom(args):
        raise RuntimeError("boom")

    monkeypatch.setattr(cli, "cmd_info", boom)
    code, stdout, stderr = run(capsys, "info", env.good)
    assert code == 2 and stdout == ""
    assert stderr.startswith("imc: error: unexpected error (RuntimeError): boom")
    assert "Traceback" not in stderr

    monkeypatch.setenv("IMC_DEBUG", "1")
    with pytest.raises(RuntimeError, match="boom"):
        cli.main(["info", str(env.good)])


def test_subprocess_exit_code_and_no_traceback(tmp_path):
    done = subprocess.run(
        [sys.executable, "-m", "imc.cli", "info", str(tmp_path / "nope.imc")],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 2
    assert done.stderr.startswith("imc: error:")
    assert "Traceback" not in done.stderr


def test_orders_are_all_accepted_on_the_command_line(capsys, env):
    for order in ORDERS:
        out = env.tmp / f"{order}.imc"
        code, _, stderr = run(
            capsys, "compress", env.conn, env.neurons, "-o", out,
            "--order", order, "--annotations", env.tsv, "--block-size", 9,
        )
        assert code == 0, stderr
