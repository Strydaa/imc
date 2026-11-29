from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ID_BASE = 720575940600000000


def _make_graph(n_neurons, n_edges, seed=0):
    rng = np.random.default_rng(seed)
    ids = ID_BASE + rng.permutation(n_neurons * 7)[:n_neurons].astype(np.int64)
    n_edges = min(n_edges, n_neurons * n_neurons)
    keys = rng.choice(n_neurons * n_neurons, size=n_edges, replace=False)
    pre = (keys // n_neurons).astype(np.int64)
    post = (keys % n_neurons).astype(np.int64)
    sign_of_neuron = rng.choice(np.array([-1, 1], dtype=np.int64), size=n_neurons)
    conn = rng.integers(1, 51, size=n_edges).astype(np.int64)
    exc = sign_of_neuron[pre]
    df = pd.DataFrame(
        {
            "Presynaptic_ID": ids[pre],
            "Postsynaptic_ID": ids[post],
            "Presynaptic_Index": pre,
            "Postsynaptic_Index": post,
            "Connectivity": conn,
            "Excitatory": exc,
            "Excitatory x Connectivity": exc * conn,
        }
    )
    return ids, df.sort_values(["Presynaptic_Index", "Postsynaptic_Index"], ignore_index=True)


def _write_inputs(tmp_path, ids, df):
    conn_path = tmp_path / "conn.parquet"
    neurons_path = tmp_path / "neurons.csv"
    df.to_parquet(conn_path, index=False)
    pd.DataFrame({"root_id": ids, "group": "x"}).to_csv(neurons_path, index=False)
    return conn_path, neurons_path


@pytest.fixture
def make_graph():
    return _make_graph


@pytest.fixture
def write_inputs(tmp_path):
    def write(ids, df, subdir="in"):
        out = tmp_path / subdir
        out.mkdir(exist_ok=True)
        return _write_inputs(out, ids, df)

    return write


@pytest.fixture
def graph():
    return _make_graph(50, 300, seed=1)


@pytest.fixture
def real_data():
    parquets = sorted(DATA_DIR.glob("*.parquet"))
    csvs = sorted(DATA_DIR.glob("*.csv*"))
    if len(parquets) != 1 or len(csvs) != 1:
        pytest.skip(
            f"data/ needs exactly one .parquet and one .csv, found "
            f"{[p.name for p in parquets]} / {[p.name for p in csvs]}"
        )
    return parquets[0], csvs[0]
