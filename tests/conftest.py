from pathlib import Path

import pandas as pd
import pytest
from helpers import make_annotations, make_graph as _make_graph

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ANNOTATIONS_TSV = DATA_DIR / "Supplemental_file1_neuron_annotations.tsv"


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
def annotations_for():
    return make_annotations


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


@pytest.fixture(scope="session")
def real_data():
    parquets = sorted(DATA_DIR.glob("*.parquet"))
    csvs = sorted(DATA_DIR.glob("*.csv*"))
    if len(parquets) != 1 or len(csvs) != 1:
        pytest.skip(
            f"data/ needs exactly one .parquet and one .csv, found "
            f"{[p.name for p in parquets]} / {[p.name for p in csvs]}"
        )
    return parquets[0], csvs[0]


@pytest.fixture(scope="session")
def real_loaded(real_data):
    from imc.io import load

    return load(*real_data)


@pytest.fixture(scope="session")
def real_annotations(real_loaded):
    if not ANNOTATIONS_TSV.exists():
        pytest.skip(f"{ANNOTATIONS_TSV.name} not in data/")
    from imc.order import read_annotations

    return read_annotations(ANNOTATIONS_TSV, real_loaded[0])


@pytest.fixture(scope="session")
def real_annotations_path():
    if not ANNOTATIONS_TSV.exists():
        pytest.skip(f"{ANNOTATIONS_TSV.name} not in data/")
    return ANNOTATIONS_TSV
