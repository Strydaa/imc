import struct
import zlib

import numpy as np
import pandas as pd

from imc import ORDERS, compute_order
from imc import format as imc_format

ID_BASE = 720575940600000000


def make_graph(n_neurons, n_edges, seed=0):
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


def make_annotations(ids, seed=0):
    """Annotation table aligned to ids (what order.read_annotations returns)."""
    rng = np.random.default_rng(seed)
    n = len(ids)

    def pick(values, nan_fraction):
        out = rng.choice(np.array(values, dtype=object), size=n)
        out[rng.random(n) < nan_fraction] = np.nan
        return out

    ann = pd.DataFrame(
        {
            "super_class": pick(["central", "optic", "sensory"], 0.05),
            "cell_class": pick(["A", "B", "C"], 0.3),
            "cell_type": pick([f"t{i}" for i in range(8)], 0.2),
            "hemibrain_type": pick([f"h{i}" for i in range(8)], 0.5),
            "side": pick(["left", "right", "center"], 0.0),
        },
        index=pd.Index(ids, name="root_id"),
    )
    for axis in "xyz":
        pos = rng.uniform(0, 5e5, size=n)
        soma = pos + rng.normal(0, 1e3, size=n)
        soma[rng.random(n) < 0.2] = np.nan
        ann[f"pos_{axis}"] = pos
        ann[f"soma_{axis}"] = soma
    unannotated = rng.random(n) < 0.05
    ann.loc[unannotated, :] = np.nan
    return ann


def write_annotation_tsv(path, ann):
    frame = ann.reset_index()
    frame["supervoxel_id"] = 1
    frame.to_csv(path, sep="\t", index=False)


HEADER = struct.Struct("<4sHBBQQIIQII12sI")
INDEX_ENTRY = struct.Struct("<QQI")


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


def expected(df, root_id):
    rows = df[df["Presynaptic_ID"] == root_id]
    return pd.DataFrame(
        {
            "post_id": rows["Postsynaptic_ID"].to_numpy(),
            "count": rows["Connectivity"].to_numpy(),
            "sign": rows["Excitatory"].to_numpy(),
        }
    )
