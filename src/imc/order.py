import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

from imc.errors import InputError

ORDERS = ("original", "rcm", "spatial", "celltype", "side-class-type")

ANNOTATION_ORDERS = ("spatial", "celltype", "side-class-type")
ANNOTATION_COLUMNS = (
    "super_class",
    "cell_class",
    "cell_type",
    "hemibrain_type",
    "side",
    "soma_x",
    "soma_y",
    "soma_z",
    "pos_x",
    "pos_y",
    "pos_z",
)
MORTON_BITS = 10


def read_annotations(path, ids: np.ndarray) -> pd.DataFrame:
    header = pd.read_csv(path, sep="\t", nrows=0).columns
    missing = [c for c in ("root_id", *ANNOTATION_COLUMNS) if c not in header]
    if missing:
        raise InputError(f"{path}: missing column(s): {missing}")
    table = pd.read_csv(
        path, sep="\t", usecols=["root_id", *ANNOTATION_COLUMNS], low_memory=False
    )
    return table.drop_duplicates("root_id").set_index("root_id").reindex(ids)


def _text(annotations, column):
    return np.array(annotations[column].fillna("?").astype(str).tolist(), dtype=str)


def _morton(annotations):
    soma = annotations[["soma_x", "soma_y", "soma_z"]].to_numpy(dtype=float)
    pos = annotations[["pos_x", "pos_y", "pos_z"]].to_numpy(dtype=float)
    xyz = np.nan_to_num(np.where(np.isnan(soma), pos, soma))
    grid = (xyz - xyz.min(0)) / (np.ptp(xyz, axis=0).max() + 1e-9) * (2**MORTON_BITS - 1)
    q = grid.astype(np.int64)
    code = np.zeros(len(q), dtype=np.int64)
    for bit in range(MORTON_BITS):
        for axis in range(3):
            code |= ((q[:, axis] >> bit) & 1) << (3 * bit + axis)
    return code


def compute_order(name, pre, post, n, annotations=None) -> np.ndarray:
    if name not in ORDERS:
        raise InputError(f"unknown order {name!r}, expected one of {ORDERS}")
    if name in ANNOTATION_ORDERS:
        if annotations is None:
            raise InputError(f"order {name!r} needs annotations (pass an annotation table)")
        if len(annotations) != n:
            raise InputError(
                f"annotations have {len(annotations)} rows but there are {n} neurons"
            )
        missing = [c for c in ANNOTATION_COLUMNS if c not in annotations.columns]
        if missing:
            raise InputError(f"annotations: missing column(s): {missing}")
    if n == 0:
        return np.zeros(0, dtype=np.int64)

    if name == "original":
        return np.arange(n, dtype=np.int64)
    if name == "rcm":
        a = csr_matrix((np.ones(len(pre), np.int8), (pre, post)), shape=(n, n))
        return reverse_cuthill_mckee((a + a.T).tocsr(), symmetric_mode=True).astype(np.int64)

    morton = _morton(annotations)
    if name == "spatial":
        return np.argsort(morton, kind="stable").astype(np.int64)

    cell_type = np.where(
        annotations["cell_type"].notna().to_numpy(),
        _text(annotations, "cell_type"),
        np.where(
            annotations["hemibrain_type"].notna().to_numpy(),
            _text(annotations, "hemibrain_type"),
            "?",
        ),
    )
    side = _text(annotations, "side")
    cell_class = _text(annotations, "cell_class")
    super_class = _text(annotations, "super_class")
    if name == "celltype":
        keys = (morton, side, cell_type, cell_class, super_class)
    else:
        keys = (morton, cell_type, cell_class, super_class, side)
    return np.lexsort(keys).astype(np.int64)
