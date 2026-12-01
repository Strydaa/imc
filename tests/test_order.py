import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

from imc import ORDERS, InputError, compute_order, read_annotations

NAN = np.nan


def is_permutation(perm, n):
    return perm.dtype == np.int64 and np.array_equal(np.sort(perm), np.arange(n))


def small_annotations():
    # neuron 3 has no annotation at all and must land in the "?" group
    return pd.DataFrame(
        {
            "super_class": ["central", "central", "central", NAN],
            "cell_class": ["A", "A", "A", NAN],
            "cell_type": ["t2", NAN, "t2", NAN],
            "hemibrain_type": [NAN, "t3", NAN, NAN],
            "side": ["right", "left", "left", NAN],
            "soma_x": [0.0, 0.0, 0.0, NAN],
            "soma_y": [0.0, 0.0, 0.0, NAN],
            "soma_z": [0.0, 0.0, 0.0, NAN],
            "pos_x": [0.0, 0.0, 0.0, NAN],
            "pos_y": [0.0, 0.0, 0.0, NAN],
            "pos_z": [0.0, 0.0, 0.0, NAN],
        }
    )


EDGES = (np.array([0, 1, 2], dtype=np.int64), np.array([1, 2, 3], dtype=np.int64))


@pytest.mark.parametrize("name", ORDERS)
def test_every_order_is_a_permutation(name, make_graph, annotations_for):
    ids, df = make_graph(60, 400, seed=2)
    perm = compute_order(
        name,
        df["Presynaptic_Index"].to_numpy(),
        df["Postsynaptic_Index"].to_numpy(),
        len(ids),
        annotations_for(ids, seed=2),
    )
    assert is_permutation(perm, len(ids))


@pytest.mark.parametrize("name", ORDERS)
def test_deterministic(name, make_graph, annotations_for):
    ids, df = make_graph(60, 400, seed=2)
    args = (
        df["Presynaptic_Index"].to_numpy(),
        df["Postsynaptic_Index"].to_numpy(),
        len(ids),
        annotations_for(ids, seed=2),
    )
    np.testing.assert_array_equal(compute_order(name, *args), compute_order(name, *args))


def test_original_is_identity():
    np.testing.assert_array_equal(compute_order("original", *EDGES, 4), np.arange(4))


def test_rcm_matches_scipy(make_graph):
    ids, df = make_graph(40, 150, seed=5)
    pre = df["Presynaptic_Index"].to_numpy()
    post = df["Postsynaptic_Index"].to_numpy()
    n = len(ids)
    a = csr_matrix((np.ones(len(pre), np.int8), (pre, post)), shape=(n, n))
    expected = reverse_cuthill_mckee((a + a.T).tocsr(), symmetric_mode=True).astype(np.int64)
    np.testing.assert_array_equal(compute_order("rcm", pre, post, n), expected)


def test_celltype_order():
    perm = compute_order("celltype", *EDGES, 4, small_annotations())
    np.testing.assert_array_equal(perm, [3, 2, 0, 1])


def test_side_class_type_order():
    perm = compute_order("side-class-type", *EDGES, 4, small_annotations())
    np.testing.assert_array_equal(perm, [3, 2, 1, 0])


def test_ties_are_broken_by_old_index():
    ann = small_annotations()
    ann.loc[:, ["cell_type", "hemibrain_type", "side"]] = ["t", NAN, "left"]
    perm = compute_order("side-class-type", *EDGES, 4, ann)
    np.testing.assert_array_equal(perm, [3, 0, 1, 2])


def test_spatial_follows_coordinate_and_prefers_soma():
    ann = small_annotations()
    ann["soma_x"] = [30.0, 10.0, NAN, 0.0]
    ann["pos_x"] = [999.0, 999.0, 20.0, NAN]
    perm = compute_order("spatial", *EDGES, 4, ann)
    np.testing.assert_array_equal(perm, [3, 1, 2, 0])


@pytest.mark.parametrize("name", ["spatial", "celltype", "side-class-type"])
def test_annotation_orders_require_annotations(name):
    with pytest.raises(InputError, match="annotations"):
        compute_order(name, *EDGES, 4)


def test_unknown_order():
    with pytest.raises(InputError, match="unknown order"):
        compute_order("alphabetical", *EDGES, 4)


def test_annotations_must_match_neuron_count():
    with pytest.raises(InputError, match="annotations"):
        compute_order("celltype", *EDGES, 5, small_annotations())


def test_annotation_missing_column():
    with pytest.raises(InputError, match="missing column"):
        compute_order("celltype", *EDGES, 4, small_annotations().drop(columns=["side"]))


def write_tsv(path, ann, extra_rows=0):
    frame = ann.reset_index()
    frame["supervoxel_id"] = 1
    for i in range(extra_rows):
        frame.loc[len(frame)] = frame.iloc[0]
        frame.loc[len(frame) - 1, "root_id"] = 42 + i
    frame.to_csv(path, sep="\t", index=False)


def test_read_annotations_aligns_to_ids(make_graph, annotations_for, tmp_path):
    ids, _ = make_graph(30, 0, seed=4)
    ann = annotations_for(ids, seed=4)
    path = tmp_path / "ann.tsv"
    write_tsv(path, ann.iloc[2:], extra_rows=2)

    out = read_annotations(path, ids)

    assert len(out) == len(ids)
    np.testing.assert_array_equal(out.index.to_numpy(), ids)
    assert out.iloc[:2]["super_class"].isna().all()
    pd.testing.assert_series_equal(
        out["side"].iloc[2:].reset_index(drop=True),
        ann["side"].iloc[2:].reset_index(drop=True),
        check_dtype=False,
        check_names=False,
    )


def test_read_annotations_drops_duplicate_root_ids(make_graph, annotations_for, tmp_path):
    ids, _ = make_graph(10, 0, seed=4)
    ann = annotations_for(ids, seed=4)
    path = tmp_path / "ann.tsv"
    frame = pd.concat([ann.reset_index(), ann.reset_index().iloc[[0]]])
    frame.to_csv(path, sep="\t", index=False)
    assert len(read_annotations(path, ids)) == 10


def test_read_annotations_missing_column(make_graph, annotations_for, tmp_path):
    ids, _ = make_graph(10, 0, seed=4)
    path = tmp_path / "ann.tsv"
    annotations_for(ids).drop(columns=["side"]).reset_index().to_csv(path, sep="\t", index=False)
    with pytest.raises(InputError, match="missing column"):
        read_annotations(path, ids)


def test_annotation_file_with_binary_garbage(tmp_path):
    path = tmp_path / "ann.tsv"
    path.write_bytes(bytes(range(256)) * 8)
    with pytest.raises(InputError):
        read_annotations(path, np.arange(3))
