import numpy as np
import pandas as pd
import pytest
from helpers import expected, make_graph, write_file
from hypothesis import given, settings, strategies as st

import imc
from imc import REQUIRED_COLUMNS, FormatError
from imc import format as imc_format

COMPRESSORS = ("lzma", "zstd")
BIT_FLIPS = (1, 2, 4, 8, 16, 32, 64, 128, 255)


def build(directory, compressor):
    ids, df = make_graph(12, 40, seed=1)
    path = write_file(directory / "g.imc", ids, df, "rcm", 3, compressor)
    return path, ids, df


def accepted_unchanged(path, ids, df):
    """True if the file reads back identical, False if it is rejected with FormatError.

    Any other exception, and any result that differs from the original, fails the test.
    """
    try:
        _, out_ids, out = imc_format.read(path)
    except FormatError:
        return False
    np.testing.assert_array_equal(out_ids, ids)
    pd.testing.assert_frame_equal(out, df[list(REQUIRED_COLUMNS)])
    return True


@pytest.fixture(scope="module", params=COMPRESSORS)
def small_file(request, tmp_path_factory):
    directory = tmp_path_factory.mktemp(f"corruption_{request.param}")
    path, ids, df = build(directory, request.param)
    return path, ids, df, path.read_bytes(), directory / "mutant.imc"


def test_every_byte_position_and_bit_flip_is_detected(small_file):
    path, ids, df, raw, mutant = small_file
    accepted = total = 0
    for position in range(len(raw)):
        for flip in BIT_FLIPS:
            data = bytearray(raw)
            data[position] ^= flip
            mutant.write_bytes(bytes(data))
            total += 1
            accepted += accepted_unchanged(mutant, ids, df)
    assert total == len(BIT_FLIPS) * len(raw)
    assert accepted == 0, f"{accepted} of {total} corrupted files were read without an error"


def test_reader_never_returns_a_wrong_result(small_file):
    path, ids, df, raw, mutant = small_file
    rejected_at_open = rejected_at_query = 0
    for position in range(len(raw)):
        data = bytearray(raw)
        data[position] ^= 0xFF
        mutant.write_bytes(bytes(data))
        try:
            graph = imc.open(mutant)
        except FormatError:
            rejected_at_open += 1
            continue
        with graph:
            for root_id in ids:
                try:
                    result = graph.neighbors(int(root_id))
                except FormatError:
                    rejected_at_query += 1
                    continue
                pd.testing.assert_frame_equal(result, expected(df, root_id))
    assert rejected_at_open > 0
    assert rejected_at_query > 0


def test_every_truncation_is_rejected(small_file):
    path, ids, df, raw, mutant = small_file
    for length in range(len(raw)):
        mutant.write_bytes(raw[:length])
        with pytest.raises(FormatError):
            imc_format.read(mutant)
        with pytest.raises(FormatError):
            imc.open(mutant)


@pytest.mark.parametrize("filler", [b"\x00", b"\xff", b"IMC1"])
def test_appended_bytes_are_rejected(small_file, filler):
    path, ids, df, raw, mutant = small_file
    for extra in range(1, 71):
        mutant.write_bytes(raw + (filler * extra)[:extra])
        with pytest.raises(FormatError, match="file size"):
            imc_format.read(mutant)
        with pytest.raises(FormatError, match="file size"):
            imc.open(mutant)


@settings(deadline=None, max_examples=300)
@given(
    st.lists(
        st.tuples(st.integers(0, 10**6), st.integers(0, 255)),
        min_size=1,
        max_size=4,
    )
)
def test_random_multi_byte_corruption_is_never_silently_wrong(small_file, mutations):
    path, ids, df, raw, mutant = small_file
    data = bytearray(raw)
    for position, value in mutations:
        data[position % len(raw)] = value
    mutant.write_bytes(bytes(data))
    accepted_unchanged(mutant, ids, df)
    if bytes(data) != raw:
        with pytest.raises(FormatError):
            imc_format.read(mutant)
