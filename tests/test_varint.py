import numpy as np
import pytest
from hypothesis import given, strategies as st

from imc import FormatError
from imc.varint import decode, encode

EDGE_VALUES = [0, 127, 128, 16383, 16384, 2**40, 2**63 - 1]


def test_roundtrip_edge_values():
    values = np.array(EDGE_VALUES, dtype=np.int64)
    out = decode(encode(values))
    assert out.dtype == np.int64
    np.testing.assert_array_equal(out, values)


@pytest.mark.parametrize(
    "value, size",
    [(0, 1), (127, 1), (128, 2), (16383, 2), (16384, 3), (2**40, 6), (2**63 - 1, 9)],
)
def test_byte_length(value, size):
    assert len(encode(np.array([value], dtype=np.int64))) == size


def test_known_bytes():
    assert encode(np.array([0, 127, 128, 300], dtype=np.int64)) == bytes(
        [0x00, 0x7F, 0x80, 0x01, 0xAC, 0x02]
    )


def test_empty():
    assert encode(np.array([], dtype=np.int64)) == b""
    assert encode([]) == b""
    out = decode(b"")
    assert out.dtype == np.int64
    assert len(out) == 0


def test_accepts_unsigned_input():
    np.testing.assert_array_equal(decode(encode(np.array([5, 300], dtype=np.uint32))), [5, 300])


def test_negative_rejected():
    with pytest.raises(ValueError):
        encode(np.array([1, -1], dtype=np.int64))


def test_value_above_int64_rejected():
    with pytest.raises(ValueError):
        encode(np.array([2**63], dtype=np.uint64))


def test_truncated_data_rejected():
    full = encode(np.array([1, 300], dtype=np.int64))
    with pytest.raises(FormatError, match="truncated"):
        decode(full[:-1])


def test_overlong_group_rejected():
    with pytest.raises(FormatError, match="too long"):
        decode(bytes([0x80] * 9 + [0x01]))


@given(st.lists(st.integers(min_value=0, max_value=2**63 - 1), max_size=200))
def test_roundtrip_random(values):
    arr = np.array(values, dtype=np.int64)
    np.testing.assert_array_equal(decode(encode(arr)), arr)
