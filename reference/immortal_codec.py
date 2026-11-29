"""IMMORTAL Codec v0: lossless connectome (weighted directed graph) compression PoC.

Usage:  python immortal_codec.py Connectivity_783.parquet Completeness_783.csv

Lossless means: every (pre, post, synapse_count, sign) record and every neuron ID of the
INPUT TABLE is restored exactly. It says nothing about the EM images the table came from.
Requires: numpy pandas pyarrow scipy
"""
import io, lzma, struct, sys, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee

MAGIC = b"IMC0"

def varint(a):
    """LEB128: small integers take fewer bytes."""
    a = np.asarray(a, dtype=np.uint64)
    n = np.ones(len(a), dtype=np.int64)
    for k in range(1, 10):
        n += a >= (1 << (7 * k))
    start = np.cumsum(n) - n
    out = np.zeros(int(n.sum()), dtype=np.uint8)
    for k in range(int(n.max()) if len(a) else 0):
        m = n > k
        more = (n[m] > k + 1).astype(np.uint64) << np.uint64(7)
        out[start[m] + k] = ((a[m] >> np.uint64(7 * k)) & np.uint64(127)) | more
    return out.tobytes()

def unvarint(buf):
    b = np.frombuffer(buf, dtype=np.uint8)
    if len(b) == 0:
        return np.zeros(0, dtype=np.int64)
    end = b < 128
    start = np.flatnonzero(np.r_[True, end[:-1]])
    pos = np.arange(len(b)) - np.repeat(start, np.diff(np.r_[start, len(b)]))
    vals = (b & 127).astype(np.int64) << (7 * pos)
    return np.add.reduceat(vals, start)

def pack(blob):
    return lzma.compress(blob, preset=6)

def encode(ids, pre, post, count, sign, reorder=False):
    """sign is per edge (+1/-1) and must be constant per presynaptic neuron."""
    n = len(ids)
    if reorder:  # relabel neurons so that connected neurons get nearby numbers
        A = sp.csr_matrix((np.ones(len(pre), np.int8), (pre, post)), shape=(n, n))
        perm = reverse_cuthill_mckee((A + A.T).tocsr(), symmetric_mode=True).astype(np.int64)
    else:
        perm = np.arange(n, dtype=np.int64)          # new label -> old label
    rank = np.empty(n, np.int64); rank[perm] = np.arange(n)
    r, c = rank[pre], rank[post]
    o = np.lexsort((c, r)); r, c, w, s = r[o], c[o], count[o], sign[o]

    degree = np.bincount(r, minlength=n)
    first = np.r_[True, r[1:] != r[:-1]]
    gap = np.where(first, c, c - np.r_[0, c[:-1]] - 1)   # delta coding inside each row
    assert (gap >= 0).all(), "duplicate (pre, post) pairs are not supported"
    row_sign = np.ones(n, np.int8); row_sign[r] = s
    assert (row_sign[r] == s).all(), "sign differs within one presynaptic neuron"
    assert (w >= 1).all()

    streams = {
        "ids": np.asarray(ids, np.int64).tobytes(),
        "perm": varint(perm) if reorder else b"",
        "degree": varint(degree),
        "sign": np.packbits(row_sign < 0).tobytes(),
        "gap": varint(gap),
        "count": varint(w - 1),
    }
    out = io.BytesIO(); out.write(MAGIC + struct.pack("<QB", n, reorder))
    sizes = {}
    for name, raw in streams.items():
        z = pack(raw); sizes[name] = len(z)
        out.write(struct.pack("<Q", len(z))); out.write(z)
    return out.getvalue(), sizes

def decode(blob):
    f = io.BytesIO(blob); assert f.read(4) == MAGIC
    n, reorder = struct.unpack("<QB", f.read(9))
    def next_stream():
        (size,) = struct.unpack("<Q", f.read(8))
        return lzma.decompress(f.read(size))
    ids = np.frombuffer(next_stream(), np.int64)
    p = next_stream(); perm = unvarint(p) if reorder else np.arange(n)
    degree = unvarint(next_stream())
    neg = np.unpackbits(np.frombuffer(next_stream(), np.uint8), count=n).astype(bool)
    gap = unvarint(next_stream())
    w = unvarint(next_stream()) + 1
    r = np.repeat(np.arange(n), degree)
    run = np.cumsum(gap + 1)
    row_start = np.cumsum(degree) - degree
    base = np.repeat(np.r_[0, run][row_start], degree)
    c = run - base - 1
    pre, post = perm[r], perm[c]
    o = np.lexsort((post, pre))
    return ids, pre[o], post[o], w[o], np.where(neg[r], -1, 1)[o]

def main(conn_path, comp_path):
    df = pd.read_parquet(conn_path)
    ids = pd.read_csv(comp_path, index_col=0).index.values.astype(np.int64)
    pre = df.Presynaptic_Index.values.astype(np.int64)
    post = df.Postsynaptic_Index.values.astype(np.int64)
    count = df.Connectivity.values.astype(np.int64)
    sign = df.Excitatory.values.astype(np.int64)
    n, E, S = len(ids), len(pre), int(count.sum())
    # the redundant columns must be derivable, otherwise we would be silently dropping data
    assert (ids[pre] == df.Presynaptic_ID.values).all()
    assert (ids[post] == df.Postsynaptic_ID.values).all()
    assert (df["Excitatory x Connectivity"].values == sign * count).all()
    print(f"neurons={n:,}  connections={E:,}  synapses={S:,}\n")

    def report(name, size):
        print(f"{name:38s} {size/1e6:8.2f} MB  {8*size/E:6.2f} bit/connection  {8*size/S:5.2f} bit/synapse")

    report("naive COO (int64, int64, int32)", E * 20)
    report("source parquet file", len(open(conn_path, "rb").read()))
    buf = io.BytesIO()
    sp.save_npz(buf, sp.csr_matrix(((sign * count).astype(np.int16), (pre, post)), shape=(n, n)))
    report("scipy.sparse CSR .npz (no neuron IDs)", len(buf.getvalue()))

    best = None
    for reorder in (False, True):
        t = time.time(); blob, sizes = encode(ids, pre, post, count, sign, reorder); te = time.time() - t
        t = time.time(); d_ids, d_pre, d_post, d_count, d_sign = decode(blob); td = time.time() - t
        o = np.lexsort((post, pre))
        for a, b in ((d_ids, ids), (d_pre, pre[o]), (d_post, post[o]), (d_count, count[o]), (d_sign, sign[o])):
            assert np.array_equal(a, b), "round trip failed"
        name = "IMMORTAL v0" + (" + RCM reorder" if reorder else "")
        report(name, len(blob))
        print(f"    round trip OK, encode {te:.1f}s decode {td:.1f}s, streams (MB): "
              + ", ".join(f"{k}={v/1e6:.2f}" for k, v in sizes.items()))
        best = min(best or len(blob), len(blob))

    print("\nExtrapolation to human scale (1e14 synapses), optimistically using the fly bits/synapse:")
    print(f"    {8*best/S:.2f} bit/synapse x 1e14 = {best/S*1e14/1e12:,.0f} TB")
    print(f"    1 TB budget allows {8e12/1e14:.2f} bit/synapse")

if __name__ == "__main__":
    main(*sys.argv[1:3])
