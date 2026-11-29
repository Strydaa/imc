"""Does knowing cell type / position shrink the connectome? 
Usage: python l2_experiment.py Connectivity_783.parquet Completeness_783.csv neuron_annotations.tsv
Part A: real files (immortal_codec, round-trip checked) with different neuron orderings.
Part B: ESTIMATED code length of a block model (adaptive arithmetic-coding cost, no file written)."""
import sys
import numpy as np, pandas as pd
from scipy.special import gammaln
import immortal_codec as ic

def adaptive_bits(counts, alphabet, a=0.5):
    """Exact cost of adaptively coding a sequence with these symbol counts (model cost included)."""
    c = counts[counts > 0].astype(float); n = c.sum()
    return (gammaln(n + a*alphabet) - gammaln(a*alphabet) - (gammaln(c + a) - gammaln(a)).sum()) / np.log(2)

def main(conn, comp, ann):
    df = pd.read_parquet(conn); ids = pd.read_csv(comp, index_col=0).index.values.astype(np.int64)
    pre, post = df.Presynaptic_Index.values.astype(np.int64), df.Postsynaptic_Index.values.astype(np.int64)
    w, s = df.Connectivity.values.astype(np.int64), df.Excitatory.values.astype(np.int64)
    n, E, S = len(ids), len(pre), int(w.sum())
    a = pd.read_csv(ann, sep="\t", low_memory=False).drop_duplicates("root_id").set_index("root_id").reindex(ids)
    print(f"neurons with annotation: {a.super_class.notna().mean():.1%}, with cell_type: {a.cell_type.notna().mean():.1%}")
    txt = lambda c: a[c].fillna("?").astype(str).values
    ctype = np.where(a.cell_type.notna(), txt("cell_type"), np.where(a.hemibrain_type.notna(), txt("hemibrain_type"), "?" ))
    pos = a[["soma_x","soma_y","soma_z"]].values.astype(float)
    alt = a[["pos_x","pos_y","pos_z"]].values.astype(float); pos = np.where(np.isnan(pos), alt, pos)
    pos = np.nan_to_num(pos)
    q = ((pos - pos.min(0)) / (np.ptp(pos, axis=0).max() + 1e-9) * 1023).astype(np.int64)
    morton = np.zeros(n, np.int64)
    for b in range(10):
        for d in range(3):
            morton |= ((q[:, d] >> b) & 1) << (3*b + d)

    orders = {
        "original order": np.arange(n),
        "spatial (Morton curve)": np.argsort(morton, kind="stable"),
        "cell type": np.lexsort((morton, txt("side"), ctype, txt("cell_class"), txt("super_class"))),
        "side > class > type": np.lexsort((morton, ctype, txt("cell_class"), txt("super_class"), txt("side"))),
    }
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee
    A = csr_matrix((np.ones(E, np.int8), (pre, post)), shape=(n, n))
    orders["RCM (previous best)"] = reverse_cuthill_mckee((A+A.T).tocsr(), symmetric_mode=True).astype(np.int64)

    print("\nA) real encoded files")
    original = ic.reverse_cuthill_mckee
    o = np.lexsort((post, pre))
    for name, perm in orders.items():
        ic.reverse_cuthill_mckee = lambda *x, _p=perm, **k: _p     # inject our ordering
        blob, sizes = ic.encode(ids, pre, post, w, s, reorder=True)
        d = ic.decode(blob)
        for x, y in zip(d, (ids, pre[o], post[o], w[o], s[o])):
            assert np.array_equal(x, y)
        print(f"  {name:26s} total {len(blob)/1e6:6.2f} MB   targets {sizes['gap']/1e6:6.2f} MB   {8*len(blob)/S:.2f} bit/synapse", flush=True)
    ic.reverse_cuthill_mckee = original

    print("\nB) block model, estimated size of the TARGETS part (compare with 'targets' above)")
    k_out = np.bincount(pre, minlength=n)
    order_saving = gammaln(k_out + 1).sum() / np.log(2)          # a row is a set: order is free
    indeg = np.bincount(post, minlength=n)
    def estimate(labels):
        _, z = np.unique(labels, return_inverse=True); B = z.max() + 1
        bits = adaptive_bits(np.bincount(z), B) if B > 1 else 0    # which block each neuron is in
        # which block each edge goes to, given the source block
        key = z[pre]*B + z[post]; uk, c = np.unique(key, return_counts=True)
        row = uk // B
        row_tot = np.bincount(row, weights=c, minlength=B)
        al = 0.05
        bits += (gammaln(row_tot + al*B) - gammaln(al*B)).sum()/np.log(2) - (gammaln(c+al) - gammaln(al)).sum()/np.log(2)
        # which neuron inside the target block (popular neurons are cheaper)
        for b_members in np.split(np.argsort(z, kind="stable"), np.cumsum(np.bincount(z))[:-1]):
            bits += adaptive_bits(indeg[b_members], len(b_members))
        return (bits - order_saving) / 8e6, B
    for name, lab in {
        "no blocks (degrees only)": np.zeros(n),
        "super_class": txt("super_class"),
        "cell_class + side": np.char.add(txt("cell_class").astype(str), txt("side").astype(str)),
        "cell_type": ctype,
        "cell_type + side": np.char.add(ctype.astype(str), txt("side").astype(str)),
    }.items():
        mb, B = estimate(lab)
        print(f"  {name:26s} {B:6d} blocks   ~{mb:6.2f} MB")

main(*sys.argv[1:4])
