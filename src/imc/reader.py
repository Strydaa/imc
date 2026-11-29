import numpy as np
import pandas as pd

from imc import format as imc_format
from imc.errors import ImcError, InputError, UnknownIdError


class Graph:
    def __init__(self, f, container):
        self._f = f
        self._container = container
        n = len(container.ids)
        self._rank = np.empty(n, dtype=np.int64)
        self._rank[container.perm] = np.arange(n)
        self._edge_start = np.r_[0, np.cumsum(container.degree)]
        self._index_of = dict(zip(container.ids.tolist(), range(n)))

    @classmethod
    def open(cls, path) -> "Graph":
        f = open(path, "rb")
        try:
            return cls(f, imc_format.read_container(f))
        except BaseException:
            f.close()
            raise

    @property
    def n_neurons(self) -> int:
        return self._container.header.n

    @property
    def n_connections(self) -> int:
        return self._container.header.e

    def neighbors(self, root_id) -> pd.DataFrame:
        if self._f is None:
            raise ImcError("graph is closed")
        if isinstance(root_id, bool) or not isinstance(root_id, (int, np.integer)):
            raise InputError(f"root_id must be an integer, got {root_id!r}")
        index = self._index_of.get(int(root_id))
        if index is None:
            raise UnknownIdError(f"root_id {int(root_id)} is not in this file")

        c = self._container
        row = int(self._rank[index])
        degree = int(c.degree[row])
        if degree == 0:
            empty = np.zeros(0, dtype=np.int64)
            return pd.DataFrame({"post_id": empty, "count": empty, "sign": empty})

        block_size = c.header.block_size
        block = row // block_size
        gap, count = imc_format.read_block(self._f, c, block)
        first = int(self._edge_start[row] - self._edge_start[block * block_size])
        targets = np.cumsum(gap[first : first + degree] + 1) - 1
        old = c.perm[targets]
        order = np.argsort(old)
        return pd.DataFrame(
            {
                "post_id": c.ids[old[order]],
                "count": count[first : first + degree][order] + 1,
                "sign": np.full(degree, -1 if c.negative[row] else 1, dtype=np.int64),
            }
        )

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None

    def __enter__(self) -> "Graph":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
