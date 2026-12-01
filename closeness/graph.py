"""Edge-list loading and CSR construction.

The graph is treated as unweighted and undirected (per the initial report):
every input edge (u, v) becomes the two arcs u->v and v->u, self-loops are
dropped, and duplicate arcs are removed.

Original node IDs are mapped to dense indices 0..n-1 in ascending order of
original ID.  ``ids[i]`` is the original ID of dense node ``i`` (the reverse
mapping used when writing output).
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass

import numpy as np

# Dtypes are fixed so the MPI version can Bcast these arrays as raw buffers
# with matching datatypes on every rank.
ID_DTYPE = np.int64       # original node IDs (Twitter IDs exceed 2^31)
OFFSET_DTYPE = np.int64   # CSR row offsets, length n + 1
NBR_DTYPE = np.int32      # CSR neighbor indices, length 2 * (#undirected edges)


@dataclass
class CSRGraph:
    """Undirected, unweighted graph in compressed sparse row form.

    Neighbors of dense node ``u`` are ``nbrs[offsets[u]:offsets[u + 1]]``.
    """

    ids: np.ndarray      # (n,) original IDs, sorted ascending; may be empty on
                         # non-root MPI ranks, which never need original IDs
    offsets: np.ndarray  # (n + 1,) row pointers
    nbrs: np.ndarray     # (num_arcs,) neighbor dense indices, sorted per row

    @property
    def n(self) -> int:
        return int(self.offsets.size) - 1

    @property
    def num_arcs(self) -> int:
        return int(self.nbrs.size)

    @property
    def num_edges(self) -> int:
        """Number of distinct undirected edges (self-loops excluded)."""
        return self.num_arcs // 2


def read_edge_list(path: str) -> np.ndarray:
    """Read a whitespace-separated edge list from ``.txt`` or ``.txt.gz``.

    Lines starting with ``#`` (SNAP headers) and blank lines are ignored.
    Each remaining line must contain two integer node IDs; extra columns are
    rejected so a malformed file fails loudly instead of silently shifting.

    Returns an ``(m, 2)`` int64 array of original IDs.
    """
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as fh:
        data = fh.read()

    tokens: list[bytes] = []
    for lineno, line in enumerate(data.splitlines(), 1):
        fields = line.split()
        if not fields or fields[0].startswith(b"#"):
            continue
        if len(fields) != 2:
            raise ValueError(f"{path}:{lineno}: expected 2 node IDs, got {line!r}")
        tokens += fields
    try:
        flat = np.array(tokens, dtype=ID_DTYPE)
    except ValueError as exc:
        raise ValueError(f"{path}: non-integer node ID ({exc})") from None
    return flat.reshape(-1, 2)


def build_csr(edges: np.ndarray) -> CSRGraph:
    """Build an undirected, deduplicated CSR graph from original-ID edges.

    Nodes that appear only in self-loops are kept (as isolated nodes) because
    they are present in the input file.
    """
    edges = np.asarray(edges, dtype=ID_DTYPE).reshape(-1, 2)
    ids, dense = np.unique(edges.ravel(), return_inverse=True)
    n = ids.size
    if n > np.iinfo(NBR_DTYPE).max:
        raise ValueError(f"too many nodes for {NBR_DTYPE.__name__} indices: {n}")
    dense = dense.reshape(-1, 2).astype(np.int64)

    u, v = dense[:, 0], dense[:, 1]
    keep = u != v                      # drop self-loops
    u, v = u[keep], v[keep]

    src = np.concatenate([u, v])       # add both directions
    dst = np.concatenate([v, u])
    key = np.unique(src * n + dst)     # dedupe + sort by (src, dst); n^2 < 2^63
    src = key // n
    dst = key % n

    counts = np.bincount(src, minlength=n)
    offsets = np.zeros(n + 1, dtype=OFFSET_DTYPE)
    np.cumsum(counts, out=offsets[1:])
    nbrs = dst.astype(NBR_DTYPE)
    return CSRGraph(ids=ids.astype(ID_DTYPE), offsets=offsets, nbrs=nbrs)


def load_graph(path: str) -> CSRGraph:
    """Read an edge-list file and return its undirected CSR graph."""
    return build_csr(read_edge_list(path))
