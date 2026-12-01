"""Single-source BFS and closeness centrality over a subset of sources.

Design notes
------------
* One BFS per source, O(n + m) each.  No all-pairs distance matrix is ever
  stored: each BFS reduces its distances to ``(distance_sum, reached)`` and
  the buffers are reused for the next source.
* The BFS is level-synchronous: the whole frontier is expanded at once with
  numpy array operations instead of a per-node Python loop.  This keeps the
  algorithm a plain BFS while moving the inner loop into C.
* ``closeness_for_sources`` takes an arbitrary sequence of source indices, so
  the MPI version can pass each rank its own cyclic slice
  ``range(rank, n, P)`` and gather the results.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .graph import CSRGraph

UNVISITED = -1

# How to score nodes that cannot reach every other node.  See
# ``closeness_from_sums`` and the README for the rationale.
DISCONNECTED_MODES = ("wf", "component")
DEFAULT_DISCONNECTED_MODE = "wf"


def frontier_neighbors(offsets: np.ndarray, nbrs: np.ndarray, frontier: np.ndarray) -> np.ndarray:
    """All neighbors of all frontier nodes (with repeats), gathered in one shot.

    Position j of frontier row r maps to ``nbrs[offsets[r] + j]``.
    """
    starts = offsets[frontier]
    lengths = offsets[frontier + 1] - starts
    num = int(lengths.sum())
    if num == 0:
        return nbrs[:0]
    row_base = np.repeat(starts - (np.cumsum(lengths) - lengths), lengths)
    return nbrs[row_base + np.arange(num)]


def connected_components(graph: CSRGraph) -> tuple[int, np.ndarray]:
    """Label connected components with BFS (no NetworkX).

    Returns ``(count, labels)`` where ``labels[v]`` is the component of dense
    node ``v``, numbered 0..count-1 in order of their smallest dense index.
    """
    offsets, nbrs = graph.offsets, graph.nbrs
    labels = np.full(graph.n, -1, dtype=np.int64)
    count = 0
    for s in range(graph.n):
        if labels[s] >= 0:
            continue
        labels[s] = count
        frontier = np.array([s], dtype=np.int64)
        while frontier.size:
            cand = frontier_neighbors(offsets, nbrs, frontier)
            cand = np.unique(cand[labels[cand] < 0])
            labels[cand] = count
            frontier = cand.astype(np.int64, copy=False)
        count += 1
    return count, labels


class BFSWorkspace:
    """Reusable buffers for repeated BFS runs on one graph."""

    def __init__(self, graph: CSRGraph):
        self.offsets = graph.offsets
        self.nbrs = graph.nbrs
        n = graph.n
        # dist[v] == UNVISITED until v is discovered by the current BFS.
        self.dist = np.full(n, UNVISITED, dtype=np.int32)
        # Scratch array for O(k) de-duplication of a candidate frontier.
        self._slot = np.zeros(n, dtype=np.int64)

    def distance_sum(self, source: int) -> tuple[int, int]:
        """Run BFS from ``source``.

        Returns ``(total, reached)`` where ``total`` is the sum of shortest
        path lengths to every reachable node and ``reached`` counts reachable
        nodes *including* the source.  Unreachable nodes contribute nothing
        (their distance is never added as -1).
        """
        offsets, nbrs, dist, slot = self.offsets, self.nbrs, self.dist, self._slot
        dist.fill(UNVISITED)  # O(n) reset, within the O(n + m) BFS bound

        dist[source] = 0
        frontier = np.array([source], dtype=np.int64)
        total = 0
        reached = 1
        level = 0
        while frontier.size:
            level += 1
            cand = frontier_neighbors(offsets, nbrs, frontier)
            cand = cand[dist[cand] == UNVISITED]
            if cand.size == 0:
                break
            # De-duplicate in O(k): the last writer for each node wins, keep
            # only that occurrence.
            pos = np.arange(cand.size)
            slot[cand] = pos
            cand = cand[slot[cand] == pos]

            dist[cand] = level
            total += level * int(cand.size)
            reached += int(cand.size)
            frontier = cand.astype(np.int64, copy=False)
        return total, reached

    def distances(self, source: int) -> np.ndarray:
        """Full distance vector from ``source`` (-1 = unreachable).

        Only for testing/debugging; the centrality path never needs it.
        """
        self.distance_sum(source)
        return self.dist.copy()


def closeness_from_sums(total, reached, n: int, mode: str = DEFAULT_DISCONNECTED_MODE):
    """Convert BFS distance sums into closeness scores.

    Connected graph (``reached == n``): both modes give exactly the handout's
    definition, ``C = 1 / ((1 / (n - 1)) * sum_j d(i, j)) = (n - 1) / total``.

    Disconnected graph (the handout does not define this case).  Let
    ``r = reached - 1`` be the number of *other* nodes the source can reach:
      * ``"wf"`` (team convention, Wasserman-Faust):
        ``(r / (n - 1)) * (r / total)``.  Scales component-local closeness by
        the fraction of the graph the node can reach, so nodes in tiny
        components are not ranked above well-connected hubs.
      * ``"component"``: ``r / total``, closeness within the node's own
        component only (kept for comparison).
    Nodes that reach nothing (isolated, or ``n == 1``) score 0.0 in both modes.
    """
    if mode not in DISCONNECTED_MODES:
        raise ValueError(f"unknown disconnected mode {mode!r}; use one of {DISCONNECTED_MODES}")
    total = np.asarray(total, dtype=np.float64)
    reached = np.asarray(reached, dtype=np.float64)
    others = reached - 1.0
    out = np.zeros(np.broadcast(total, reached).shape, dtype=np.float64)
    ok = (total > 0) & (others > 0)
    out[ok] = others[ok] / total[ok]
    if mode == "wf" and n > 1:
        out[ok] *= others[ok] / (n - 1)
    return out


def bfs_sums_for_sources(graph: CSRGraph, sources: Iterable[int]):
    """Run one BFS per source; return ``(totals, reached)`` int64 arrays."""
    if isinstance(sources, np.ndarray):
        sources = sources.astype(np.int64, copy=False)
    else:
        sources = np.fromiter(sources, dtype=np.int64)
    ws = BFSWorkspace(graph)
    totals = np.empty(sources.size, dtype=np.int64)
    reached = np.empty(sources.size, dtype=np.int64)
    for k, s in enumerate(sources):
        totals[k], reached[k] = ws.distance_sum(int(s))
    return totals, reached


def closeness_for_sources(graph: CSRGraph, sources: Iterable[int],
                          mode: str = DEFAULT_DISCONNECTED_MODE) -> np.ndarray:
    """Closeness of each node in ``sources`` (dense indices), in that order.

    This is the unit of work the MPI version distributes: each rank calls it
    with its own slice of sources.
    """
    totals, reached = bfs_sums_for_sources(graph, sources)
    return closeness_from_sums(totals, reached, graph.n, mode)


def closeness_all(graph: CSRGraph, mode: str = DEFAULT_DISCONNECTED_MODE) -> np.ndarray:
    """Serial closeness centrality for every node, indexed by dense index."""
    return closeness_for_sources(graph, np.arange(graph.n), mode)
