#!/usr/bin/env python3
"""Print graph statistics after preprocessing (undirected, deduplicated, no self-loops).

Usage: python graph_stats.py <edges.txt[.gz]> [more files...]
"""

from __future__ import annotations

import sys
import time

import numpy as np

from closeness.bfs import connected_components
from closeness.graph import load_graph, read_edge_list, build_csr


def main(paths: list[str]) -> int:
    if not paths:
        print(__doc__)
        return 2
    for path in paths:
        t0 = time.perf_counter()
        raw = read_edge_list(path)
        graph = build_csr(raw)
        t_load = time.perf_counter() - t0
        count, labels = connected_components(graph)
        sizes = np.bincount(labels)
        degrees = np.diff(graph.offsets)
        print(f"{path}")
        print(f"  raw edge lines         : {raw.shape[0]}")
        print(f"  self-loops dropped     : {int((raw[:, 0] == raw[:, 1]).sum())}")
        print(f"  nodes (n)              : {graph.n}")
        print(f"  undirected edges (m)   : {graph.num_edges}")
        print(f"  connected components   : {count}")
        print(f"  largest component      : {int(sizes.max())} nodes")
        print(f"  isolated nodes         : {int((degrees == 0).sum())}")
        print(f"  degree min/mean/max    : {int(degrees.min())} / {degrees.mean():.2f} / {int(degrees.max())}")
        print(f"  load + CSR time        : {t_load:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
