#!/usr/bin/env python3
"""Parallel closeness centrality with mpi4py (source-partitioned BFS).

Design (initial report, slide 3):
  1. Rank 0 reads the edge list and builds the CSR graph.
  2. MPI Bcast replicates the CSR (offsets, nbrs) on every rank.
  3. Each rank runs one BFS per source in its cyclic slice range(rank, n, P).
     No communication happens during this phase.
  4. MPI Gatherv collects the n closeness values on rank 0.
  5. Rank 0 writes output.txt and prints the top-5 nodes and the average.

Usage:
    mpiexec -n 4 python parallel_closeness.py <edges.txt[.gz]> [--output output.txt]
            [--timings-csv results/timings.csv] [--disconnected {wf,component}]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from mpi4py import MPI

from closeness.bfs import DEFAULT_DISCONNECTED_MODE, DISCONNECTED_MODES, closeness_for_sources
from closeness.graph import NBR_DTYPE, OFFSET_DTYPE, CSRGraph, load_graph
from closeness.report import append_timing_row, summary_lines, write_output

ROOT = 0


def cyclic_counts(n: int, P: int) -> np.ndarray:
    """Number of sources in range(r, n, P) for each rank r."""
    return np.array([len(range(r, n, P)) for r in range(P)], dtype=np.int64)


def broadcast_graph(comm: MPI.Comm, graph: CSRGraph | None) -> CSRGraph:
    """Replicate the CSR arrays from ROOT to every rank (two size + two data Bcasts)."""
    rank = comm.Get_rank()
    header = np.zeros(2, dtype=np.int64)
    if rank == ROOT:
        header[:] = (graph.n, graph.num_arcs)
    comm.Bcast(header, root=ROOT)
    n, num_arcs = (int(x) for x in header)

    if rank != ROOT:
        graph = CSRGraph(ids=np.empty(0, dtype=np.int64),
                         offsets=np.empty(n + 1, dtype=OFFSET_DTYPE),
                         nbrs=np.empty(num_arcs, dtype=NBR_DTYPE))
    comm.Bcast([graph.offsets, MPI.INT64_T], root=ROOT)
    comm.Bcast([graph.nbrs, MPI.INT32_T], root=ROOT)
    return graph


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("edges", help="whitespace-separated edge list (.txt or .txt.gz)")
    parser.add_argument("--output", default="output.txt", help="default: output.txt")
    parser.add_argument("--timings-csv", help="append one timing row to this CSV (rank 0)")
    parser.add_argument("--disconnected", choices=DISCONNECTED_MODES,
                        default=DEFAULT_DISCONNECTED_MODE,
                        help="scoring for nodes that cannot reach all others "
                             f"(default: {DEFAULT_DISCONNECTED_MODE})")
    args = parser.parse_args(argv)

    comm = MPI.COMM_WORLD
    rank, P = comm.Get_rank(), comm.Get_size()

    comm.Barrier()
    t_start = MPI.Wtime()

    # 1. Rank 0 reads and builds the CSR.  Other ranks wait in the Bcast.
    graph = load_graph(args.edges) if rank == ROOT else None
    t_read = MPI.Wtime() - t_start

    # 2. Replicate the graph.
    t0 = MPI.Wtime()
    graph = broadcast_graph(comm, graph)
    t_bcast = MPI.Wtime() - t0
    n = graph.n

    # 3. Independent BFS from this rank's cyclic slice of sources.
    t0 = MPI.Wtime()
    my_sources = np.arange(rank, n, P, dtype=np.int64)
    local = closeness_for_sources(graph, my_sources, args.disconnected)
    t_compute = MPI.Wtime() - t0
    t_compute_max = comm.reduce(t_compute, op=MPI.MAX, root=ROOT)
    t_compute_min = comm.reduce(t_compute, op=MPI.MIN, root=ROOT)

    # 4. Gather all scores on rank 0 (rank r's block holds sources r, r+P, ...).
    t0 = MPI.Wtime()
    counts = cyclic_counts(n, P)
    displs = np.concatenate([[0], np.cumsum(counts)[:-1]])
    recv = np.empty(n, dtype=np.float64) if rank == ROOT else None
    comm.Gatherv(local, [recv, counts, displs, MPI.DOUBLE] if rank == ROOT else None, root=ROOT)
    t_gather = MPI.Wtime() - t0
    t_total = MPI.Wtime() - t_start

    # 5. Output on rank 0 only.
    if rank == ROOT:
        scores = np.empty(n, dtype=np.float64)
        for r in range(P):
            scores[r::P] = recv[displs[r]:displs[r] + counts[r]]

        t0 = MPI.Wtime()
        write_output(args.output, graph.ids, scores)
        t_write = MPI.Wtime() - t0

        print(f"Graph: {n} nodes, {graph.num_edges} undirected edges; P = {P} ranks")
        for line in summary_lines(graph.ids, scores):
            print(line)
        print(f"Wrote {n} scores to {args.output}")
        print(f"Time: read {t_read:.3f}s  bcast {t_bcast:.3f}s  "
              f"compute max {t_compute_max:.3f}s (min {t_compute_min:.3f}s)  "
              f"gather {t_gather:.3f}s  total {t_total:.3f}s  (+ write {t_write:.3f}s)")
        if args.timings_csv:
            append_timing_row(args.timings_csv, {
                "dataset": os.path.basename(args.edges), "mode": "mpi", "P": P,
                "n": n, "edges": graph.num_edges, "sources": n,
                "t_read": f"{t_read:.6f}", "t_bcast": f"{t_bcast:.6f}",
                "t_compute_max": f"{t_compute_max:.6f}", "t_compute_min": f"{t_compute_min:.6f}",
                "t_gather": f"{t_gather:.6f}", "t_write": f"{t_write:.6f}",
                "t_total": f"{t_total:.6f}",
            })
    return 0


if __name__ == "__main__":
    sys.exit(main())
