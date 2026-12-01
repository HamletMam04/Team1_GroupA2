#!/usr/bin/env python3
"""Serial closeness centrality (baseline for the MPI speedup study).

Usage:
    python serial_closeness.py <edges.txt[.gz]> [--output output.txt]
                               [--disconnected {wf,component}]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from closeness.bfs import DEFAULT_DISCONNECTED_MODE, DISCONNECTED_MODES, closeness_all
from closeness.graph import load_graph
from closeness.report import append_timing_row, summary_lines, write_output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("edges", help="whitespace-separated edge list (.txt or .txt.gz)")
    parser.add_argument("--output", default="output.txt", help="default: output.txt")
    parser.add_argument("--timings-csv", help="append one timing row to this CSV")
    parser.add_argument("--disconnected", choices=DISCONNECTED_MODES,
                        default=DEFAULT_DISCONNECTED_MODE,
                        help="scoring for nodes that cannot reach all others "
                             f"(default: {DEFAULT_DISCONNECTED_MODE}); no effect on connected graphs")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    graph = load_graph(args.edges)
    t_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    scores = closeness_all(graph, args.disconnected)
    t_compute = time.perf_counter() - t0

    t0 = time.perf_counter()
    write_output(args.output, graph.ids, scores)
    t_write = time.perf_counter() - t0

    print(f"Graph: {graph.n} nodes, {graph.num_edges} undirected edges")
    for line in summary_lines(graph.ids, scores):
        print(line)
    print(f"Wrote {graph.n} scores to {args.output}")
    print(f"Time: load {t_load:.3f}s  compute {t_compute:.3f}s  write {t_write:.3f}s  "
          f"total {t_load + t_compute + t_write:.3f}s")
    if args.timings_csv:
        append_timing_row(args.timings_csv, {
            "dataset": os.path.basename(args.edges), "mode": "serial", "P": 1,
            "n": graph.n, "edges": graph.num_edges, "sources": graph.n,
            "t_read": f"{t_load:.6f}", "t_bcast": "0", "t_compute_max": f"{t_compute:.6f}",
            "t_compute_min": f"{t_compute:.6f}", "t_gather": "0", "t_write": f"{t_write:.6f}",
            "t_total": f"{t_load + t_compute:.6f}",
        })
    return 0


if __name__ == "__main__":
    sys.exit(main())
