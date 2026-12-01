"""Output helpers shared by the serial and (future) MPI drivers."""

from __future__ import annotations

import numpy as np


def write_output(path: str, ids: np.ndarray, scores: np.ndarray) -> None:
    """Write one ``<original_id> <closeness>`` line per node, ascending by ID."""
    order = np.argsort(ids, kind="stable")
    with open(path, "w") as fh:
        fh.write("# node_id closeness\n")
        for node_id, score in zip(ids[order].tolist(), scores[order].tolist()):
            fh.write(f"{node_id} {score:.10f}\n")


def top_k(ids: np.ndarray, scores: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
    """Highest-scoring ``k`` nodes; ties broken by smaller original ID."""
    order = np.lexsort((ids, -scores))[:k]
    return [(int(ids[i]), float(scores[i])) for i in order]


def summary_lines(ids: np.ndarray, scores: np.ndarray, k: int = 5) -> list[str]:
    lines = [f"Top {min(k, ids.size)} nodes by closeness centrality:"]
    for rank, (node_id, score) in enumerate(top_k(ids, scores, k), 1):
        lines.append(f"  {rank}. node {node_id}: {score:.10f}")
    avg = float(scores.mean()) if scores.size else 0.0
    lines.append(f"Average closeness centrality: {avg:.10f}")
    return lines


TIMING_FIELDS = ["dataset", "mode", "P", "n", "edges", "sources",
                 "t_read", "t_bcast", "t_compute_max", "t_compute_min",
                 "t_gather", "t_write", "t_total"]


def append_timing_row(path: str, row: dict) -> None:
    """Append one benchmark row to a CSV, writing the header on first use.

    ``t_total`` is wall time from start to scores-on-rank-0 (read + bcast +
    compute + gather); ``t_write`` is reported separately.
    """
    import csv
    import os

    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TIMING_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in TIMING_FIELDS})
