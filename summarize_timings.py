#!/usr/bin/env python3
"""Summarize benchmark timings: median runtime, speedup, efficiency, cost.

Usage: python summarize_timings.py results/<run>/timings.csv [--csv summary.csv]

Definitions (initial report, slide 4), using the median over repetitions:
    T_s     serial time (serial_closeness.py; falls back to MPI P=1 if absent)
    T_P     parallel time with P ranks
    S(P)  = T_s / T_P        speedup
    E(P)  = S(P) / P         efficiency
    C(P)  = P * T_P          cost (processor-seconds)
Both "total" (read + bcast + compute + gather) and "compute" (slowest rank's
BFS phase) are reported, so communication/IO overhead is visible.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("timings_csv")
    parser.add_argument("--csv", help="also write the summary table to this CSV")
    args = parser.parse_args()

    runs = defaultdict(lambda: {"total": [], "compute": []})
    with open(args.timings_csv) as fh:
        for row in csv.DictReader(fh):
            key = (row["dataset"], row["mode"], int(row["P"]))
            runs[key]["total"].append(float(row["t_total"]))
            runs[key]["compute"].append(float(row["t_compute_max"]))

    out_rows = []
    for dataset in sorted({k[0] for k in runs}):
        base_key = (dataset, "serial", 1) if (dataset, "serial", 1) in runs else (dataset, "mpi", 1)
        if base_key not in runs:
            print(f"{dataset}: no serial or P=1 baseline; skipping speedup", file=sys.stderr)
            continue
        base_total = statistics.median(runs[base_key]["total"])
        base_comp = statistics.median(runs[base_key]["compute"])
        print(f"\n{dataset}   (baseline: {base_key[1]}, T_s = {base_total:.3f}s total, "
              f"{base_comp:.3f}s compute)")
        print(f"{'mode':>6} {'P':>3} {'runs':>4} {'T_P total':>10} {'T_P comp':>10} "
              f"{'speedup':>8} {'eff':>6} {'cost(P*T)':>10} {'spd comp':>9}")
        keys = sorted((k for k in runs if k[0] == dataset), key=lambda k: (k[1] != "serial", k[2]))
        for key in keys:
            total = statistics.median(runs[key]["total"])
            comp = statistics.median(runs[key]["compute"])
            P = key[2]
            speedup = base_total / total
            row = {"dataset": dataset, "mode": key[1], "P": P, "runs": len(runs[key]["total"]),
                   "T_total": total, "T_compute": comp, "speedup": speedup,
                   "efficiency": speedup / P, "cost": P * total,
                   "speedup_compute": base_comp / comp if comp > 0 else float("nan")}
            out_rows.append(row)
            print(f"{key[1]:>6} {P:>3} {row['runs']:>4} {total:>10.3f} {comp:>10.3f} "
                  f"{speedup:>8.2f} {row['efficiency']:>6.2f} {row['cost']:>10.2f} "
                  f"{row['speedup_compute']:>9.2f}")

    if args.csv and out_rows:
        with open(args.csv, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
            writer.writeheader()
            writer.writerows(out_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
