#!/usr/bin/env python3
"""Make the performance-study figures and tables from benchmark timing CSVs.

Usage:
    python plot_results.py --facebook results/facebook_combined_65826 \
                           --twitter  results/twitter_combined_65827 \
                           --unpinned results/facebook_combined_65823 \
                           --out results/plots

Writes PNGs (runtime, speedup, efficiency, cost, pinning) and results_table.md.
All values are medians over the repetitions in each timings.csv.
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference palette (dataviz skill), slots 1-2; validated: CVD dE 26.6, normal dE 35.2.
# Orange is < 3:1 on white, so every series is also direct-labeled and has its own marker.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
STYLE = {"Facebook": dict(color=BLUE, marker="o"), "Twitter": dict(color=ORANGE, marker="s")}
PS = [1, 4, 8, 16, 32]
PHYSICAL_CORES = 16

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.titlecolor": TEXT,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "figure.dpi": 150, "savefig.bbox": "tight",
    "lines.linewidth": 2, "lines.markersize": 8,
})


def load(result_dir: str) -> dict:
    """Median timings per (mode, P) from <dir>/timings.csv."""
    groups = defaultdict(lambda: defaultdict(list))
    with open(os.path.join(result_dir, "timings.csv")) as fh:
        for row in csv.DictReader(fh):
            key = "serial" if row["mode"] == "serial" else int(row["P"])
            for f in ("t_total", "t_compute_max", "t_compute_min", "t_read", "t_bcast", "t_gather"):
                groups[key][f].append(float(row[f]))
    med = {k: {f: statistics.median(v) for f, v in d.items()} | {"runs": len(d["t_total"])}
           for k, d in groups.items()}
    ts = med["serial"]["t_total"]
    for P in PS:
        if P in med:
            m = med[P]
            m["speedup"] = ts / m["t_total"]
            m["efficiency"] = m["speedup"] / P
            m["cost"] = P * m["t_total"]
            m["speedup_compute"] = med["serial"]["t_compute_max"] / m["t_compute_max"]
    return med


def setup_x(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(PS, [str(p) for p in PS])
    ax.minorticks_off()
    ax.set_xlabel("MPI ranks (P)")


def cores_marker(ax, ytext, va="top"):
    ax.axvline(PHYSICAL_CORES, color=REF, linewidth=1, linestyle=":")
    ax.text(PHYSICAL_CORES / 1.05, ytext, "16 physical cores →\nP = 32 uses hyperthreads",
            color=TEXT_2, fontsize=9, va=va, ha="right")


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(8, dy), textcoords="offset points",
                color=TEXT, fontsize=10, va="center")


def fig_runtime(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (name, med) in zip(axes, data.items()):
        ys = [med[P]["t_total"] for P in PS]
        ax.plot(PS, ys, **STYLE[name])
        ax.axhline(med["serial"]["t_total"], color=REF, linestyle="--", linewidth=1.2)
        ax.text(32, med["serial"]["t_total"], f"serial {fmt_s(med['serial']['t_total'])}",
                color=TEXT_2, fontsize=9, va="bottom", ha="right")
        for P, y in zip(PS, ys):
            if P == 1:
                ax.annotate(f"P=1: {fmt_s(y)}", (P, y), xytext=(10, -4), textcoords="offset points",
                            ha="left", va="top", color=TEXT, fontsize=9)
            elif P in (16, 32):
                ax.annotate(fmt_s(y), (P, y), xytext=(0, 9), textcoords="offset points",
                            ha="center", color=TEXT, fontsize=9)
        setup_x(ax)
        ax.set_ylim(0, med["serial"]["t_total"] * 1.18)
        ax.set_ylabel("wall time (s), median of 3")
        ax.set_title(f"{name}: runtime")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "runtime.png"))
    plt.close(fig)


def fig_metric(data, out, key, fname, title, ylabel, ideal=None, ylim=None):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    if ideal == "linear":
        ax.plot(PS, PS, color=REF, linestyle="--", linewidth=1.2, marker=None)
        end_label(ax, 32, 32, "ideal (S = P)")
    elif ideal == "one":
        ax.axhline(1.0, color=REF, linestyle="--", linewidth=1.2)
        ax.text(32, 1.02, "ideal", color=TEXT_2, fontsize=9, va="bottom", ha="center")
    for name, med in data.items():
        ys = [med[P][key] for P in PS]
        ax.plot(PS, ys, label=name, **STYLE[name])
        end_label(ax, 32, ys[-1], f"{name} {ys[-1]:.2f}", dy=7 if name == "Twitter" else -7)
    setup_x(ax)
    if ylim:
        ax.set_ylim(*ylim)
    if ideal == "one":
        cores_marker(ax, 0.04, va="bottom")
        ax.legend(loc="lower left", frameon=False)
    else:
        cores_marker(ax, ax.get_ylim()[1] * 0.97)
        ax.legend(loc="upper left", frameon=False)
    ax.set_xlim(0.85, 70)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, fname))
    plt.close(fig)


def fig_cost(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (name, med) in zip(axes, data.items()):
        ys = [med[P]["cost"] for P in PS]
        ax.plot(PS, ys, **STYLE[name])
        ax.axhline(med["serial"]["t_total"], color=REF, linestyle="--", linewidth=1.2)
        ax.text(32, med["serial"]["t_total"] * 0.96, "cost-optimal (= serial time)",
                color=TEXT_2, fontsize=9, va="top", ha="right")
        for P, y in zip(PS, ys):
            if P in (4, 16, 32):
                ax.annotate(f"{y:,.0f}" if y >= 100 else f"{y:.1f}", (P, y),
                            xytext=(0, 9), textcoords="offset points", ha="center",
                            color=TEXT, fontsize=9)
        setup_x(ax)
        ax.set_ylim(0, max(ys) * 1.18)
        ax.set_ylabel("cost  P × T_P  (processor-seconds)")
        ax.set_title(f"{name}: cost")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cost.png"))
    plt.close(fig)


def fig_pinning(pinned, unpinned, out):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(PS, PS, color=REF, linestyle="--", linewidth=1.2)
    end_label(ax, 32, 32, "ideal")
    series = [("pinned (-bind-to core)", pinned, dict(color=BLUE, marker="o")),
              ("unpinned", unpinned, dict(color=ORANGE, marker="s"))]
    for label, med, style in series:
        ys = [med[P]["speedup"] for P in PS]
        ax.plot(PS, ys, label=label, **style)
        y16 = med[16]["speedup"]
        pinned_series = label.startswith("pinned")
        ax.annotate(f"{y16:.2f}× at P=16", (16, y16), xytext=(0, 14 if pinned_series else -18),
                    textcoords="offset points", ha="center", color=TEXT, fontsize=10)
    ax.legend(loc="upper left", frameon=False)
    setup_x(ax)
    ax.set_xlim(0.85, 70)
    ax.set_ylabel("speedup vs serial")
    ax.set_title("Facebook: effect of pinning ranks to cores", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "pinning.png"))
    plt.close(fig)


def fmt_s(t):
    return f"{t:,.0f} s" if t >= 100 else f"{t:.2f} s"


def table_md(data, unpinned):
    lines = []
    for name, med in data.items():
        s = med["serial"]
        lines += [f"### {name}", "",
                  f"Serial: {s['t_total']:.3f} s total ({s['t_compute_max']:.3f} s compute, "
                  f"{s['t_read']:.3f} s read), median of {s['runs']} runs.", "",
                  "| P | T_P total (s) | compute max / min (s) | read (s) | bcast (s) | gather (s) "
                  "| speedup | efficiency | cost P·T_P (s) | compute speedup |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for P in PS:
            m = med[P]
            lines.append(
                f"| {P} | {m['t_total']:.3f} | {m['t_compute_max']:.3f} / {m['t_compute_min']:.3f} "
                f"| {m['t_read']:.3f} | {m['t_bcast']:.4f} | {m['t_gather']:.4f} "
                f"| {m['speedup']:.2f} | {m['efficiency']:.2f} | {m['cost']:.2f} "
                f"| {m['speedup_compute']:.2f} |")
        lines.append("")
    if unpinned:
        lines += ["### Facebook, unpinned (before `-bind-to core`)", "",
                  "| P | T_P total (s) | compute max / min (s) | speedup |", "|---|---|---|---|"]
        for P in PS:
            m = unpinned[P]
            lines.append(f"| {P} | {m['t_total']:.3f} | {m['t_compute_max']:.3f} / "
                         f"{m['t_compute_min']:.3f} | {m['speedup']:.2f} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- socket mapping ---
N_NODES = {"Facebook": 4039, "Twitter": 81306}


def load_mapping(path: str, serial_total: float) -> dict:
    """Median timings per P from a mapping_check CSV (MPI rows only)."""
    groups = defaultdict(lambda: defaultdict(list))
    with open(path) as fh:
        for row in csv.DictReader(fh):
            for f in ("t_total", "t_compute_max", "t_compute_min"):
                groups[int(row["P"])][f].append(float(row[f]))
    med = {}
    for P, d in groups.items():
        m = {f: statistics.median(v) for f, v in d.items()} | {"runs": len(d["t_total"])}
        m["speedup"] = serial_total / m["t_total"]
        med[P] = m
    return med


def ranks_per_socket(P: int, placement: str) -> int:
    """CPP nodes: 2 sockets x 8 cores (x2 hyperthreads); -bind-to core."""
    if placement == "socket":
        return max(1, -(-P // 2)) if P <= 16 else 16
    return P if P <= 8 else (8 if P <= 16 else 16)


def fig_mapping(data, mapping, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, name in zip(axes, ["Facebook", "Twitter"]):
        base, mapped = data[name], mapping[name]
        ys = [base[P]["speedup"] for P in PS]
        ax.plot(PS, ys, color=ORANGE, marker="s", label="default (fill socket 0 first)")
        mp = sorted(mapped)
        my = [mapped[P]["speedup"] for P in mp]
        ax.plot(mp, my, color=BLUE, marker="o", label="-map-by socket (alternate)")
        for P in (4, 8):
            if P in mapped:
                ax.annotate(f"{mapped[P]['speedup']:.2f}×", (P, mapped[P]["speedup"]),
                            xytext=(-6, 10), textcoords="offset points", ha="right",
                            color=TEXT, fontsize=9)
                ax.annotate(f"{base[P]['speedup']:.2f}×", (P, base[P]["speedup"]),
                            xytext=(6, -14), textcoords="offset points", ha="left",
                            color=TEXT, fontsize=9)
        setup_x(ax)
        ax.set_xlim(0.85, 45)
        ax.set_ylim(0, 12)
        ax.set_ylabel("speedup vs serial")
        ax.set_title(f"{name}: rank placement")
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "mapping.png"))
    plt.close(fig)


def fig_contention(data, mapping, out, name="Twitter"):
    """Per-BFS time (fastest rank) against ranks sharing one socket, both placements."""
    n = N_NODES[name]
    serial_ms = data[name]["serial"]["t_compute_max"] / n * 1e3
    pts = [("default", P, data[name][P]) for P in PS] + \
          [("socket", P, m) for P, m in mapping[name].items()]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.axhline(serial_ms, color=REF, linestyle="--", linewidth=1.2)
    ax.text(1.0, serial_ms, f"serial {serial_ms:.0f} ms", color=TEXT_2, fontsize=9,
            va="bottom", ha="left")
    styles = {"default": dict(color=ORANGE, marker="s", label="default placement"),
              "socket": dict(color=BLUE, marker="o", label="-map-by socket")}
    seen = set()
    groups = defaultdict(list)  # (placement, x) -> [(P, y)]; points at one x share a label
    for placement, P, m in sorted(pts, key=lambda t: (t[0], t[1])):
        x = ranks_per_socket(P, placement)
        y = m["t_compute_min"] / (n // P) * 1e3
        groups[(placement, x)].append((P, y))
        st = dict(styles[placement])
        if placement in seen:
            st.pop("label")
        seen.add(placement)
        ax.plot([x], [y], linestyle="none", markersize=9, **st)
    for (placement, x), members in groups.items():
        y = statistics.mean(v for _, v in members)
        text = "P=" + ", ".join(str(P) for P, _ in members)
        dx = 10 if placement == "socket" else -10
        ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset points",
                    ha="left" if dx > 0 else "right", va="center", color=TEXT, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16\n(hyperthreads)"])
    ax.minorticks_off()
    ax.set_xlim(0.7, 23)
    ax.set_ylim(0, None)
    ax.set_xlabel("MPI ranks sharing one CPU socket")
    ax.set_ylabel("time per BFS, fastest rank (ms)")
    ax.set_title(f"{name}: per-BFS cost depends on ranks per socket", loc="left")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "socket_contention.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facebook", required=True)
    ap.add_argument("--twitter", required=True)
    ap.add_argument("--unpinned", help="Facebook results from before core pinning")
    ap.add_argument("--mapping", help="mapping_check results dir (facebook_/twitter_timings.csv)")
    ap.add_argument("--out", default="results/plots")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = {"Facebook": load(args.facebook), "Twitter": load(args.twitter)}
    unpinned = load(args.unpinned) if args.unpinned else None

    fig_runtime(data, args.out)
    fig_metric(data, args.out, "speedup", "speedup.png", "Speedup  S(P) = T_serial / T_P",
               "speedup", ideal="linear")
    fig_metric(data, args.out, "efficiency", "efficiency.png",
               "Efficiency  E(P) = S(P) / P", "efficiency", ideal="one", ylim=(0, 1.15))
    fig_cost(data, args.out)
    if unpinned:
        fig_pinning(data["Facebook"], unpinned, args.out)
    if args.mapping:
        mapping = {name: load_mapping(os.path.join(args.mapping, f"{name.lower()}_timings.csv"),
                                      data[name]["serial"]["t_total"])
                   for name in ("Facebook", "Twitter")}
        fig_mapping(data, mapping, args.out)
        fig_contention(data, mapping, args.out)
    with open(os.path.join(args.out, "results_table.md"), "w") as fh:
        fh.write(table_md(data, unpinned))
    print(f"wrote figures and results_table.md to {args.out}")


if __name__ == "__main__":
    main()
