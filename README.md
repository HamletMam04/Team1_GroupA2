# Parallel Closeness Centrality with MPI

CS 4230 Social Computing, Group Assignment 2, Team 1:
Nareh Aghakian, Yervand Ovchiyan, Morgan De Vera, Harman Sekhon, Hamlet Mamikonyan.

We compute closeness centrality for every node with **one BFS per source** on an unweighted,
undirected graph. Sources are split cyclically across MPI ranks (`range(rank, n, P)`).
No NetworkX is used anywhere.

---

## Key dates and rules (from the handout)

| What | When |
|---|---|
| Initial report (≤ 5 slides) | Nov 22, **submitted** |
| Final submission: PowerPoint, source code, "compiled files" | **Dec 6** |
| Presentation (~20 min, instructor emails the slot) | **Dec 7** |

* **Anyone who misses the final presentation gets no grade for the project.**
* **Every team member** submits the same slide deck under "final submission".
* The final slides must list the **tasks each member performed** (keep track in the log below).
* Final slides must cover the design, pseudocode, data structures, time and space complexity,
  performance results (runtime, speedup, cost plots), and the serial-vs-parallel comparison.
  Flowcharts or UML are welcome.
* Rank 0 must write `output.txt` (every node's score), and print the top-5 nodes and the average.

---

## Progress log

| Date | Step |
|---|---|
| Earlier (HW 1.1) | Connected to `hpc.cpp.edu` through the CPP VPN. Set up an Anaconda env and ran Python on a compute node in the `compute` partition. Only NetworkX was confirmed in that env. |
| Nov 22 | Initial report submitted. Design: source-partitioned BFS, CSR replicated with `Bcast`, scores collected with `Gatherv`. |
| Nov 30 | Repo started (it was empty). Serial version implemented: edge-list reader (`.txt`/`.txt.gz`), ID→index mapping, undirected deduplicated CSR, reusable-buffer BFS, `output.txt`, top-5 and average. |
| Nov 30 | Tests: the 4-node path with IDs `107–3–42–9000` gives 0.5 / 0.75 / 0.75 / 0.5. 40 random graphs match a separate pure-Python Floyd–Warshall. Also star, cycle, complete graph and malformed-input cases. |
| Nov 30 | Team decided on **Wasserman–Faust** scoring for disconnected graphs (see below) and added the disconnected-graph tests. |
| Nov 30 | Downloaded both SNAP datasets and counted components after preprocessing: **each has 1 connected component**. |
| Nov 30 | MPI version implemented (`parallel_closeness.py`). It matches the serial output byte for byte on Facebook (P = 1, 2, 4) and on random disconnected graphs (P up to 6, including P > n). |
| Nov 30 | Wrote the Slurm smoke test (2 ranks) and the benchmark job (P = 1, 4, 8, 16, 32, 3 reps), plus `summarize_timings.py`. Tested locally. |
| Nov 30 | Code pushed to branch `mpi-closeness` and cloned on `hpc.cpp.edu`. Created conda env `cs4230` (conda-forge: Python 3.11, numpy 2.4.6, mpi4py 4.1.2, MPICH 4.0.3). **Smoke test job 65822 on node cn15: `mpiexec` PASSED, `srun` FAILED** (each process saw "rank 0 of 1"; conda's MPICH doesn't use Slurm's PMI). `mpiexec` is now the default launcher. CPP has no `module` command; conda works without it. |
| Nov 30 | `sinfo`: `compute` nodes have 32 CPUs / ~128 GB, no time limit, so the benchmark is pinned to one node (`--nodes=1`). Facebook benchmark submitted as job **65823**. |
| Nov 30 | **Facebook benchmark (job 65823) done.** Every P = 1–32 output matched serial. Median of 3 (s): serial 6.33; P=4 1.94 (speedup 3.26); P=8 1.26 (5.04); P=16 1.26 (5.04); P=32 0.88 (7.22). Compute-only speedup at P=32: 10.46. Results are in `results/facebook_combined_65823/` on the cluster. |
| Nov 30 | Diagnosed P=16 ≈ P=8 from the per-rank timings. Work per rank is equal (one component, so every BFS visits the whole graph), but at P=16 the slowest rank took ~0.98 s and the fastest ~0.47 s (~2×). Cause: unpinned ranks sharing hyperthreads of one core while other cores sat idle. Added `mpiexec -bind-to core` (`MPI_BIND` in `slurm/env.sh`, default `core`) and `slurm/binding_check.sbatch` to confirm the fix on CPP. |
| Nov 30 | **Binding check (job 65825, cn15) confirmed the fix.** With `-bind-to core`, rank i runs on CPUs {i, i+16} (both hyperthreads of physical core i), one rank per core. Facebook P=16, 3 runs: unpinned compute max/min 0.88–1.02 / 0.46–0.51 s, total median 1.245 s; pinned max/min 0.63–0.64 / 0.51–0.52 s, total median **0.811 s** (~35% faster; P=16 speedup ~5.0× → ~7.8×). Outputs identical. (Job 65824 was the `lscpu` check, not a benchmark; no Twitter job had been submitted yet.) |
| Nov 30 | Facebook rerun pinned: job **65826** (completed, 1 min). Twitter pinned benchmark submitted after this. |
| Nov 30 | Twitter pinned benchmark submitted: job **65827** (completed in 9 h 09 min). |
| Dec 2 | Copied results to `results/` (65823, 65826, 65827). **Every output for P = 1–32 is byte-identical to serial on both datasets.** Wrote `plot_results.py`, which generates `results/plots/` (runtime, speedup, efficiency, cost, pinning PNGs + `results_table.md`). Analyzed the per-BFS cost per rank (see "Performance results"). |
| Dec 2 | Added `MPI_MAP` to `slurm/env.sh` (`-map-by socket` spreads ranks round-robin over both sockets) and `slurm/mapping_check.sbatch` to test whether it speeds up P = 4 and 8 (it also prints the NUMA layout). |
| Dec 2 | `mapping_check` submitted as job **66816** (cn03). Layout confirmed: default placement packs P ≤ 8 onto socket 0; `-map-by socket` alternates sockets (rank 0 → CPU 0, rank 1 → CPU 8, …). Facebook rep 1: P=4 2.161 → 1.913 s (−11%), P=8 1.435 → 1.234 s (−14%), P=16 and P=32 unchanged, as predicted. |
| Dec 2 | **Job 66816 done; all 7 outputs match serial.** `-map-by socket` vs default: Twitter (1 run) P=4 1,460 → 1,376 s (−5.7%), P=8 919 → 786 s (−14.4%), P=16 475 → 470 s; Facebook (median of 3) P=4 2.161 → 1.913 s, P=8 1.435 → 1.234 s, P=16/32 unchanged. Confirms that per-BFS cost depends on ranks per socket. |
| Dec 2 | Copied the mapping timings to `results/mapping_66816/`. Added `mapping.png` (default vs socket speedup) and `socket_contention.png` (per-BFS time vs ranks per socket; the key analysis figure). Made `-map-by socket` the default in `slurm/env.sh`. |
| Dec 2 | Final slide deck drafted (21 slides, Claude artifact; exports to .pptx). Team-tasks slide left blank for the team to fill in. |
| Next | Fill in team tasks → review the slides together → export .pptx and each member submits (Dec 6) → presentation (Dec 7). |

---

## Things to remember

**Scoring convention (put this in the final report).**
The handout defines `C(v) = 1 / l̄`, with `l̄ = (1/(n−1)) Σ d(v,u)`, which is `(n−1) / Σ d(v,u)`.
It does not say what to do when some nodes are unreachable. Our convention, unless the instructor
specifies otherwise, is **Wasserman–Faust**: if `v` reaches `r` other nodes,
`C(v) = (r/(n−1)) · (r / Σ distances to those r nodes)`, and an isolated node scores 0.
Unreachable nodes are never added to the sum as −1. On a connected graph this is exactly the
handout formula. Both of our datasets are connected, so the convention does not change any result.
`--disconnected component` (`r / Σ d`) exists only for comparison.

**Dataset facts after preprocessing** (from `graph_stats.py`):

| | Facebook | Twitter |
|---|---|---|
| raw edge lines | 88,234 | 2,420,766 |
| self-loops dropped | 0 | 22 |
| nodes `n` | 4,039 | 81,306 |
| undirected edges `m` (deduplicated) | 88,234 | **1,342,296** |
| connected components | 1 | 1 |
| degree min / mean / max | 1 / 43.69 / 1045 | 1 / 33.02 / 3383 |

* The initial report says Twitter has 1,768,149 edges. That is SNAP's **directed** count. Treated
  as undirected and deduplicated, it has **1,342,296** edges. Use the undirected number in the
  final slides.
* Facebook result: top node **107** (0.4596994536), average 0.2761677636.

**Local timing reference** (MacBook, 10 cores; cluster numbers will differ):
* Facebook serial ≈ 3.3 s. It is so small that P = 16 and 32 will mostly measure overhead, which
  is worth saying in the analysis.
* Twitter ≈ 19 ms per BFS, so a full serial run takes **≈ 25 min**. It is feasible, so we can
  measure the serial baseline instead of estimating it from a sample.

**Facebook speedup notes (for the analysis slide):**
* The problem is tiny (≈ 6 s serial on CPP), so read and startup overhead (~0.15–0.3 s, not
  parallelized) caps the total speedup. Report the compute-only speedup next to it.
* Hyperthreading: only 16 physical cores per node, so P = 32 uses hyperthreads.
* P = 16 ≈ P = 8 in job 65823 was **process placement, not the algorithm**. Cyclic splitting
  gives every rank the same work, yet at P = 16 the slowest rank took ~2× the fastest because
  unpinned ranks shared hyperthreads. Fix: `mpiexec -bind-to core`. Measured in job 65825:
  slowest/fastest ratio 2.0× → 1.24×, P=16 total 1.245 s → 0.811 s. Use this before/after
  comparison on the analysis slide. The remaining ~1.2× is plausibly 2-socket memory effects.
* Job 65823 (Facebook, unpinned) is superseded by the pinned rerun. Keep it only for the
  before/after comparison.
* At P = 32 the fastest rank (~0.48 s) is no faster than at P = 16, despite half the sources.
  That's hyperthreading: two ranks per physical core.

**Initial-report slide 4 fix:** the speedup formula rendered as broken glyphs (`Tₚ / Tₚ`).
The final slides should say `S(P) = T_serial / T_P`, `E(P) = S(P)/P` and `C(P) = P · T_P`.

**Open question for the instructor:** the handout asks for "the compiled files". For Python,
confirm whether they want `.pyc` files (`python -m compileall .`) or just the source.

---

## Performance results (CPP `compute`, 1 node, pinned, median of 3)

Figures: `results/plots/` (`runtime.png`, `speedup.png`, `efficiency.png`, `cost.png`,
`pinning.png`, `mapping.png`, `socket_contention.png`). Full table: `results/plots/results_table.md`. Regenerate with:

```bash
python plot_results.py --facebook results/facebook_combined_65826 \
    --twitter results/twitter_combined_65827 --unpinned results/facebook_combined_65823 \
    --mapping results/mapping_66816
```

| P | Facebook T_P | speedup | efficiency | cost | Twitter T_P | speedup | efficiency | cost |
|---|---|---|---|---|---|---|---|---|
| serial | 6.36 s | 1.00 | 1.00 | 6.36 | 3,933 s (65.5 min) | 1.00 | 1.00 | 3,933 |
| 1 | 6.32 s | 1.01 | 1.01 | 6.32 | 3,800 s | 1.03 | 1.03 | 3,800 |
| 4 | 2.16 s | 2.94 | 0.74 | 8.65 | 1,460 s | 2.69 | 0.67 | 5,840 |
| 8 | 1.44 s | 4.43 | 0.55 | 11.48 | 919 s | 4.28 | 0.53 | 7,352 |
| 16 | 0.81 s | 7.87 | 0.49 | 12.92 | 475 s | 8.28 | 0.52 | 7,603 |
| 32 | 0.87 s | 7.33 | 0.23 | 27.77 | 383 s (6.4 min) | **10.27** | 0.32 | 12,257 |

Cost is P · T_P in processor-seconds. T_P = read + bcast + compute (slowest rank) + gather; the
`output.txt` write is reported separately.

**Program output (required by the handout):**

| | Top 5 nodes (closeness) | Average |
|---|---|---|
| Facebook | 107 (0.4597), 58 (0.3974), 428 (0.3948), 563 (0.3939), 1684 (0.3936) | 0.2761677636 |
| Twitter | 3359851 (0.4039), 115485051 (0.4018), 813286 (0.3999), 15846407 (0.3969), 15485441 (0.3816) | 0.2603324841 |

### Analysis (for the slides)

1. **Correctness:** every parallel output is byte-identical to the serial output on both datasets.
2. **Communication is negligible, as the design intended.** Twitter Bcast ≤ 0.027 s and Gatherv
   ≤ 0.0015 s, against 383–3,933 s total (< 0.01%). The only serial part is rank 0 reading and
   building the CSR (5–9 s on Twitter, ~2% of T_32).
3. **The limit is shared memory hardware, not the algorithm.** The work per rank is equal (the
   cyclic split, and every BFS covers the whole connected graph), yet per-BFS cost grows with the
   number of ranks sharing a socket:

   | Twitter | ranks per socket* | per-BFS, fastest rank | vs serial |
   |---|---|---|---|
   | serial / P=1 | 1 | 47–48 ms | 1.0× |
   | P=4 | 4 | 62 ms | 1.28× |
   | P=8 | 8 | 74 ms | 1.53× |
   | P=16 | 8 (both sockets) | 76 ms | 1.57× |
   | P=32 | 16 (hyperthreads) | 122 ms | 2.52× |

   \*Confirmed in job 66816 (cn03): NUMA node 0 = CPUs 0–7,16–23 and node 1 = CPUs 8–15,24–31.
   Default `-bind-to core` puts ranks 0–7 on CPUs 0–7, so P ≤ 8 uses **only socket 0**.
   Each rank holds its own replica of the CSR (Twitter: 10.7 MB neighbours + 0.65 MB offsets) plus
   BFS buffers, about 13 MB per rank. Ranks on a socket share its L3 cache, memory bandwidth **and
   Turbo clock** (fewer active cores per socket run at a higher frequency). We did not separate
   these with hardware counters, but clock speed alone would slow both datasets equally, and
   Twitter (bigger graph) slows more at 8 ranks/socket (1.57×) than Facebook (1.33×), so memory
   pressure is part of it. That's why 8 → 16 almost doubles speed (919 s → 475 s: a second
   socket) while 4 → 8 doesn't.
4. **Hyperthreading (P = 32):** only 16 physical cores, so P = 32 gains just 1.24× over P = 16 on
   Twitter. On Facebook it is slower than P = 16, because the ~0.3 s of fixed overhead dominates
   a 0.8 s run.
5. **Bigger problems scale better:** Twitter (65 min) reaches 10.27× and Facebook (6 s) 7.33×. The
   fixed overhead of reading and process startup matters less as the work grows.
6. **Core pinning:** before pinning, P = 16 on Facebook gave 5.04× (unpinned ranks shared
   hyperthreads). With `-bind-to core` it gives 7.87× (`pinning.png`).
7. **Cost:** never cost-optimal (P · T_P > T_serial), which follows from the memory contention
   above. Cost grows slowly from P = 8 to 16 (Twitter 7,352 → 7,603) and jumps at 32 because of
   hyperthreading.

8. **Socket mapping (job 66816) confirms point 3.** With `-bind-to core -map-by socket`, ranks
   alternate sockets instead of filling socket 0 first. Every output still matches serial.

   | | default T_P | `-map-by socket` T_P | change | speedup (default → socket) |
   |---|---|---|---|---|
   | Twitter P=4 | 1,460 s | 1,376 s | −5.7% | 2.69 → 2.86 |
   | Twitter P=8 | 919 s | 786 s | −14.4% | 4.28 → 5.00 |
   | Twitter P=16 | 475 s | 470 s | −1.1% | 8.28 → 8.37 |
   | Facebook P=4 | 2.161 s | 1.913 s | −11.5% | 2.94 → 3.32 |
   | Facebook P=8 | 1.435 s | 1.234 s | −14.0% | 4.43 → 5.15 |
   | Facebook P=16 / 32 | 0.807 / 0.868 s | 0.810 / 0.879 s | ≈ 0 | unchanged |

   (Twitter mapping numbers are from 1 run; the earlier runs varied < 1%, so this is reliable.)
   Per-BFS time on Twitter by **ranks per socket**: 1 → 47 ms, 2 → 56 ms, 4 → 62–63 ms
   (both P=4 default *and* P=8 socket-mapped), 8 → 74–76 ms, 16 hyperthreads → 122 ms.
   Same ranks per socket gives the same speed, whichever P or placement produced it.

**Possible improvements (future work slide):** socket mapping is now measured (point 8) and
should be the default placement; keep one CSR copy per node in MPI-3 shared memory
(`MPI.Win.Allocate_shared`) to shrink the cache footprint; direction-optimizing (bottom-up) BFS
to touch fewer edges per level.

---

## Setup

Local (macOS/Linux). The `mpich` wheel supplies `mpiexec`, so no system MPI is needed:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt mpich   # mpich: local only, NOT on the cluster
export PATH="$PWD/.venv/bin:$PATH"
```

Download the data (git-ignored):

```bash
mkdir -p data && cd data
curl -LO https://snap.stanford.edu/data/facebook_combined.txt.gz
curl -LO https://snap.stanford.edu/data/twitter_combined.txt.gz
```

## Run

```bash
python serial_closeness.py data/facebook_combined.txt.gz                 # writes output.txt
mpiexec -n 4 python parallel_closeness.py data/facebook_combined.txt.gz  # writes output.txt
python graph_stats.py data/*.txt.gz                                      # n, m, components
python -m unittest discover -s tests -t . -v                             # 27 tests
```

Both drivers accept `--output FILE` and `--timings-csv FILE`.
Timings are split into read, bcast, compute (slowest and fastest rank), gather and write.

## Cluster (CPP HPC, Slurm)

```bash
sbatch slurm/smoke_test.sbatch                                     # 2-rank check, ~1 min
sbatch slurm/benchmark.sbatch data/facebook_combined.txt.gz        # once smoke test passes
sbatch --time=12:00:00 slurm/benchmark.sbatch data/twitter_combined.txt.gz
python summarize_timings.py results/<run>/timings.csv              # speedup / efficiency / cost
```

Change settings with `sbatch --export=ALL,LAUNCHER=mpiexec,REPS=3,PS="1 4 8 16 32" ...`.

### Cluster checklist (verify on CPP before full jobs)

1. **Conda env name and activation.** Set `CONDA_ENV` in `slurm/env.sh` to our HW 1.1 env.
   Check whether `conda` is on PATH inside batch jobs, or needs `module load anaconda` (exact
   module name: run `module avail`).
2. **Install numpy and mpi4py** in that env. Either option works; pick one:
   * `conda install -c conda-forge numpy mpi4py mpich`. This brings its own MPI, so launch with
     **`LAUNCHER=mpiexec`** (that env's mpiexec). `srun` may not wire its ranks together.
   * Or `module load <openmpi module>`, then `pip install numpy mpi4py` (builds against the cluster
     MPI). Set `MPI_MODULE` in `slurm/env.sh`, and use `LAUNCHER=srun` with `SRUN_MPI` taken from
     `srun --mpi=list` (often `pmix` or `pmi2`).
3. **Run the smoke test.** It tries both `srun` and `mpiexec` and prints PASS/FAIL for each.
   The classic failure is every process printing `rank 0 of 1`, which means the launcher and MPI
   library don't match. Use the launcher that passes.
4. **Cores per node on `compute`** (`sinfo -p compute -o "%n %c %m"`). If one node has ≥ 32 cores,
   add `#SBATCH --nodes=1` to the benchmark so inter-node network cost doesn't mix into the
   timings. Otherwise P = 32 spans nodes; note this in the report.
5. **Partition time limit** (`sinfo -p compute -o "%l"`). The Twitter job (serial ×3 + P = 1 ×3 +
   the rest) may need about 4–8 h. Lower `REPS` or set `RUN_SERIAL=0` if the limit is short.
6. Check whether `--exclusive` is allowed, to keep other users' jobs off our nodes during timing.
7. `data/` must be on a shared filesystem (the home directory is usually shared). Only rank 0
   reads it.

---

## Code layout

| File | Purpose |
|---|---|
| `closeness/graph.py` | Read edge lists, map IDs to dense indices (`ids[i]` = original ID), build an undirected deduplicated CSR |
| `closeness/bfs.py` | `BFSWorkspace` (buffer-reusing level-synchronous BFS), `closeness_for_sources` (the per-rank unit of work), scoring, `connected_components` |
| `closeness/report.py` | `output.txt` writer, top-k, average, timing CSV |
| `serial_closeness.py` | Serial baseline |
| `parallel_closeness.py` | mpi4py version: rank 0 reads → `Bcast` CSR → cyclic BFS → `Gatherv` → rank 0 output |
| `graph_stats.py` | n, m, components, degrees after preprocessing |
| `summarize_timings.py` | Median runtime, speedup, efficiency, cost tables from the timing CSV |
| `mpi_smoke.py` | Checks imports, ranks 0..P−1 in one communicator, and Bcast/Gatherv |
| `slurm/` | `env.sh` (shared setup), `smoke_test.sbatch`, `benchmark.sbatch` |
| `tests/` | `test_serial.py` (oracle and edge cases), `test_mpi.py` (parallel = serial; skipped without MPI) |

## Design notes for the report

* **Data structures:** CSR (`offsets` int64, length n+1; `nbrs` int32, length 2m), the distance
  array (int32, length n, reused for every source), and the score array. No n×n matrix is ever
  stored.
* **BFS:** level-synchronous. Each frontier's neighbors are gathered with numpy array operations,
  and duplicates are removed in O(k) with a scratch array. It is still plain BFS, O(n + m) per
  source.
* **Complexity:** serial time O(n(n+m)). Parallel compute O(n(n+m)/P). Communication: Bcast
  O((n+m) log P) plus Gatherv O(n). Memory per rank O(n+m).
* **Load balance:** the cyclic split gives each rank ⌈n/P⌉ or ⌊n/P⌋ sources and spreads
  high-degree nodes out. The drivers record min and max compute time across ranks to show the
  imbalance.
