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
| Next | Collect Facebook 65826 + Twitter results → plots (Dec 5) → slides (Dec 6). |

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
