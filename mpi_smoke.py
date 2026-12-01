#!/usr/bin/env python3
"""MPI environment smoke test.

Checks that numpy and mpi4py import, that the launcher started all processes
in ONE communicator (ranks 0..P-1, size == --expect), and that Bcast and
Gatherv on numpy buffers work.  Exits non-zero on any failure.

    srun -n 2 python mpi_smoke.py --expect 2
    mpiexec -n 2 python mpi_smoke.py --expect 2

Typical failure: every process prints "rank 0 of 1".  That means the launcher
and the MPI library mpi4py was built against do not match (e.g. srun without
the right --mpi plugin, or a conda MPICH launched by the system's OpenMPI).
"""

from __future__ import annotations

import argparse
import os
import socket
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expect", type=int, default=2, help="expected number of ranks")
    args = parser.parse_args()

    try:
        import numpy as np
    except ImportError as exc:
        print(f"FAIL: numpy import: {exc}", flush=True)
        return 1
    try:
        import mpi4py
        from mpi4py import MPI
    except ImportError as exc:
        print(f"FAIL: mpi4py import: {exc}", flush=True)
        return 1

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    host = socket.gethostname()
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else "n/a"
    print(f"[rank {rank} of {size}] host={host} pid={os.getpid()} "
          f"SLURM_PROCID={os.environ.get('SLURM_PROCID', '-')} cpus={cpus}", flush=True)

    if size != args.expect:
        print(f"FAIL: rank {rank} sees size {size}, expected {args.expect}. "
              "The launcher is not wiring processes into one MPI job.", flush=True)
        return 1

    # Every rank reports (rank, host); rank 0 checks the set is exactly 0..P-1.
    everyone = comm.gather((rank, host), root=0)

    # Bcast a numpy buffer (what the CSR replication does).
    buf = np.arange(10, dtype=np.int64) if rank == 0 else np.empty(10, dtype=np.int64)
    comm.Bcast([buf, MPI.INT64_T], root=0)
    bcast_ok = bool((buf == np.arange(10)).all())

    # Gatherv with uneven counts (what the score collection does).
    counts = np.arange(1, size + 1)
    local = np.full(rank + 1, float(rank))
    recv = np.empty(int(counts.sum())) if rank == 0 else None
    displs = np.concatenate([[0], np.cumsum(counts)[:-1]])
    comm.Gatherv(local, [recv, counts, displs, MPI.DOUBLE] if rank == 0 else None, root=0)

    all_bcast = comm.allreduce(int(bcast_ok), op=MPI.MIN)

    status = 0
    if rank == 0:
        ranks = sorted(r for r, _ in everyone)
        expected_gather = np.repeat(np.arange(size, dtype=float), counts)
        checks = {
            "numpy import": True,
            "mpi4py import": True,
            f"communicator size == {args.expect}": size == args.expect,
            f"ranks == {list(range(size))}": ranks == list(range(size)),
            "Bcast numpy int64": all_bcast == 1,
            "Gatherv numpy float64": bool(np.array_equal(recv, expected_gather)),
        }
        print("", flush=True)
        print(f"python   {sys.version.split()[0]} ({sys.executable})")
        print(f"numpy    {np.__version__}")
        print(f"mpi4py   {mpi4py.__version__}")
        print(f"MPI lib  {MPI.Get_library_version().splitlines()[0].strip()}")
        print(f"hosts    {sorted({h for _, h in everyone})}")
        for name, ok in checks.items():
            print(f"  {'PASS' if ok else 'FAIL'}  {name}")
        status = 0 if all(checks.values()) else 1
        print("SMOKE TEST " + ("PASSED" if status == 0 else "FAILED"), flush=True)
    return comm.bcast(status, root=0)


if __name__ == "__main__":
    sys.exit(main())
