# Shared environment setup for all Slurm jobs.  Sourced by the .sbatch files.
#
# VERIFY ON CPP before submitting real jobs (see README, "Cluster checklist"):
#   * CONDA_ENV  - the conda env name we created in HW 1.1 (or a new one).
#   * whether conda is on PATH inside batch jobs, or needs `module load ...`.
#   * MPI_MODULE - only if we build mpi4py against a cluster MPI module.

CONDA_ENV="${CONDA_ENV:-cs4230}"     # VERIFY: our env name on hpc.cpp.edu
MPI_MODULE="${MPI_MODULE:-}"         # VERIFY: e.g. "openmpi/4.1.x" from `module avail`; empty = none

if [ -n "$MPI_MODULE" ]; then
    module load "$MPI_MODULE"
fi

if ! command -v conda >/dev/null 2>&1; then
    # VERIFY: name of the Anaconda module on CPP (check `module avail` / `module spider`).
    module load anaconda 2>/dev/null || module load anaconda3 2>/dev/null || true
fi
if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
else
    echo "WARNING: conda not found; using $(command -v python3)" >&2
fi

# One thread per MPI rank: our parallelism comes from ranks, not from numpy threads.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Pick the launcher: srun (Slurm-native, needs a matching PMI plugin) or the
# mpiexec that ships with our MPI.  Override with LAUNCHER=mpiexec.
LAUNCHER="${LAUNCHER:-mpiexec}"         # CPP: mpiexec PASSED the smoke test (job 65822); srun FAILED (conda MPICH has no Slurm PMI)
# Pin each rank to its own physical core.  Without this, Linux sometimes put two
# ranks on the hyperthreads of one core (Facebook job 65823, P=16: slowest rank ~2x
# the fastest).  CPP nodes are 2 sockets x 8 cores x 2 threads = 16 physical cores.
# Set MPI_BIND=none to disable (e.g. on macOS, which does not support binding).
MPI_BIND="${MPI_BIND:-core}"
# Rank placement order.  "socket" = round-robin across sockets (rank 0 -> socket 0,
# rank 1 -> socket 1, ...), so P=4 and P=8 use both sockets' L3 cache and memory
# bandwidth.  Job 66816: Twitter P=8 919 -> 786 s, P=4 1460 -> 1376 s, P>=16 unchanged.
# Set MPI_MAP= (empty) for MPICH's default, which fills socket 0's cores first.
MPI_MAP="${MPI_MAP-socket}"
SRUN_MPI="${SRUN_MPI:-}"              # VERIFY: e.g. "pmix" or "pmi2" from `srun --mpi=list`

launch() {  # usage: launch <nranks> <command...>
    local np="$1"; shift
    local placement=()
    [ "$MPI_BIND" != "none" ] && placement+=(-bind-to "$MPI_BIND")
    [ -n "$MPI_MAP" ] && placement+=(-map-by "$MPI_MAP")
    case "$LAUNCHER" in
        srun)    srun --ntasks="$np" --cpus-per-task=1 ${SRUN_MPI:+--mpi=$SRUN_MPI} "$@" ;;
        mpiexec) mpiexec ${placement[@]+"${placement[@]}"} -n "$np" "$@" ;;
        mpirun)  mpirun -np "$np" "$@" ;;
        *) echo "unknown LAUNCHER=$LAUNCHER" >&2; return 2 ;;
    esac
}
