#!/bin/bash
# Two-rank MPI smoke test.  Submit from the repo root:
#     sbatch slurm/smoke_test.sbatch
# Passing means: numpy + mpi4py import on a compute node, and both processes
# are ranks 0 and 1 of the SAME communicator (size 2), with Bcast/Gatherv working.
#SBATCH --job-name=cc-smoke
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:05:00
#SBATCH --output=smoke_%j.out

cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
source slurm/env.sh

echo "=== diagnostics ($(date)) ==="
echo "node        : $(hostname)"
echo "job         : ${SLURM_JOB_ID:-none}  tasks=${SLURM_NTASKS:-?}  partition=${SLURM_JOB_PARTITION:-?}"
echo "python      : $(command -v python)  ($(python --version 2>&1))"
echo "srun        : $(command -v srun || echo missing)"
echo "mpiexec     : $(command -v mpiexec || echo missing)"
echo "mpirun      : $(command -v mpirun || echo missing)"
echo "srun --mpi=list:"; srun --mpi=list 2>&1 | sed 's/^/    /'
echo "module list:"; (module list 2>&1 || echo "    (no modules)") | sed 's/^/    /'
python - <<'PY'
try:
    import mpi4py; print("mpi4py config:", mpi4py.get_config())
except Exception as e:
    print("mpi4py config: unavailable:", e)
PY

echo; echo "=== attempt 1: srun ==="
srun --ntasks=2 ${SRUN_MPI:+--mpi=$SRUN_MPI} python mpi_smoke.py --expect 2
rc_srun=$?

echo; echo "=== attempt 2: mpiexec (from the active env) ==="
if command -v mpiexec >/dev/null 2>&1; then
    mpiexec -n 2 python mpi_smoke.py --expect 2
    rc_mpiexec=$?
else
    echo "mpiexec not found"; rc_mpiexec=127
fi

echo; echo "=== summary ==="
echo "srun    : $([ $rc_srun -eq 0 ] && echo PASS || echo "FAIL (exit $rc_srun)")"
echo "mpiexec : $([ $rc_mpiexec -eq 0 ] && echo PASS || echo "FAIL (exit $rc_mpiexec)")"
echo "Use a passing launcher for the benchmark: LAUNCHER=srun or LAUNCHER=mpiexec"
[ $rc_srun -eq 0 ] || [ $rc_mpiexec -eq 0 ]
