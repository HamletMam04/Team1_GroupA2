#!/bin/bash
# Does pinning ranks to cores fix the P=16 slowdown?  ~2 minutes.
#     sbatch slurm/binding_check.sbatch
# Compares Facebook at P=16 without and with `mpiexec -bind-to core`.
# Look at t_compute_max vs t_compute_min: with good placement they should be close.
#SBATCH --job-name=cc-bind
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=00:20:00
#SBATCH --output=bind_%j.out

cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
source slurm/env.sh
LAUNCHER=mpiexec
DATA="${1:-data/facebook_combined.txt.gz}"
OUT="results/binding_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
echo "node: $(hostname)"

echo "=== where do 16 ranks run? (cpus = the hardware threads each rank may use) ==="
echo "--- no binding:";      MPI_BIND=none launch 16 python mpi_smoke.py --expect 16 | grep '^\[rank' | sort -t' ' -k2 -n
echo "--- -bind-to core:";   MPI_BIND=core launch 16 python mpi_smoke.py --expect 16 | grep '^\[rank' | sort -t' ' -k2 -n

for bind in none core; do
    for rep in 1 2 3; do
        MPI_BIND=$bind launch 16 python parallel_closeness.py "$DATA" \
            --output "$OUT/output_$bind.txt" --timings-csv "$OUT/timings_$bind.csv" >/dev/null
    done
    echo; echo "=== P=16, bind=$bind ==="
    cut -d, -f3,9,10,13 "$OUT/timings_$bind.csv" | column -t -s,
done
cmp -s "$OUT/output_none.txt" "$OUT/output_core.txt" && echo "outputs match" || echo "OUTPUTS DIFFER"
