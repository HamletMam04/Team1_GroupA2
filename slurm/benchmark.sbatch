#!/bin/bash
# Benchmark: serial baseline + MPI runs at P = 1 4 8 16 32, REPS repetitions each.
# Submit from the repo root, one job per dataset:
#     sbatch slurm/benchmark.sbatch data/facebook_combined.txt.gz
#     sbatch --time=12:00:00 slurm/benchmark.sbatch data/twitter_combined.txt.gz
# Options (environment variables, pass with sbatch --export=ALL,VAR=value):
#     PS="1 4 8 16 32"   rank counts to run (each must be <= --ntasks)
#     REPS=3             repetitions per configuration (report uses the median)
#     RUN_SERIAL=1       also run serial_closeness.py REPS times
#     LAUNCHER=mpiexec   default; on CPP srun does not work with the conda MPICH
#SBATCH --job-name=cc-bench
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=02:00:00
#SBATCH --output=bench_%j.out
# CPP `compute` nodes have 32 CPUs / ~128 GB each and no time limit (sinfo, Nov 30),
# so all P <= 32 runs stay on one node: no inter-node network in the timings.
# VERIFY: whether "#SBATCH --exclusive" is allowed (avoids sharing nodes with other jobs).

set -u
cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
source slurm/env.sh

DATASET="${1:?usage: sbatch slurm/benchmark.sbatch <edges.txt[.gz]>}"
PS="${PS:-1 4 8 16 32}"
REPS="${REPS:-3}"
RUN_SERIAL="${RUN_SERIAL:-1}"
NAME="$(basename "$DATASET")"; NAME="${NAME%%.*}"
OUTDIR="results/${NAME}_${SLURM_JOB_ID:-local}"
CSV="$OUTDIR/timings.csv"
mkdir -p "$OUTDIR"

echo "dataset=$DATASET  PS=($PS)  REPS=$REPS  launcher=$LAUNCHER  nodes=${SLURM_JOB_NODELIST:-local}"
python graph_stats.py "$DATASET" | tee "$OUTDIR/graph_stats.txt"

for rep in $(seq 1 "$REPS"); do
    if [ "$RUN_SERIAL" = "1" ]; then
        echo; echo "=== rep $rep: serial ==="
        python serial_closeness.py "$DATASET" --output "$OUTDIR/output_serial.txt" \
            --timings-csv "$CSV" || echo "serial run FAILED"
    fi
    for P in $PS; do
        echo; echo "=== rep $rep: MPI P=$P ==="
        launch "$P" python parallel_closeness.py "$DATASET" \
            --output "$OUTDIR/output_P${P}.txt" --timings-csv "$CSV" || echo "P=$P FAILED"
    done
done

# Every run must produce the same scores as the serial run.
if [ -f "$OUTDIR/output_serial.txt" ]; then
    for f in "$OUTDIR"/output_P*.txt; do
        cmp -s "$OUTDIR/output_serial.txt" "$f" && echo "match  $f" || echo "DIFFERS $f"
    done
fi
cp "$OUTDIR/output_P$(echo $PS | awk '{print $NF}').txt" "$OUTDIR/output.txt" 2>/dev/null
echo; python summarize_timings.py "$CSV" | tee "$OUTDIR/summary.txt"
