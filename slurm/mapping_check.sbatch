#!/bin/bash
# Experiment: does spreading ranks across both sockets (-map-by socket) speed up P = 4 and 8?
#     sbatch --exclusive slurm/mapping_check.sbatch
# Takes ~45 min (mostly Twitter).  Results go to results/mapping_<jobid>/.
# Baseline to compare against: default placement, jobs 65826 (Facebook) and 65827 (Twitter).
#
# Options (sbatch --export=ALL,VAR=value):
#     FB_PS="4 8 16 32"  FB_REPS=3     Facebook rank counts / repetitions
#     TW_PS="4 8 16"     TW_REPS=1     Twitter rank counts / repetitions (P=4 alone ~20 min)
#SBATCH --job-name=cc-map
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=03:00:00
#SBATCH --output=map_%j.out

cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
source slurm/env.sh
LAUNCHER=mpiexec
MPI_BIND=core
FB_PS="${FB_PS:-4 8 16 32}"; FB_REPS="${FB_REPS:-3}"
TW_PS="${TW_PS:-4 8 16}";    TW_REPS="${TW_REPS:-1}"
OUT="results/mapping_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
echo "node: $(hostname)   $(date)"

echo; echo "=== hardware layout (which CPUs belong to which socket / NUMA node) ==="
lscpu | grep -E "^(Socket|Core|Thread|NUMA)"

echo; echo "=== placement of 8 ranks (cpus = hardware threads each rank may use) ==="
echo "--- default (-bind-to core):"
MPI_MAP=      launch 8 python mpi_smoke.py --expect 8 | grep '^\[rank' | sort -t' ' -k2 -n
echo "--- -bind-to core -map-by socket:"
MPI_MAP=socket launch 8 python mpi_smoke.py --expect 8 | grep '^\[rank' | sort -t' ' -k2 -n

run_set() {  # usage: run_set <dataset path> <name> <PS> <REPS>
    local data="$1" name="$2" ps="$3" reps="$4"
    for rep in $(seq 1 "$reps"); do
        for P in $ps; do
            echo "--- $name rep $rep P=$P ($(date +%H:%M:%S))"
            MPI_MAP=socket launch "$P" python parallel_closeness.py "$data" \
                --output "$OUT/${name}_P${P}.txt" --timings-csv "$OUT/${name}_timings.csv" \
                | grep '^Time:' || echo "P=$P FAILED"
        done
    done
}

echo; echo "=== Facebook, -map-by socket ==="
run_set data/facebook_combined.txt.gz facebook "$FB_PS" "$FB_REPS"
echo; echo "=== Twitter, -map-by socket ==="
run_set data/twitter_combined.txt.gz twitter "$TW_PS" "$TW_REPS"

echo; echo "=== correctness vs earlier serial outputs ==="
for pair in "facebook:results/facebook_combined_65826/output_serial.txt" \
            "twitter:results/twitter_combined_65827/output_serial.txt"; do
    name="${pair%%:*}"; ref="${pair#*:}"
    [ -f "$ref" ] || { echo "missing reference $ref"; continue; }
    for f in "$OUT/${name}"_P*.txt; do
        cmp -s "$ref" "$f" && echo "match   $f" || echo "DIFFERS $f"
    done
done

echo; echo "=== summary (compare with jobs 65826 / 65827) ==="
for name in facebook twitter; do
    echo "--- $name"; cut -d, -f3,9,10,13 "$OUT/${name}_timings.csv" | column -t -s,
done
