#!/usr/bin/env bash
# run_single.sh OUTDIR : the one-thread measurements alone, on one core:
#   bench/run_single.sh OUTDIR
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd); out=$1; mkdir -p "$out"
PY=${PY:-python3}
FIX=${FIX:?set FIX to a folder with random/g3.mat, any money match gnubg can import}
echo "threads ${JOB_THREADS:-1} (one core), $(date -Is)" > "$out/run.txt"
$PY "$here/throughput.py" "$out/throughput.json" > "$out/throughput.txt" 2>&1
$PY "$here/rollout_vs_gnubg.py" "$out/ro_t1_trunc10.json" --threads 1 --decisions 6 --trials 1296 --truncate 10 > "$out/ro_t1_trunc10.txt" 2>&1
JOB_THREADS=1 $PY "$here/batch_sweep.py" "$out/batch_sweep.json" > "$out/batch_sweep.txt" 2>&1
$PY "$here/gnubg_2ply_scaling.py" "$FIX/random/g3.mat" 1 0 1 36 > "$out/gnubg_2ply.txt" 2>&1
$PY "$here/movegen.py" > "$out/movegen.txt" 2>&1
echo "done $(date -Is)" >> "$out/run.txt"
