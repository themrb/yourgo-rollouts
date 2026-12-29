#!/usr/bin/env bash
# run_all.sh OUTDIR : every timed measurement, one after another, on JOB_THREADS threads.
#   JOB_THREADS=10 bench/run_all.sh OUTDIR
# PY is a Python that can import gnubg (themrb/gnubg-pypi, see README.md); default python3.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd); out=$1; mkdir -p "$out"
PY=${PY:-python3}
T=${JOB_THREADS:-1}
FIX=${FIX:?set FIX to a folder with random/g3.mat, any money match gnubg can import}
echo "threads $T, $(date -Is)" > "$out/run.txt"
$PY "$here/throughput.py" "$out/throughput.json" > "$out/throughput.txt" 2>&1
$PY "$here/batch_sweep.py" "$out/batch_sweep.json" > "$out/batch_sweep.txt" 2>&1
$PY "$here/rollout_vs_gnubg.py" "$out/ro_t1_trunc10.json" --threads 1 --decisions 6 --trials 1296 --truncate 10 > "$out/ro_t1_trunc10.txt" 2>&1
$PY "$here/rollout_vs_gnubg.py" "$out/ro_tN_trunc10.json" --threads "$T" --decisions 40 --trials 1296 --truncate 10 --seed 6 > "$out/ro_tN_trunc10.txt" 2>&1
$PY "$here/rollout_vs_gnubg.py" "$out/ro_tN_full.json" --threads "$T" --decisions 12 --trials 1296 --truncate 0 --seed 7 > "$out/ro_tN_full.txt" 2>&1
$PY "$here/rollout_vs_gnubg.py" "$out/ro_tN_trunc10_fma.json" --threads "$T" --decisions 40 --trials 1296 --truncate 10 --seed 8 --mode fma > "$out/ro_tN_trunc10_fma.txt" 2>&1
for t in 1 "$T"; do $PY "$here/gnubg_2ply_scaling.py" "$FIX/random/g3.mat" 1 0 "$t" 72; done > "$out/gnubg_2ply.txt" 2>&1
$PY "$here/movegen.py" > "$out/movegen.txt" 2>&1
echo "done $(date -Is)" >> "$out/run.txt"
