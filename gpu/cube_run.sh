#!/usr/bin/env bash
# cube_run.sh OUTDIR : every proof of the cubeful search. GPY: a Python that imports the reference gnubg.
cd "$(dirname "$0")/.."; O=$1; G=${GPY:-python3}
$G -B gpu/prove_cube.py 2000000 7 > $O/formulas.txt 2>&1
{ $G -B gpu/prove_cubeful.py 0 60000 3; $G -B gpu/prove_cubeful.py 1 20000 4; $G -B gpu/prove_cubeful.py 2 8000 5; } > $O/prove.txt 2>&1
$G -B gpu/prove_cubeful.py 2 900 11 --faults > $O/faults.txt 2>&1
{ $G -B gpu/prove_cubeful.py 3 500 6; $G -B gpu/prove_cubeful.py 4 120 7; } >> $O/prove.txt 2>&1
.venv-gpu/bin/python gpu/prove_search.py 4200000 9 > $O/prove_search.txt 2>/dev/null
$G -B tests/equiv_eval.py 2000000 11 > $O/equiv_eval.txt 2>/dev/null
echo done >> $O/prove.txt
