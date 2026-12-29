#!/usr/bin/env bash
# proof_run.sh OUTDIR : every proof of gpu/search.cu. GPY: a Python that imports the reference gnubg.
cd "$(dirname "$0")/.."; O=$1; V=.venv-gpu/bin/python; G=${GPY:-python3}
$V gpu/prove_search.py 4200000 9 > $O/prove_search.txt 2>/dev/null; echo exit $? >> $O/prove_search.txt
$V gpu/prove_search.py 258048 9 --faults > $O/faults.txt 2>/dev/null; echo exit $? >> $O/faults.txt
for s in 9 21; do $G -B gpu/prove_2ply.py 5000 $s 2; done > $O/prove_2ply.txt 2>/dev/null; echo exit $? >> $O/prove_2ply.txt
$G -B gpu/prove_2ply.py 60 5 3 > $O/prove_3ply.txt 2>/dev/null; echo exit $? >> $O/prove_3ply.txt
