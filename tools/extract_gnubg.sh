#!/usr/bin/env bash
# Copies the scalar pieces of GNU Backgammon's evaluation that this program reuses unchanged, by line range,
# from github.com/themrb/gnubg (a fork of GNU Backgammon), branch `analysis` at commit 84b920b3, into src/gnubg/*.inc. The ranges are only
# right for that commit: the script stops if the engine is at another. Read-only on the fork.
set -euo pipefail
G=${1:?usage: extract_gnubg.sh PATH_TO_A_CLONE_OF_themrb/gnubg}
want=84b920b3; have=$(git -C "$G" rev-parse --short=8 HEAD)
[ "$have" = "$want" ] || { echo "engine is at $have, the line ranges are for $want" >&2; exit 1; }
out=$(cd "$(dirname "$0")/.." && pwd)/src/gnubg
hdr() { echo "/* Copied unchanged from GNU Backgammon (GPL v3 or later), themrb/gnubg's $1 at commit $want, lines $2. */"; }
cut_() { hdr "$1" "$3-$4" > "$out/$2"; sed -n "$3,$4p" "$G/$1" >> "$out/$2"; }
cut_ eval.c input_enums.inc 49 201
cut_ eval.c tables.inc 405 499
cut_ eval.c halfinputs.inc 768 1391
cut_ eval.c inputs.inc 1393 1551
cut_ eval.c sanity_classify.inc 1580 1907
cut_ eval.c racebg.inc 1965 2133
cut_ eval.c evalover.inc 2188 2263
cut_ eval.c moves.inc 2695 2886
cut_ eval.c genmoves.inc 2965 2987
cut_ lib/sigmoid.h sigmoid.inc 1 168
cp "$G/bearoff.c" "$out/bearoff.c"; cp "$G/bearoff.h" "$out/bearoff.h"
cp "$G/bearoffgammon.c" "$out/bearoffgammon.c"; cp "$G/bearoffgammon.h" "$out/bearoffgammon.h"
cp "$G"/lib/SFMT*.[ch] "$G"/lib/isaac*.[ch] "$out/"
cp "$G/COPYING" "$out/../../COPYING"
