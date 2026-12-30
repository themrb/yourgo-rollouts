# How it was built and checked

How each part was checked against gnubg, and what was timed. Scripts refer to the section numbers; the missing numbers are parts left out here.
What is called an estimate is one; the rest was measured.

**The machine:** an NVIDIA GeForce RTX 3080 (driver 595), a six-core, twelve-thread desktop processor, Linux, gcc 13 and 14. "Ten threads" are five of the cores.

**The reference gnubg:** [themrb/gnubg-pypi](https://github.com/themrb/gnubg-pypi), whose engine is [themrb/gnubg](https://github.com/themrb/gnubg), branch
`analysis`, or an earlier state of the same work, built with gcc 14, `simd=avx`, `simd_fast_math=false`. It has fixes which change some answers. GNU's own gnubg was not compared.

**Words:** a *ply* is one player's turn looked ahead; *0-ply* is the network's own answer. *Contact*, *race*, *crashed* and *bearoff* are gnubg's
kinds of position. A *planted fault* is one deliberate mistake put in to see that the check catches it. *z* is a difference divided by its standard error.

## 4. The CPU engine against gnubg

### 4.1 The evaluator: bit-identical, measured

`tests/equiv_eval.py`, oracle: the reference gnubg through its Python module,
0-ply cubeless.

| kind of position | positions | kind differs | any of the five chances differs in any bit |
|---|---|---|---|
| game over | 1,469 | 0 | 0 |
| bearoff, two-sided database | 2,543 | 0 | 0 |
| bearoff, one-sided database | 32,587 | 0 | 0 |
| race | 148,330 | 0 | 0 |
| crashed | 125,917 | 0 | 0 |
| contact | 1,689,154 | 0 | 0 |
| **total** | **2,000,000** | **0** | **0** |

The positions: games played from the start by the 0-ply choice with 0, 10 and 40 plays in 100 made at random, every
candidate position kept, plus scattered boards as gnubg's own `calibrate` command makes them. No real games.

- **"Bit-identical" means identical to one build of gnubg.** gnubg is compiled with `-ffast-math` (all but the two network files), so its last bits depend
  on the compiler and flags. Our copy matches because it compiles the same source with the same compiler (gcc 14, `-O3 -ffast-math`). Compiled with gcc 13
  and without the flag, 96% of contact positions differed (16,982 of 17,650; by 0.0000003 typically, 0.0003 at most).
- `src/net.c` follows gnubg's AVX code step for step: same order, multiply then add, the 101-entry sigmoid table, true division.
- The cubeless equity differs from gnubg's by at most 0.00000024, because gnubg's build adds the five chances in another order.
- **Plays** (`tests/equiv_play.py`, 200,000 positions with a roll): the same number of plays every time, every equity within 0.0000005, the same best play in
  all 168,562 compared. The rest were bear-off plays whose text the Python module cuts short (29,788) and exact ties (1,444); their equities were compared too.

### 4.2 Other arithmetic: how far from gnubg

| arithmetic | positions whose answers differ from gnubg's | typical difference | largest seen |
|---|---|---|---|
| exact mode | 0 of 2,000,000 | 0 | 0 |
| fused multiply-add (CPU) | 99% of contact, 26% of race | mean 0.00000003; 99 in 100 within 0.0000002 | 0.0012 (the largest of 8.4 million numbers) |
| GPU matrix multiply with gnubg's sigmoid table | 88% | mean 0.0000001 | 0.0010 |
| GPU with a true sigmoid | 100% | **mean 0.0025** | **0.033** |

- **Reordered sums** (FMA, GPU) change the last digit, and about once in a million positions a visible one: gnubg's sanity check snaps a chance below 0.0001 to
  zero, and a small network amplifies rounding. In 48 rollouts done both ways with the same dice it made no visible difference: the mean absolute
  difference from gnubg's equity was 0.0026390 and 0.0026389.
- **A true sigmoid is not gnubg.** gnubg's table is a rough approximation (always a little low, by up to half a percent of e^x), and the weights were trained
  through it. With the real function the chances move by a quarter of a percentage point on average and up to 3.3 points, so a GPU version must use the table.

### 4.3 The rollout: same estimator, agreement within standard errors

`bench/rollout_vs_gnubg.py` runs the same cubeless 0-ply rollouts in both engines: gnubg's three best plays of a generated contact position, 1,296 trials
each, variance reduction, quasi-random dice. Six numbers (five chances and the equity) are compared as z = (ours - gnubg's) / sqrt(se_ours^2 + se_gnubg^2).
If both estimate the same thing, z has mean 0 and standard deviation 1, with about 5 in 100 beyond 2. The dice are spread as gnubg spreads them, but are not
gnubg's trial for trial.

| rollouts compared | threads | numbers | mean z | spread of z (1 expected) | beyond 2 (5 in 100 expected) | beyond 3 | largest | equity: mean z | equity: mean abs difference | median standard error of the equity (ours, gnubg) |
|---|---|---|---|---|---|---|---|---|---|---|
| 12, truncated at 10 plays | 1 | 72 | -0.08 | 0.64 | 0 (0 in 100) | 0 | 1.5 | -0.12 | 0.0018 | 0.0027, 0.0028 |
| 120, truncated at 10 plays | 10 | 714 | -0.01 | 0.87 | 11 (2 in 100) | 0 | 3.0 | -0.12 | 0.0023 | 0.0023, 0.0022 |
| 36, played to the bearoff databases | 10 | 216 | +0.08 | 0.97 | 7 (3 in 100) | 0 | 2.9 | +0.20 | 0.0051 | 0.0049, 0.0050 |
| 120, truncated at 10 plays, ours with FMA | 10 | 714 | +0.03 | 0.85 | 15 (2 in 100) | 0 | 2.6 | +0.12 | 0.0026 | 0.0025, 0.0026 |
| 36, truncated at 10 plays (a later run) | 1 | 204 | -0.00 | 0.85 | 5 (2 in 100) | 1 | 3.2 | -0.09 | 0.0018 | 0.0020, 0.0019 |
| 12, played to the bearoff databases (a later run) | 1 | 72 | +0.04 | 0.87 | 2 (3 in 100) | 0 | 2.2 | +0.35 | 0.0044 | 0.0049, 0.0048 |

In all, 40 of 1,992 numbers are beyond 2 standard errors (2 in 100) and 1 beyond 3 (3.2; about 5 would be expected of truly normal numbers). The spread is a
little under 1, as it should be: both engines deal the first rolls evenly, so their results are steadier than their standard errors say. The equity's mean z
changes sign from run to run: no steady lean. One smaller than about a tenth of a standard error (0.0003 of equity) would not have been seen.

**A gnubg behaviour to know about:** a rollout set to "cubeless" still chooses its plays by *cubeful* 0-ply equity unless `set rollout chequerplay cubeful off` is
also given, and the label under the result says "cubeful" either way. Without that setting the two engines play different games: one position in 24 showed it
plainly (win-gammon 0.094 against 0.074, 13 standard errors). The table above is with it.

**Repeats.** Trials start from one position and draw their first rolls from a list of 36, so early positions recur. Each thread keeps a table of positions it has
evaluated. The result is the same number with the table on or off, at any batch size (measured). It saves 17% of the evaluations of a rollout truncated at 10
plays, less of a full one; gnubg gets the same saving from its cache.

## 14. The evaluator on the card (2026-12-09)

Output files: `results/2026-12-09-gpu/`.

### 14.1 Result

**117 million positions a second, inputs and network together, with transfers.** From boards as gnubg holds them to the five finished chances, with the bearoff
lookups and race corrections that stay on the CPU: **65 million a second on ten CPU threads**, 23 on one. The CPU evaluator did 5.1 million on ten threads in
the same run (8.0 on a quieter machine).

**Exact.** GPU against CPU on the 2,000,000 positions of 4.1: no input and no output differs in any bit. (The CPU evaluator was run against gnubg again: 0 of
2,000,000 differ, and 0 of 199,794 positions with a roll.) Seven planted one-token faults, all caught; the smallest changed 2 positions of 400,000. gcc's `-ffast-math` turns
division by a constant into multiplication by the rounded reciprocal, so the kernel does too; one input (backbone) needed another form,
`1 - (w * (1/11)) / tot`.

| batch | kernels only, M/s | with transfers, one batch at a time, M/s | ms a batch | two batches in flight, M/s |
|---|---|---|---|---|
| 256 | 6.8 | 5.5 | 0.047 | 10.9 |
| 1,024 | 26.0 | 21.4 | 0.048 | 39.4 |
| 4,096 | 76.5 | 56.5 | 0.073 | 97.5 |
| 16,384 | 132.5 | 100.8 | 0.163 | 135.9 |
| 65,536 | 146.3 | 115.9 | 0.566 | 145.3 |
| 262,144 | 147.0 | 118.2 | 2.219 | 143.9 |

A plain sigmoid is no faster (within 3% from 16,384 up). No launch is longer than about half a millisecond (65,536 positions at most), so the display is not held up.

**Fed by the rollout loop on ten threads** (cubeless 0-ply, the equity the same to nine decimals as the CPU's): truncated at 10 plays 4,436 trials a second
against 1,251 (3.5 times); to the end 1,189 against 304 (3.9 times). The card then evaluates only 16 to 22 million a second, waiting for the CPU to generate
moves, pack and remove repeats. That is why move generation and the choice of play went onto the card too (section 15).

### 14.3 What a 4-ply look asks for (counted)

Twenty moves of a two-game money match (not included), looked at at 4-ply (plays and cube, Normal filter, one thread) on an engine that logs its search.
One searched nothing; the means are of the other 19, forced plays included.

| a look, mean | |
|---|---|
| positions whose 21 rolls are played out | 13,858 |
| plays generated | 7,720,766 |
| pruning-network answers worked out (16% more came from the cache) | 5,993,765 |
| full 0-ply answers asked for | 2,645,210 |
| of those, from gnubg's cache | 37% |
| worked out | 1,668,116 (16 to 7.7 million a look) |
| of those, repeats its cache had lost | 21% |
| contact / race / crashed / bearoff | 94.9% / 4.3% / 0.6% / 0.2% |

At a position, for each of the 21 rolls, gnubg generates the plays, ranks them with the small pruning network, scores the best 5 + log2(plays) at 0-ply with the
cube, and goes on from **one** play a roll. So the tree grows by 21 a ply (about 15 to 18 different positions).

Batch sizes (0-ply answers, mean over the looks that reached that step), all candidates of a step together:

| step | 1st ply | 2nd | 3rd | 4th |
|---|---|---|---|---|
| 2-ply plays | 0 (already known) | 9,391 | | |
| 3-ply plays | 42 | 871 | 98,381 | |
| 4-ply plays (2 to 4 candidates) | 294 | 6,578 | 96,064 | 2,012,943 |
| 4-ply cube | 117 | 2,055 | 35,495 | 543,191 |

So 91% of the answers are in the last ply's batches of hundreds of thousands: small batches are not the obstacle. The rest of the work is. CPU profile of four
looks: networks 29%, hand-built inputs 10%, per-point inputs 2%, classify and sanity check 5%, cache 20%, move generation 14%, position keys 6%, cube arithmetic
7%, choosing plays 4%, other 4%.

### 14.7 Run it again

```
gpu/setup.sh && make && export YG_DATA=<the installed gnubg package>/data
.venv-gpu/bin/python gpu/prove.py 2000000 11          # bit for bit (also builds the kernel)
.venv-gpu/bin/python gpu/prove.py 400000 11 --faults  # the planted faults
.venv-gpu/bin/python gpu/bench_kernel.py OUT.json     # the table in 14.1
.venv-gpu/bin/python gpu/bench_feed.py OUT.json
```
`tools/instrument_gnubg.py` (patches a throw-away clone of the engine), `look.py`, `count_search.py`, `sum_looks.py`: 14.3.

## 15. The move generator on the card, and whether 5-ply is worth having (2026-12-10)

Output files: `results/2026-12-10-search/`, `results/2026-12-10-depth/`.

### 15.1 Move generation, pruning and choice

**150 to 162 million plays a second from boards to the chosen play; 385 million generated alone.**
`gpu/search.cu`: generate, prune, encode, evaluate and choose all stay on the card. Only the bearoff databases and a
race's backgammon chance go to the CPU and back.

**Exact.** Against the CPU, 200,000 positions x 21 rolls = 4,200,000 rolls, 68,281,799 plays: the same plays in the same order, pruning scores, plays kept, play
chosen and its five chances, 0 differing. Against gnubg itself, cubeless: 10,000 positions at 2-ply, 60 at 3-ply, 8 at 4-ply, 0 differing in any bit. Ten
planted faults caught. (An eleventh, letting a double's chequers move in any order, stopped without giving a comparison and was replaced: `faults.txt` lists it
as missed, its replacement is in `fault1.txt`.)

| cubeless 2-ply, 3,114 contact positions | a second | against ten gnubgs |
|---|---|---|
| gnubg, ten one-thread processes | 1,198 | 1 |
| GPU, one stream | 12,890 | 10.8 |
| GPU, two streams | 19,613 | 16.4 |
| GPU, three streams | 22,204 | 18.5 |

Idle-priority work was running during these. On 3,987 positions of every kind the GPU did 1,652 to 2,905 a second (gnubg not timed), held up by a race
calculation that was then on the CPU and has since moved to the card (16.6).

One position at a time, cubeless, mean of 8: 3-ply 3.0 ms, 4-ply 25 ms, 5-ply 0.47 s. gnubg, one thread of a busy machine:
118 ms and 2.1 s at 3 and 4 plies.

### 15.2 Is 5-ply nearer the truth than 4-ply?

Decisions whose two best plays are within 0.03 by 3-ply, so that neither depth picks them. "Error": the difference between
the two plays, less the rollout's.

| | 300 decisions, cubeless (our GPU; 2,592-trial rollouts, 0-ply play) | 24 decisions, cubeful (gnubg; 2,592-trial rollouts, 2-ply play) |
|---|---|---|
| mean error, 3 / 4 / 5-ply | 0.0068 / 0.0059 / 0.0049 | 0.0115 / 0.0090 / 0.0095 |
| 5-ply's error less than 4-ply's by (95% range) | 0.0010 (0.0005 to 0.0015) | -0.0005 (-0.0042 to 0.0023) |
| 5-ply nearer | 177 of 300 | 12 of 24 |
| the two prefer different plays | 24 (the rollout sides with 5-ply in 15) | 2 (1) |
| equity saved a decision by 5-ply's choice (95% range) | 0.0003 (0.00003 to 0.0006) | 0.0001 (-0.0005 to 0.0008) |

**Cubeless, 5-ply is really nearer, by about as much again as 4-ply is over 3-ply, and it is small:** it changes the preferred play in 24 of 300 already-close
decisions and saves 0.0003 of a point each. The errors include the rollouts' own noise (standard error about 0.004 and 0.006), and the cubeless judge plays at
0-ply. **The cubeful test is too small to say either way.** It was stopped at 24 of 48, in the order they finished, so slow positions are under-represented.

## 16. Cubeful search on the card (2026-12-10)

### 16.1 How the cube rides along

gnubg carries a list of cube positions down its search and doubles it every ply, so a 4-ply cube decision ends with 32 entries a leaf, most of them repeats. The
value of a position depends only on *who may turn the cube next and what it is worth*, so the card keeps one number for each **different cube state**:

- money: three (centred, mine, theirs; gnubg's equities are per unit of cube, so its size does not matter);
- match: the size matters too: centred, and at most two more for each turn of the cube still possible.

All positions of one batch share a table of states for one score. A position carries two small numbers in the spare bits of its key: whose turn it is, and the
state *the plays are chosen for* (gnubg chooses every play of a search for the cube as it stands at the root). At the leaves, gnubg's cubeful formula is worked
out for every state; on the way up, the 21 rolls are added for each state, then "double if it gains, and the other side takes or passes" joins a state to the
one it doubles into.

### 16.2 What is mirrored

| gnubg | here |
|---|---|
| `Cl2CfMoney`, `Cl2CfMatch`, `GetPoints`, `Utility`, `eq2mwc`, `mwc2eq`, `GetECF3`, `EvalEfficiency` | `src/cubemath.h`, one source for the card and the CPU |
| `MakeCubePos`, `GetDPEq`, `SetCubeInfo`, the match equity table | asked of gnubg itself when a table of states is made (its exported functions) |
| `EvaluatePositionCubeful4`, `ScoreMovesPruned` with the cube | the level kernels of `gpu/search.cu` |
| `BearoffEvalOneSided`, `ReadTwoSidedBearoff`, `raceBGprob` | on the card, with gnubg's tables unpacked into its memory |
| `FindnSaveBestMoves` and the Normal filter | the CPU, over batches from the card |

### 16.3 How exactness is proved

The forms gcc's fast-math gave each formula were read from the reference build's machine code. Three layers, each bit for bit: (a) each formula in `cubemath.h`
against the same exported function of the reference build, on millions of random inputs; (b) whole evaluations against its `GeneralEvaluationE` and
`GeneralCubeDecisionE`, called directly so that no printed rounding intervenes; (c) planted faults in both.

### 16.5 Easy to get wrong

- *Ties between plays.* With the cube gnubg compares the cubeful equity, then the cubeless one; both must be kept.
- *`mwc2eq` before plays are compared* can make two plays tie that were not tied, so it must not be skipped as monotone.
- *The cube efficiency depends on the depth asked for at the top* (2 plies or more, or less), not the ply reached.
- *Two-sided bearoff positions end the search in money play and do not in match play.*

### 16.6 Results

Output files: `results/2026-12-10-cube/`.

**Exact.** 110 cube situations: money with and without Jacoby, match scores with Crawford, post-Crawford,
2-away 2-away and cubes to 8, centred and owned.

| | evaluations | cube decisions | differing in any bit |
|---|---|---|---|
| formulas alone | 4,004,000 | | 0 |
| 0-ply | 60,000 | 29,251 | 0 (see below) |
| 1-ply | 20,000 | 9,747 | 0 |
| 2-ply | 8,000 | 3,899 | 0 |
| 3-ply | 500 | 249 | 0 |
| 4-ply | 120 | 54 | 0 |
| two-sided bearoff only, 0-ply and 2-ply | 23,000 | 11,209 | 0 |

The play of a roll through the Normal filter: 12,980 positions at 0, 1 and 2 plies, another play than gnubg's in 4, each a tie to the last bit
(gnubg leaves ties to the C library's sort).

**A gnubg cache fault found on the way.** The first 0-ply run showed two differences of up to 0.6: gnubg's cache files a 1-point match and Jacoby-off money under
one key, so a process that has done both can answer the one with the other. With its cache emptied between situations there are none.

**Planted faults:** 13 of 14 caught, one of them only after the bearoff set was added. The one not caught (comparing plays by match equity without turning it back into
equity) changed nothing in 5,900 positions.

**Races and bearoffs are on the card now:** 20,500 cubeless 2-ply positions a second on the mixed set (two streams), from 2,400; level with contact.

| cubeful, a second | contact: GPU | ten gnubgs | gain | every kind: GPU | ten gnubgs | gain |
|---|---|---|---|---|---|---|
| 2-ply | 14,950 | 1,100 | 13.6 | 14,422 | 1,229 | 11.7 |
| 3-ply | 1,055 | 66.1 | 15.9 | 1,205 | 91.0 | 13.2 |
| 4-ply | 53 | 4.2 | 12.4 | 30 | 4.0 | 7.5 |

One stream; gnubg as ten processes on the five cores. One position alone: 1.1, 2.6 and 20 ms.

`gpu/estimate_rollout.py` timed the card's work for a rollout before the loop was written, and gave about 10 to 15 times. The loop itself is timed in 17.6.

## 17. The rollout loop (2026-12-10)

### 17.1 What it copies

gnubg's cubeful rollout with variance reduction, quasi-random dice, 2-ply play and cube with pruning, and the Normal filter. No truncation but the two-sided bearoff
database (money only); no beavers; Jacoby in money play. At least 144 games, then stop a play once the standard errors of its cubeless *and* cubeful equity are 0.008 or
less; at most 1,296.

It is `BasicCubefulRollout()` with all games of all plays taking one turn together.

| a turn | on the card |
|---|---|
| stop in the two-sided database (money) | 0-ply, with the cube |
| cube: a 2-ply decision where the side may double | `yg_gc_eval`, then gnubg's `FindBestCubeDecision()` with its optional, too-good and no-gammon cases |
| luck: each of 21 rolls' best play at 0-ply, **no pruning**, then at 1-ply | a level with pruning off, then `yg_gc_eval` at 1-ply, both with the shallow cube efficiency |
| the dice | gnubg's own: its shuffled lists from its seed (ISAAC), then its Mersenne Twister past turn 128 |
| the play, 2-ply through the filter | `yg_gc_best` |

### 17.2 The dice are gnubg's

Unlike the CPU engine's (4.3). A game's dice depend only on the seed, the game's number and the turn, so copying the generator gives the **same games**. That allows a
stronger check than statistics: `BasicCubefulRollout()` is exported and takes its dice lists as an argument, so the same game goes through gnubg's own function and
ours, and all seven numbers of its result (five chances, cubeless and cubeful equity, variance reduction added in) are compared bit for bit.

### 17.3 What is reported

Per play: games, the five chances, cubeless and cubeful equity (match: match equity as well), each with its standard error. Between plays: gnubg's joint standard error
(the two added in squares) and the **paired** one, from the game-by-game differences: both plays meet the same dice, so it is usually smaller and is the honest one.

### 17.4 Easy to get wrong

- *Ties.* A play chosen differently sends a game elsewhere. gnubg's sort is stable here, and each filter step starts from the order the last left.
- *Variance reduction's sums.* The machine code does (sum - this roll) + mean, not sum + (mean - this roll).
- *The stop rule.* gnubg looks after every game, ours after each round of 144, so ours can play up to 143 games more. Never fewer.
- *Standard errors are a little too large:* they suppose independent games, and quasi-random dice are spread on purpose. So z scores should spread less than 1.
- *The check must not be our own code twice.* The reference is gnubg's compiled function. Only the dice lists are ours in both, and those are checked against gnubg's own
  rollout command.

### 17.5 What will count as failure (written before any comparison was run)

1. Any game, same dice, with any bit differing, that is not a tie to the last bit between plays.
2. Statistics, with *different* seeds, 24 or more decisions, 1,296 games each. Three sets of z = (ours - gnubg's) / sqrt(both errors squared), one a decision so that they are
   independent: the first alternative's cubeful equity; the difference between the two (joint error); the first's win chance. A set fails if its mean is off by more than
   2.58 / sqrt(decisions), or its sum of squares is above the 99% point of chi-square, or any |z| > 3.5. (No lower limit: see 17.4.)
3. Variance reduction off: the same decisions' equity must agree with it on, by the same three rules.

### 17.6 Results

Output files: `results/2026-12-10-roll/`. Use: `gpu/roll.py`.

**The same dice give gnubg's own rollout, exactly.** 4,800 games of 240 generated positions (money and match, plays and both sides of a cube decision, variance reduction on and off; the longest 219
turns), and 2,160 that end at once with a gammon: every game's seven numbers the same bits as gnubg's `BasicCubefulRollout()`. And against gnubg's rollout *command* at 1,296 games: the
equities agree to all six decimals printed in money play, and to 0.00001 in match play (gnubg adds its games up in single precision).

gnubg on several threads with its stop rule on is less repeatable than this: which games are in when it stops depends on the threads.

**Planted faults:** 17 of 17 caught; one (the Jacoby rule when a game ends with the cube in the middle) only once the gammon set was added.

**By standard errors, different seeds, 28 decisions, 1,296 games (limits as written in 17.5):**

| | mean z (limit 0.49) | spread | sum of squares (limit 48.3) | largest (limit 3.5) |
|---|---|---|---|---|
| ours against gnubg: equity | -0.01 | 0.81 | 17.8 | 2.05 |
| difference between plays | +0.13 | 0.94 | 24.4 | 2.22 |
| win chance | +0.18 | 0.75 | 16.0 | 1.73 |
| variance reduction off against on: equity | -0.18 | 0.78 | 17.4 | 1.79 |
| difference between plays | -0.12 | 0.71 | 14.1 | 1.92 |
| win chance | -0.20 | 0.71 | 14.9 | 1.57 |

All pass. Mean standard error of the equity 0.0059 (gnubg 0.0062); with variance reduction off, 0.030 at four times the games. Of a difference: joint 0.0088, paired 0.0078.

**Complete rollouts, 1,296 games of each of two plays, seconds** (gnubg on ten threads, 99% of them its own):

| decision | gnubg | one stream | two | three | gain, two streams |
|---|---|---|---|---|---|
| 101 money | 76.1 | 6.1 | 4.8 | 4.5 | 15.8 |
| 105 money | 208.0 | 14.4 | 11.4 | 11.1 | 18.2 |
| 110 money | 36.4 | 3.7 | 3.0 | 2.8 | 12.2 |
| 119 money | 152.5 | 14.8 | 11.4 | 10.8 | 13.3 |
| 101 match | 96.7 | 7.0 | 5.2 | 4.9 | 18.5 |
| 105 match | 155.4 | 10.6 | 8.6 | 8.1 | 18.2 |
| 119 match | 172.7 | 16.0 | 11.9 | 11.1 | 14.6 |
| total | 897.8 | 72.6 | 56.3 | 53.2 | 15.9 |

With the stop rule (0.008, from 144 games), money, two streams: 17.0 / 1.6, 88.0 / 5.6, 8.0 / 1.1, 133.1 / 13.2 s: 246.1 / 21.5 = 11.5 times. Less, because the batches
are smaller and a round of 144 can run past the point where gnubg would stop.

**Longest single launch: 3.0 ms**, odd positions included (`launches.txt`).

Where the time goes: about two thirds is choosing plays at 2-ply.
