# yourgo-rollouts

[GNU Backgammon](https://www.gnu.org/software/gnubg/)'s rollouts, on an NVIDIA graphics card.

An independent companion to GNU Backgammon, built on its code and its network, with thanks to its authors. Please bring questions and bugs about this program
here rather than to the gnubg mailing list.

A rollout plays a position out many times to find what it is really worth. gnubg plays the games one after another on each processor thread; this plays all of
them together, a turn at a time, so that the card gets work by the hundred thousand positions.

- **The same answers.** With the same seed, 6,960 whole games gave the same bits as gnubg's own rollout function, and full 1,296-game rollouts its command's
  equities to the six decimals it prints (0.00001 in match play). Cubeful play and cube decisions at 2-ply, money and match, variance reduction, gnubg's own dice.
- **Faster.** Seven rollouts of 1,296 games of each of two plays: gnubg on ten threads of a Ryzen 5 5600X 898 s, an RTX 3080 56 s, 16 times. With a stop rule, 11 times.

[DESIGN.md](DESIGN.md) says how each was checked, with what was planted to see the checks fail, and `results/` has the output.

"gnubg" there is [a fork of it](https://github.com/themrb/gnubg) with fixes that change some answers, so expect small differences from GNU's own release.

## What it needs

- Linux on x86-64 with AVX2 and FMA, `make`, gcc, and **gcc 14** (gnubg's sums come out the same to the last bit only from the same compiler).
- An NVIDIA card with its ordinary driver; no CUDA toolkit. The kernels are compiled for `sm_86`, the RTX 30 series, and only a 3080 has been tried.
  For another card change `-arch=sm_86` in `gpu/build_kernel.py`, then run the checks below.
- A Python with that fork's gnubg in it. Building it also takes the headers of GLib and GMP (`libglib2.0-dev` and `libgmp-dev` on Debian and Ubuntu):

  ```bash
  git clone --recurse-submodules https://github.com/themrb/gnubg-pypi && cd gnubg-pypi
  CC=gcc-14 CXX=g++-14 pip install . -Csetup-args=-Dsimd=avx -Csetup-args=-Dsimd_fast_math=false
  ```

  The network and the bearoff databases are read from it. None of them is in this repository.

## Build

```bash
gpu/setup.sh                                                   # NVIDIA's kernel compiler and numpy, in .venv-gpu here (223 MB)
make                                                           # build/libyg.so
.venv-gpu/bin/python gpu/build_kernel.py build/yg_gpu.cubin    # the card's program
```

## Use

With the Python that has gnubg, from this folder:

```python
import sys; sys.path.insert(0, "gpu")
import gnubg, roll, cube_tables

R = roll.Roller(streams=2)
board = gnubg.position_from_id("4HPwATDgc/ABMA")    # the side on roll second
cube = cube_tables.cube(jacoby=1)                   # money, the cube centred, player 0 on roll
print(R.double(board, cube, trials=1296))           # 1: no double. 2: double, take
```

`R.plays(positions, cube)` compares plays: `positions` are the boards after each of them. `trials`, `minimum` and `limit` set the stop rule, `seed` the dice.

## Check it

```bash
python3 tests/equiv_eval.py 2000000 11      # the evaluator against gnubg, bit for bit
python3 gpu/prove_cubeful.py 2 8000 5       # cubeful evaluations and cube decisions at 2-ply
python3 gpu/prove_rollout.py 12 10          # whole games against gnubg's BasicCubefulRollout()
```

The checks were run against builds of that fork from before it took in GNU's changes of December 2026. The code used here is unchanged since, but run them on your own build first.

## What is where

- `src/`: the CPU's half, in C; `src/gnubg/` is gnubg's source, unchanged. `gpu/kernel.cu` and `gpu/search.cu`: the card's. `gpu/roll.py`: rollouts from Python.
- `tests/`, and `prove*.py` in `gpu/`: the comparisons with gnubg. `bench/`, `depth/`, `tools/`: timings, the 5-ply question of DESIGN.md 15, and helpers.

It is young code, for money and match play as described; no beavers, no truncation, no GUI. The interfaces may change.

## Who made it, and the licence

Maintained by [themrb](https://github.com/themrb). The code was written by an AI assistant (Claude) in December 2026.

GPL version 3 or later, as gnubg is: [LICENSE](LICENSE) says what comes from where, [COPYING](COPYING) is the licence itself, and
[LICENSE.SFMT](LICENSE.SFMT) is for the random number generator inside.
