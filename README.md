# yourgo-rollouts

[GNU Backgammon](https://www.gnu.org/software/gnubg/)'s rollouts, on an NVIDIA graphics card.

```python
# from this folder, with the Python that has gnubg (see Setup)
import sys; sys.path.insert(0, "gpu")
import gnubg, roll, cube_tables

R = roll.Roller(streams=2)
board = gnubg.position_from_id("4HPwATDgc/ABMA")    # the side on roll second
cube = cube_tables.cube(jacoby=1)                   # money, the cube centred, player 0 on roll
print(R.double(board, cube, trials=1296))           # 1: no double. 2: double, take
```

`R.plays(positions, cube)` compares plays: `positions` are the boards after each of them. `trials`, `minimum` and `limit` set the stop rule, `seed` the dice.

- **The same answers as gnubg.** With the same seed, 6,960 whole games matched gnubg's own rollout function bit for bit, and full 1,296-game rollouts matched
  its command to the six decimals it prints (0.00001 in match play).
- **Faster.** Seven rollouts of 1,296 games of each of two plays took gnubg 898 s on ten threads of a Ryzen 5 5600X, and an RTX 3080 56 s: 16 times. With a stop rule, 11 times.
- **What it plays.** Money and match, cubeful, 2-ply play and cube, variance reduction, gnubg's own dice. No beavers, no truncation, no GUI. The interfaces may change.

"gnubg" here is [a fork of it](https://github.com/themrb/gnubg) with fixes that change some answers, so expect differences from GNU's own release.

## Setup

- Linux on x86-64 with AVX2 and FMA, `make`, gcc, and **gcc 14** (another compiler changes gnubg's last bits).
- An NVIDIA card with its ordinary driver; no CUDA toolkit. Only an RTX 3080 has been tried. For a card outside the RTX 30 series, change `-arch=sm_86` in `gpu/build_kernel.py`.
- A Python with that fork's gnubg, whose network and bearoff databases are used. Building it needs the GLib and GMP headers (`libglib2.0-dev` and `libgmp-dev` on Debian and Ubuntu):

  ```bash
  git clone --recurse-submodules https://github.com/themrb/gnubg-pypi && cd gnubg-pypi
  CC=gcc-14 CXX=g++-14 pip install . -Csetup-args=-Dsimd=avx -Csetup-args=-Dsimd_fast_math=false
  ```

Then, in this folder:

```bash
gpu/setup.sh                                                   # NVIDIA's kernel compiler and numpy, in .venv-gpu here (223 MB)
make                                                           # build/libyg.so
.venv-gpu/bin/python gpu/build_kernel.py build/yg_gpu.cubin    # the card's program
```

## Check it

Run these on your own build first. The results here came from an earlier state of the fork, before it took in GNU's changes of December 2026.

```bash
python3 tests/equiv_eval.py 2000000 11      # the evaluator against gnubg, bit for bit
python3 gpu/prove_cubeful.py 2 8000 5       # cubeful evaluations and cube decisions at 2-ply
python3 gpu/prove_rollout.py 12 10          # whole games against gnubg's BasicCubefulRollout()
```

[DESIGN.md](DESIGN.md) says how each part works and was checked; `results/` has the output.

## Credits

An independent companion to GNU Backgammon, built on its code and its network, with thanks to its authors. Please bring questions and bugs about this program here
rather than to the gnubg mailing list.

GPL version 3 or later, as gnubg is ([COPYING](COPYING)). [LICENSE](LICENSE) says what comes from where; [LICENSE.SFMT](LICENSE.SFMT) covers the random number generator.
Maintained by [themrb](https://github.com/themrb). Written by an AI assistant (Claude), December 2026.
