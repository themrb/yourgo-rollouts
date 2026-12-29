"""look.py MAT GAME STEPS PLIES : one look at a move by gnubg (one thread, the Normal move filter), in this process's gnubg. STEPS `next`s from the game's start. Prints its seconds.
PLIES may be 5: gnubg has no 5-ply filter of its own and uses the 4-ply one's four levels, then no filter."""
import sys, time, gnubg
mat, game, steps, plies = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
F = ((1, 0, 0, 12, 0.24), (2, 0, 0, 12, 0.24), (2, 1, 0, 6, 0.12), (3, 0, 0, 16, 0.32), (3, 1, 0, 8, 0.16), (3, 2, 0, 4, 0.06),
     (4, 0, 0, 16, 0.32), (4, 1, 0, 12, 0.16), (4, 2, 0, 6, 0.08), (4, 3, 0, 4, 0.06))
c = gnubg.command
for x in ("set output output off", "set jacoby on", "set beavers 0", "set threads 1", f"set analysis chequerplay evaluation plies {plies}",
          f"set analysis cubedecision evaluation plies {plies}", *(f"set analysis movefilter {p} {l} {a} {e} {t:.3g}" for p, l, a, e, t in F),
          f"import mat {mat}", "first game", *["next game"] * (game - 1), *["next"] * steps): c(x)
import os
t = time.monotonic(); cpu = time.process_time(); c("analyse move"); print(f"LOOK {os.path.basename(mat)} game {game} step {steps} plies {plies} seconds {time.monotonic() - t:.2f} cpu {time.process_time() - cpu:.2f}", flush=True)
os._exit(0)
