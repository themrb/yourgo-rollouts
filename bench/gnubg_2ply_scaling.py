"""gnubg_2ply_scaling.py MAT GAME RECORD THREADS TRIALS : gnubg's own time for a common kind of rollout (cubeful, variance reduction, 2-ply play and cube, truncated at 8 plies with a
2-ply evaluation), of the two best plays of one decision of a game, with THREADS threads. A fresh process.
Prints: threads, trials, seconds of the rollout command, process CPU seconds during it."""
import os, sys, time, re
mat, game, record, threads, trials = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
real = os.dup(1); log = os.open(os.devnull, os.O_WRONLY); os.dup2(log, 1); os.dup2(log, 2)
import gnubg
for c in ("set jacoby on", "set beavers 0", "set output digits 6", f"set threads {threads}", "set analysis chequerplay evaluation plies 2",
          "set analysis cubedecision evaluation plies 2", f"import mat {os.path.abspath(mat)}", "first game"):
    gnubg.command(c)
for _ in range(game - 1): gnubg.command("next game")
if record == 0: gnubg.command("next roll")
for _ in range(record): gnubg.command("next")
gnubg.command("analyse move")
for c in ("set rollout cubeful on", "set rollout varredn on", "set rollout seed 31415", "set rollout cubedecision plies 2", f"set rollout trials {trials}",
          "set rollout chequerplay plies 2", "set rollout truncation enable on", "set rollout truncation plies 8",
          "set rollout truncation chequerplay plies 2", "set rollout truncation cubedecision plies 2"):
    gnubg.command(c)
t = time.monotonic(); c0 = time.process_time(); gnubg.command("analyse rollout move 1 2"); s = time.monotonic() - t; cpu = time.process_time() - c0
os.write(real, f"threads {threads} trials {trials} x 2 plays: {s:.2f} s wall, {cpu:.2f} s CPU, {2 * trials / s:.2f} trials/s, {cpu / (2 * trials):.4f} CPU s per trial\n".encode())
os._exit(0)
