"""batch_sweep.py [OUT.json] : this engine's cubeless 0-ply rollout (variance reduction, truncated at 10 plies) from
the opening position after 31: 8/5 6/5, at several lock-step batch sizes, exact and FMA sums, 1 thread and $JOB_THREADS;
and the same played to the end; once without the table of evaluated positions. Trials per second and evaluations per second. SWEEP=short: batch 16 only. Run through `job run`."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yg
T = int(os.environ.get("JOB_THREADS", "1")); L = yg.load()
# after 31: 8/5 6/5, the other side to roll
me = [0, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0]
opp = [0, 0, 0, 0, 2, 4, 0, 2, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0]
b = yg.board_from_tuple((tuple(opp), tuple(me)))
R = []
def run(trials, trunc, threads, mode, batch, nocache=0):
    best = None
    for _ in range(3):
        o = yg.RolloutOpts(trials, trunc, 1, 1, threads, mode, 9, batch, nocache); r = yg.RolloutResult(); L.yg_rollout(b, o, r)
        if best is None or r.seconds < best["seconds"]:
            best = {"trials": trials, "truncate": trunc, "threads": threads, "mode": ["exact", "fma"][mode], "batch": batch, "table": not nocache, "seconds": r.seconds,
                    "trials_per_second": trials / r.seconds, "evaluations_per_second": r.fresh_evals / r.seconds, "evaluations_per_trial": r.fresh_evals / trials, "candidates_per_trial": r.evals / trials,
                    "plays_per_trial": r.plays / trials, "equity": r.mean[5], "se": r.se[5]}
    R.append(best)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in best.items()}, flush=True)
for threads in sorted({1, T}):
    n = 1296 * (1 if threads == 1 else 8)
    for batch in ((16,) if os.environ.get("SWEEP") == "short" else (1, 4, 16, 64, 256)):
        run(n, 10, threads, 0, batch)
    run(n, 10, threads, 0, 16, 1)
    run(n, 10, threads, 1, 16)
    run(n // 4, 0, threads, 0, 16)
if len(sys.argv) > 1: json.dump(R, open(sys.argv[1], "w"), indent=1)
