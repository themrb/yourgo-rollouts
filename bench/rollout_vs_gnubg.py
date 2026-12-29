"""rollout_vs_gnubg.py OUT.json [--decisions K] [--trials N] [--truncate T] [--threads X] [--seed S] [--mode exact|fma]

The same cubeless 0-ply rollouts by gnubg and by this engine, timed and compared.

K generated contact positions, each with a random roll. gnubg (the installed module, in this process) analyses the
play at 0-ply and rolls out its three best plays: `analyse rollout move 1 2 3`, cubeless, 0-ply play, variance
reduction on, quasi-random dice, N trials each, truncated after T plies (0: played to the bearoff databases), with X
threads. This engine then rolls out the same three positions with the same settings and X threads (each with its own
seed; gnubg uses one seed for the three). gnubg's seconds are those of the rollout command alone.

Reported: trials per second for each; for every rolled-out position and each of the six numbers (five chances and
the cubeless equity) the difference in joint standard errors, z = (ours - gnubg's) / sqrt(se_ours^2 + se_gnubg^2).
If the two engines estimate the same thing, the z are spread like a standard normal: mean 0, standard deviation 1,
about 5 in 100 beyond 2."""
import sys, os, re, time, json, argparse, random, statistics, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--decisions", type=int, default=12)
ap.add_argument("--trials", type=int, default=1296); ap.add_argument("--truncate", type=int, default=10)
ap.add_argument("--threads", type=int, default=int(os.environ.get("JOB_THREADS", "1"))); ap.add_argument("--seed", type=int, default=5)
ap.add_argument("--mode", default="exact"); ap.add_argument("--batch", type=int, default=16); ap.add_argument("--nocache", type=int, default=0)
a = ap.parse_args()
work = tempfile.mkdtemp(prefix="ygro-", dir=os.path.dirname(os.path.abspath(a.out)))      # gnubg's log and exports, beside OUT
real = os.dup(1); log = os.open(os.path.join(work, "gnubg.log"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
os.dup2(log, 1); os.dup2(log, 2)
def say(*x): os.write(real, (" ".join(map(str, x)) + "\n").encode())
import yg, gnubg
L = yg.load(); rng = random.Random(a.seed)

def apply(t, mv):
    opp, me = list(t[0]), list(t[1])
    for k in range(0, len(mv) - 1, 2):
        f, to = mv[k], mv[k + 1]
        if f <= 0: break
        me[f - 1] -= 1
        if to > 0:
            o = 23 - (to - 1)
            if opp[o] == 1: opp[o] = 0; opp[24] += 1
            me[to - 1] += 1
    return (tuple(opp), tuple(me))

def cmd(c): gnubg.command(c)
for c in ["set automatic game off", "set automatic roll off", "set automatic move off", "set automatic bearoff off", "set automatic crawford off",
          "set jacoby off", "set cube use off", "set player 0 human", "set player 1 human", "set confirm new off",
          f"set threads {a.threads}", "set output digits 6", "set export moves number 1000",
          "set analysis chequerplay evaluation plies 0", "set analysis chequerplay evaluation cubeful off",
          f"set rollout trials {a.trials}", "set rollout cubeful off", "set rollout varredn on", "set rollout quasirandom on",
          "set rollout chequerplay plies 0", "set rollout cubedecision plies 0", "set rollout limit enable off",
          # without these gnubg's "cubeless" rollout still picks its plays by cubeful 0-ply equity (rollout.c copies
          # the play settings as the user left them, cubeful by default), and so plays another game than ours
          "set rollout chequerplay cubeful off", "set rollout cubedecision cubeful off",
          "set rollout truncation chequerplay cubeful off", "set rollout truncation cubedecision cubeful off",
          "set rollout truncation enable " + ("on" if a.truncate else "off"), f"set rollout truncation plies {a.truncate or 10}",
          "set rollout truncation chequerplay plies 0", "set rollout truncation cubedecision plies 0",
          "set rollout bearofftruncation exact on", "set rollout bearofftruncation onesided on", f"set rollout seed {a.seed}"]:
    cmd(c)
ci = gnubg.cubeinfo(1, -1, 1, 0, (0, 0), 0); ec = gnubg.evalcontext(0, 0, 1, 0, 0.0)
NP = 4000
pool = (yg.Board * NP)(); L.yg_gen_positions(a.seed * 977 + 1, NP, pool, 10, 0)
ROW = re.compile(r"^\*?\s+(\d+)\. Rollout\s+(.+?)\s+Eq\.:.*\n\s+([\d.]+) ([\d.]+) ([\d.]+) - ([\d.]+) ([\d.]+) ([\d.]+) CL\s+([-+\d.]+)\s*\n\s+\[([\d.]+) ([\d.]+) ([\d.]+) - ([\d.]+) ([\d.]+) ([\d.]+) CL\s+([\d.]+)\]", re.M)
rows = []; g_seconds = o_seconds = 0.0; g_trials = o_trials = 0; o_evals = 0; done = 0; tries = 0
while done < a.decisions and tries < NP:
    i = rng.randrange(NP); tries += 1
    if L.yg_classify(pool[i]) != 10: continue
    t = (tuple(pool[i][0]), tuple(pool[i][1])); d0, d1 = rng.randint(1, 6), rng.randint(1, 6)
    ms = gnubg.find_best_moves(t, ci, ec, (d0, d1))
    if len(ms) < 3 or any(len(m["move"]) % 2 or 0 in m["move"] for m in ms[:3]): continue
    cmd("new game"); cmd("set board " + gnubg.position_id(t)); cmd(f"set dice {d0} {d1}")
    b = gnubg.board()
    if b != t:
        say("board not as set, skipping", gnubg.position_id(t)); continue
    cmd("move " + gnubg.move_tuple_to_string(ms[0]["move"], t)); cmd("previous"); cmd("analyse move")
    t0 = time.perf_counter(); cmd("analyse rollout move 1 2 3"); gs = time.perf_counter() - t0
    f = os.path.join(work, f"d{done}.txt")
    cmd(f"export position text {f}")
    found = ROW.findall(open(f).read())
    if len(found) != 3:
        say("could not read gnubg's rollout of", gnubg.position_id(t), d0, d1, "found", len(found)); continue
    g_seconds += gs; g_trials += 3 * a.trials
    for mi, m in enumerate(found):
        mv = gnubg.parse_move(m[1])
        flat = tuple(x for pair in mv for x in pair) if mv and isinstance(mv[0], tuple) else tuple(mv)
        after = apply(t, flat)
        bo = yg.board_from_tuple((after[1], after[0]))       # the other side on roll
        o = yg.RolloutOpts(a.trials, a.truncate, 1, 1, a.threads, 1 if a.mode == "fma" else 0, a.seed + 1000 * done + 7919 * mi, a.batch, a.nocache)
        r = yg.RolloutResult(); L.yg_rollout(bo, o, r)
        o_seconds += r.seconds; o_trials += a.trials; o_evals += r.fresh_evals
        # ours is for the side on roll after the play; turn it to the mover's side
        om = [1 - r.mean[0], r.mean[3], r.mean[4], r.mean[1], r.mean[2], -r.mean[5]]
        ose = [r.se[0], r.se[3], r.se[4], r.se[1], r.se[2], r.se[5]]
        gm = [float(m[2]), float(m[3]), float(m[4]), float(m[6]), float(m[7]), float(m[8])]
        gse = [float(m[9]), float(m[10]), float(m[11]), float(m[13]), float(m[14]), float(m[15])]
        z = [(om[k] - gm[k]) / ((ose[k] ** 2 + gse[k] ** 2) ** 0.5) if ose[k] + gse[k] > 0 else 0.0 for k in range(6)]
        rows.append({"position": gnubg.position_id(t), "roll": [d0, d1], "play": m[1], "gnubg": gm, "gnubg_se": gse, "ours": om, "ours_se": ose, "z": z})
    done += 1
    say(f"decision {done}: gnubg {gs:.2f} s for 3 x {a.trials}; equity ours {rows[-3]['ours'][5]:+.4f} gnubg {rows[-3]['gnubg'][5]:+.4f} (se {rows[-3]['ours_se'][5]:.4f}, {rows[-3]['gnubg_se'][5]:.4f})")
zs = [z for r in rows for z in r["z"] if z != 0.0]; ze = [r["z"][5] for r in rows]
R = {"settings": vars(a), "rollouts": len(rows), "gnubg_trials_per_second": g_trials / g_seconds, "ours_trials_per_second": o_trials / o_seconds,
     "speedup": (o_trials / o_seconds) / (g_trials / g_seconds), "ours_evaluations_per_second": o_evals / o_seconds,
     "ours_evaluations_per_trial": o_evals / o_trials,
     "z_all": {"n": len(zs), "mean": statistics.mean(zs), "sd": statistics.pstdev(zs), "beyond_2": sum(abs(z) > 2 for z in zs), "beyond_3": sum(abs(z) > 3 for z in zs), "largest": max(abs(z) for z in zs)},
     "z_equity": {"n": len(ze), "mean": statistics.mean(ze), "sd": statistics.pstdev(ze), "beyond_2": sum(abs(z) > 2 for z in ze), "largest": max(abs(z) for z in ze)},
     "mean_abs_equity_difference": statistics.mean(abs(r["ours"][5] - r["gnubg"][5]) for r in rows),
     "median_se_equity": {"ours": statistics.median(r["ours_se"][5] for r in rows), "gnubg": statistics.median(r["gnubg_se"][5] for r in rows)},
     "rows": rows}
json.dump(R, open(a.out, "w"), indent=1)
for k, v in R.items():
    if k != "rows": say(f"{k}: {v}")
os._exit(0)
