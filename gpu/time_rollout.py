"""time_rollout.py gnubg|gpu|launches DIR [--streams N] : complete rollouts timed (DESIGN.md 17): generated decisions (results/2026-12-10-depth), money and at 2-3 in a match to 7; 1,296 games of two plays with no stop rule, and with the site's. gnubg: its own command on ten threads, its CPU share
noted, its numbers kept. gpu: the same plays with the same seed, so the answers can be compared too. launches: the longest single launch of each kernel."""
import ctypes, json, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT + "/bench"]
mode, DIR = sys.argv[1], os.path.abspath(sys.argv[2]); SEED = 4242; JOBS = [(d, "money", 0) for d in (101, 105, 110, 119)] + [(d, "match", 0) for d in (101, 105, 119)] + [(d, "money", 1) for d in (101, 105, 110, 119)]
real = os.dup(1)
def say(*x): os.write(real, (" ".join(map(str, x)) + "\n").encode())
name = lambda j: f"{DIR}/t-{j[0]}-{j[1]}-{'stop' if j[2] else 'full'}.json"
ROW = re.compile(r"\d+\. Rollout\s+(.+?)\s+Eq\.:\s+([-+][\d.]+)[^\n]*\n[^\n]*\n\s+\[[^\n]*\n[^\n]*\n\s+(\d+) games")
def flat(m): return tuple(x for p in m for x in p) if m and isinstance(m[0], tuple) else tuple(m)
def apply(t, mv):
    opp, me = list(t[0]), list(t[1])
    for k in range(0, len(mv) - 1, 2):
        if mv[k] <= 0: break
        me[mv[k] - 1] -= 1
        if mv[k + 1] > 0:
            o = 24 - mv[k + 1]
            if opp[o] == 1: opp[o] = 0; opp[24] += 1
            me[mv[k + 1] - 1] += 1
    return (tuple(opp), tuple(me))
if mode == "one":
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1); import gnubg; j = (int(sys.argv[3]), sys.argv[4], int(sys.argv[5])); d = json.load(open(f"{ROOT}/results/2026-12-10-depth/{j[0]}.json")); f = name(j) + ".txt"
    for c in ["set automatic game off", "set automatic roll off", "set automatic move off", "set automatic bearoff off", "set jacoby on", "set beavers 0", "set player 0 human", "set player 1 human", "set confirm new off", "set output digits 6", "set threads 10", "set export moves number 1000", "set analysis chequerplay evaluation plies 2", "set analysis cubedecision evaluation plies 0", f"set rollout seed {SEED}", "set rollout trials 1296", "set rollout cubeful on", "set rollout varredn on",
              "set rollout chequerplay plies 2", "set rollout cubedecision plies 2", *(["set rollout limit enable on", "set rollout limit minimumgames 144", "set rollout limit maxerror 0.008"] if j[2] else ["set rollout limit enable off"]), *(["new match 7", "set score 2 3"] if j[1] == "match" else ["new game"]), "set board " + d["position"], f"set dice {d['dice'][0]} {d['dice'][1]}"]: gnubg.command(c)
    ci = gnubg.cubeinfo(); b = gnubg.board(); gnubg.command("move " + d["plays"][0]); gnubg.command("previous"); gnubg.command("analyse move"); t = time.monotonic(); c = time.process_time(); gnubg.command("analyse rollout move 1 2"); s = time.monotonic() - t; c = time.process_time() - c; gnubg.command(f"export position text {f}"); rows = ROW.findall(open(f).read()); os.unlink(f)
    r = dict(cube={k: ci[k] for k in ("cube", "cubeowner", "move", "matchto", "score", "crawford")}, board=b, plays=[x[0] for x in rows], equity=[float(x[1]) for x in rows], games=[int(x[2]) for x in rows], seconds=s, cpu=c); json.dump(r, open(name(j), "w")); say(f"gnubg {j}: {s:.1f} s, CPU share {c / s / 10:.0%} of ten threads, games {r['games']}, equities {r['equity']}"); os._exit(0)
if mode == "gnubg":
    import subprocess
    for j in JOBS: subprocess.run([sys.executable, "-B", __file__, "one", DIR, str(j[0]), j[1], str(j[2])], stderr=subprocess.DEVNULL)
else:
    import gnubg, roll, cube_tables as ct; n = int(sys.argv[sys.argv.index("--streams") + 1]) if "--streams" in sys.argv else 1; R = roll.Roller(n)
    for j in JOBS if mode == "gpu" else [JOBS[1], JOBS[3], JOBS[6]]:
        g = json.load(open(name(j))); c = g["cube"]; ci = ct.cube(c["cube"], c["cubeowner"], c["move"], c["matchto"], tuple(c["score"]), c["crawford"], int(not c["matchto"])); r = R.plays([apply(g["board"], flat(gnubg.parse_move(p))) for p in g["plays"]], ci, seed=SEED, limit=0.008 if j[2] else None); eq = [s["equity"] for s in r.alts]
        if mode == "gpu": say(f"GPU, {n} streams, {j}: {r.seconds:.2f} s, gnubg {g['seconds']:.1f} s: {g['seconds'] / r.seconds:.1f} times (with all ten threads {g['cpu'] / 10 / r.seconds:.1f}); games {[s['n'] for s in r.alts]} (gnubg {g['games']}), equity {', '.join(f'{x:+.6f}' for x in eq)}, less gnubg's {', '.join(f'{x - y:+.6f}' for x, y in zip(eq, g['equity']))}; joint se {r.difference(0, 1)[1]:.4f}, paired {r.difference(0, 1)[2]:.4f}; cube {R.stat.t_cube:.1f} luck {R.stat.t_luck:.1f} play {R.stat.t_play:.1f}")
    if mode == "launches":
        # odd positions too: generated with many plays at random, whole levels of them
        import yg; L = R.L; B = (yg.Board * 60000)(); L.yg_gen_positions(99, 60000, B, 60, 0); P = [B[i] for i in range(0, 60000, 29) if L.yg_classify(B[i]) > 5][:2048]; m = len(P); Q = (yg.Board * m)(*P); K = (ctypes.c_uint32 * (7 * m))(); L.yg_pack(Q, m, K)
        ci = ct.cube(jacoby=1); R.tables([ci])
        for i in range(m): K[7 * i + 6] |= 0x8000 | R.num[(0, -1)] << 9
        O = (ctypes.c_float * (m * 21 * 20))(); L.yg_gc_eval(0, K, m, 2, 0, O); L.yg_gc_luck(0, K, m, O)
        for i in range(16):
            nm, most, sm, k = ctypes.c_char_p(), ctypes.c_double(), ctypes.c_double(), ctypes.c_long()
            if L.yg_launch(i, ctypes.byref(nm), ctypes.byref(most), ctypes.byref(sm), ctypes.byref(k)): say(f"{nm.value.decode()[2:]:10s} longest {most.value * 1e3:7.2f} ms, mean {sm.value / k.value * 1e3:.3f} ms, {k.value} launches")
os._exit(0)
