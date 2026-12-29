"""equiv_eval.py [N] [SEED] : our 0-ply cubeless evaluation against gnubg's, bit for bit, on N generated positions.

The oracle is the installed gnubg Python module (gnubg.evaluate at 0-ply, cubeless, and gnubg.classify). Positions
come from yg_gen_positions: games from the start by 0-ply choice with 0, 10 and 40 in 100 plays random, plus
gnubg-calibrate-style scattered boards. Prints, per class: positions, class disagreements, positions with any output
whose bits differ, the largest difference. Exit status 1 if anything differs in the exact mode.
Also reports how far the fused-multiply-add mode sits from gnubg (it is not expected to be identical)."""
import sys, os, struct, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))
import yg, gnubg
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1
L = yg.load()
ci = gnubg.cubeinfo(1, -1, 0, 0, (0, 0), 0); ec = gnubg.evalcontext(0, 0, 1, 0, 0.0)
NAMES = {0: "over", 4: "bearoff two-sided", 6: "bearoff one-sided", 8: "race", 9: "crashed", 10: "contact"}
stats = {}   # class -> [n, class_diff, bit_diff, max_abs, fma_bit_diff, fma_max_abs]
f32 = lambda x: struct.pack("f", x)
first_bad = []
t0 = time.time()
CH = 100000
parts = [(0, 0), (10, 0), (40, 0), (0, 1)]
done = 0
for pi, (rnd, cal) in enumerate(parts):
    want = N // len(parts)
    while want > 0:
        n = min(CH, want); want -= n
        B = (yg.Board * n)(); L.yg_gen_positions(SEED * 1000003 + pi * 7919 + want, n, B, rnd, cal)
        O = (yg.Out5 * n)(); L.yg_eval(B, n, O, 0)
        F = (yg.Out5 * n)(); L.yg_eval(B, n, F, 1)
        for i in range(n):
            t = (tuple(B[i][0]), tuple(B[i][1]))
            g = gnubg.evaluate(t, ci, ec); gc = gnubg.classify(t); oc = L.yg_classify(B[i])
            s = stats.setdefault(gc, [0, 0, 0, 0.0, 0, 0.0]); s[0] += 1
            if gc != oc: s[1] += 1
            o = O[i]; d = max(abs(o[k] - g[k]) for k in range(5))
            if any(f32(o[k]) != f32(g[k]) for k in range(5)):
                s[2] += 1; s[3] = max(s[3], d)
                if len(first_bad) < 5: first_bad.append((t, list(o), g[:5]))
            f = F[i]; d = max(abs(f[k] - g[k]) for k in range(5))
            if d > 0: s[4] += 1; s[5] = max(s[5], d)
        done += n
        print(f"  {done} positions, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
print(f"{'class':20s} {'positions':>10s} {'class differs':>14s} {'bits differ':>12s} {'largest':>10s} | {'FMA mode differs':>17s} {'largest':>10s}")
bad = 0
for c in sorted(stats):
    s = stats[c]; bad += s[1] + s[2]
    print(f"{NAMES.get(c, c):20s} {s[0]:10d} {s[1]:14d} {s[2]:12d} {s[3]:10.2e} | {s[4]:17d} {s[5]:10.2e}")
tot = sum(s[0] for s in stats.values())
print(f"total {tot} positions; exact mode: {bad} differ from gnubg {gnubg.__version__ if hasattr(gnubg, '__version__') else ''}")
for t, o, g in first_bad: print("differs:", t, o, g)
sys.exit(1 if bad else 0)
