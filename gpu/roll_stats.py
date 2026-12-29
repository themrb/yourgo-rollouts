"""roll_stats.py decisions|gpu|gnubg|noluck|sum DIR [--workers W] : the rollout loop against gnubg's, by standard errors (DESIGN.md 17.5), on 28 generated decisions: money and match, contact and race, plays and cube decisions, 1,296 games of each alternative.
decisions: chooses them. gpu: ours. gnubg: gnubg's own BasicCubefulRollout(), one-thread processes, another seed. noluck: ours, variance reduction off, 5,184 games. sum: the comparison."""
import ctypes, json, math, multiprocessing as mp, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT + "/bench"]
mode, DIR = sys.argv[1], sys.argv[2]; N = 1296; os.makedirs(DIR, exist_ok=True); DEC = DIR + "/decisions.json"
J = dict(jacoby=1); WANT = [("play", "contact", J, 8), ("play", "contact", dict(jacoby=1, nCube=2, owner=0), 1), ("play", "contact", dict(jacoby=1, nCube=2, owner=1), 1), ("play", "race", J, 3), ("cube", "contact", J, 2), ("cube", "race", J, 1), ("play", "contact", dict(matchto=7, score=(2, 3)), 3), ("play", "contact", dict(matchto=5, score=(4, 2), crawford=1), 2),
        ("play", "contact", dict(matchto=5, score=(4, 2), move=1), 2), ("play", "contact", dict(matchto=9, score=(1, 5), nCube=2, owner=1, move=1), 1), ("play", "race", dict(matchto=7, score=(2, 3)), 2), ("cube", "contact", dict(matchto=7, score=(2, 3)), 1), ("cube", "contact", dict(matchto=11, score=(4, 6), move=1), 1)]
def rolled(d, ct):
    """what is rolled out: (board with the side on roll second, its cube), a cube decision first?, results for the other side?, the unit of cube"""
    ci = ct.cube(**d["cube"])
    if d["kind"] == "cube": _, dd = ct.state_of(ci); return [(d["board"], ci), (d["board"], dd)], 0, 0, ci
    op = ct.cube(ci.nCube, ci.fCubeOwner, 1 - ci.fMove, ci.nMatchTo, (ci.s0, ci.s1), ci.fCrawford, ci.fJacoby); return [(p[::-1], op) for p in d["plays"]], 1, 1, ci
def choose():
    import cube_tables as ct, yg, roll; R = roll.Roller(1); L = R.L; rng = random.Random(20261210); n = 60000; B = (yg.Board * n)(); L.yg_gen_positions(4711, n, B, 3, 0); out = []
    for kind, where, kw, count in WANT:
        while count:
            b = B[rng.randrange(n)]; tup = lambda x: [list(x[0]), list(x[1])]
            if L.yg_classify(b) != (10 if where == "contact" else 8): continue
            ci = ct.cube(**kw); d = dict(kind=kind, where=where, cube=kw)
            if kind == "play":
                dice = (rng.randint(1, 6), rng.randint(1, 6)); M = (yg.Board * 4096)(); m = L.yg_moves(b, max(dice), min(dice), M, 4096)
                if m < 3: continue
                S = (yg.Board * m)(); O = (yg.Out5 * m)()
                for i in range(m): S[i][0][:], S[i][1][:] = M[i][1][:], M[i][0][:]
                L.yg_eval(S, m, O, 0); e = sorted(range(m), key=lambda i: 2 * O[i][0] + O[i][1] + O[i][2] - O[i][3] - O[i][4]); w = O[e[0]][0]
                if not 0.2 < w < 0.8: continue
                d.update(dice=dice, plays=[tup(M[e[0]]), tup(M[e[1]])])
            else:
                _, dd = ct.state_of(ci); R.tables([ci, dd]); a = [R.alt(b, x, ci.nCube) for x in (ci, dd)]; K = (ctypes.c_uint32 * 7)(*a[0].key); O = (ctypes.c_float * 32)(); L.yg_gc_eval(0, K, 1, 1, 1, O); st = [(x.key[6] >> 9) & 15 for x in a]; nd, dt = O[5 + st[0]], O[5 + st[1]] * (1 if ci.nMatchTo else 2)
                if abs(nd - dt) > (0.04 if ci.nMatchTo else 0.12) or (not ci.nMatchTo and (nd > 0.9 or nd < 0.2)): continue
                d.update(board=tup(b))
            out.append(d); count -= 1
    json.dump(out, open(DEC, "w")); print(len(out), "decisions")
def ours(luck, n, tag, seed0):
    import cube_tables as ct, roll; R = roll.Roller(2)
    for i, d in enumerate(json.load(open(DEC))):
        alts, top, inv, ci = rolled(d, ct); R.tables([c for _, c in alts]); r = R.run([R.alt(b, c, ci.nCube) for b, c in alts], seed0 + i, top, inv, [ci] * 2 if inv else [c for _, c in alts], cube_rollout=not inv, trials=n, limit=None, luck=luck)
        json.dump(dict(alts=[{k: s[k] for k in ("n", "mean", "se", "equity", "equity_se")} for s in r.alts], seconds=r.seconds, diff=r.difference(0, 1), turns=R.turns, longest=R.stat.longest), open(f"{DIR}/{tag}-{i}.json", "w")); print(tag, i, d["kind"], d["where"], d["cube"], f"{r.seconds:.1f} s", [f"{s['equity']:+.4f} ({s['equity_se']:.4f})" for s in r.alts], flush=True)
def worker(q, out):
    import prove_rollout as pr; ct, G = pr.setup(); import roll, yg; L = yg.load(); D = roll.Lists(); D.seed = -1
    while True:
        x = q.get()
        if x is None: break
        i, a, d, trials = x; alts, top, inv, ci = rolled(d, ct); b, c = alts[a]; seed = 500000 + i; board = yg.board_from_tuple(b)
        if D.seed != seed: L.yg_dice_lists(seed, ctypes.byref(D))
        res = []
        for t in trials:
            o = list(pr.play(G, ct, board, c, top, ci.nCube, D, seed, t, 1))
            if inv: o = [1 - o[0], o[3], o[4], o[1], o[2], -o[5], 1 - o[6] if c.nMatchTo else -o[6]]
            res.append((t, o))
        out.put((i, a, res))
    out.close(); out.join_thread(); os._exit(0)
def gnubgs(W):
    cx = mp.get_context("spawn"); q, out = cx.Queue(), cx.Queue(); ps = [cx.Process(target=worker, args=(q, out)) for _ in range(W)]; [p.start() for p in ps]; D = json.load(open(DEC)); need = {}; got = {}
    for i, d in enumerate(D):
        if os.path.exists(f"{DIR}/gnubg-{i}.json"): continue
        need[i] = 0; got[i] = [{}, {}]
        for t in range(0, N, 18):
            for a in (0, 1): q.put((i, a, d, list(range(t, t + 18)))); need[i] += 1
    [q.put(None) for _ in ps]
    import cube_tables as ct, roll
    while need:
        i, a, r = out.get(); got[i][a].update(dict(r)); need[i] -= 1
        if not need[i]:
            alts, top, inv, ci = rolled(D[i], ct); res = roll.Result([[got[i][a][t] for t in range(N)] for a in (0, 1)], [ci] * 2 if inv else [c for _, c in alts], not inv, 0.0, 0); json.dump(dict(alts=[{k: s[k] for k in ("n", "mean", "se", "equity", "equity_se")} for s in res.alts], diff=res.difference(0, 1)), open(f"{DIR}/gnubg-{i}.json", "w")); del need[i], got[i]; print("gnubg", i, flush=True)
    os._exit(0)
def total(tag, ref="gnubg"):
    D = json.load(open(DEC)); ix = [i for i in range(len(D)) if os.path.exists(f"{DIR}/{tag}-{i}.json") and os.path.exists(f"{DIR}/{ref}-{i}.json")]; X = [(D[i], json.load(open(f"{DIR}/{tag}-{i}.json")), json.load(open(f"{DIR}/{ref}-{i}.json"))) for i in ix]; n = len(X); fail = []; print(f"{tag} against {ref}: {n} decisions")
    def rep(name, zs):
        z = [x for x in zs if x is not None]; m = len(z); mean = sum(z) / m; ss = sum(x * x for x in z); k = 2.3263 ; crit = m * (1 - 2 / (9 * m) + k * math.sqrt(2 / (9 * m))) ** 3; bad = abs(mean) > 2.58 / math.sqrt(m) or ss > crit or max(map(abs, z)) > 3.5; fail.append(bad)
        print(f"  {name}: mean z {mean:+.3f} (limit {2.58/math.sqrt(m):.3f}), spread {math.sqrt(sum((x-mean)**2 for x in z)/(m-1)):.2f}, sum of squares {ss:.1f} (99% point of chi-square with {m}: {crit:.1f}), largest {max(z, key=abs):+.2f}, beyond 2: {sum(abs(x) > 2 for x in z)}: {'FAIL' if bad else 'pass'}")
    zz = lambda a, b, sa, sb: (a - b) / math.hypot(sa, sb) if math.hypot(sa, sb) > 1e-9 else None
    rep("first alternative's equity", [zz(o["alts"][0]["equity"], g["alts"][0]["equity"], o["alts"][0]["equity_se"], g["alts"][0]["equity_se"]) for _, o, g in X]); rep("difference between the two, joint error", [zz(o["diff"][0], g["diff"][0], o["diff"][1], g["diff"][1]) for _, o, g in X]); rep("first alternative's win chance", [zz(o["alts"][0]["mean"][0], g["alts"][0]["mean"][0], o["alts"][0]["se"][0], g["alts"][0]["se"][0]) for _, o, g in X])
    print("  -- not part of the test:"); keep = len(fail); rep("difference between the two, paired error", [zz(o["diff"][0], g["diff"][0], o["diff"][2], g["diff"][2]) for _, o, g in X]); rep("first alternative's gammons won", [zz(o["alts"][0]["mean"][1], g["alts"][0]["mean"][1], o["alts"][0]["se"][1], g["alts"][0]["se"][1]) for _, o, g in X]); rep("second alternative's equity", [zz(o["alts"][1]["equity"], g["alts"][1]["equity"], o["alts"][1]["equity_se"], g["alts"][1]["equity_se"]) for _, o, g in X])
    print(f"  mean absolute difference of equity {sum(abs(o['alts'][0]['equity'] - g['alts'][0]['equity']) for _, o, g in X)/n:.4f}; standard errors, mean: ours {sum(o['alts'][0]['equity_se'] for _, o, g in X)/n:.4f}, {ref} {sum(g['alts'][0]['equity_se'] for _, o, g in X)/n:.4f}; of the difference: joint {sum(o['diff'][1] for _, o, g in X)/n:.4f}, paired {sum(o['diff'][2] for _, o, g in X)/n:.4f}")
    for i, (d, o, g) in zip(ix, X): print(f"    {i:2d} {d['kind']:4s} {d['where']:7s} {str(d['cube']):62s} ours {o['alts'][0]['equity']:+.4f} {o['alts'][1]['equity']:+.4f}  {ref} {g['alts'][0]['equity']:+.4f} {g['alts'][1]['equity']:+.4f}  z {zz(o['alts'][0]['equity'], g['alts'][0]['equity'], o['alts'][0]['equity_se'], g['alts'][0]['equity_se']) or 0:+.2f}")
    return any(fail[:keep])
if __name__ == "__main__":
    if mode == "decisions": choose()
    if mode == "gpu": ours(1, N, "gpu", 1000)
    if mode == "noluck": ours(0, 5184, "noluck", 2000)
    if mode == "gnubg": gnubgs(int(sys.argv[sys.argv.index("--workers") + 1]))
    if mode == "sum": r = total("gpu"); r |= total("noluck", "gpu"); print("FAILED" if r else "passed")
    sys.stdout.flush(); os._exit(0)
