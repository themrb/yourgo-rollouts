"""prove_rollout.py ROOTS GAMES [SEED] [--workers W] [--cubin F] [--quiet] [--plies P] : whole games against the installed gnubg's own BasicCubefulRollout(), called directly with the same dice: all seven numbers of each game's result
(variance reduction on, and for a third of the roots off), bit for bit. ROOTS generated positions over money (Jacoby; cube centred, owned) and match cubes, as a play's rollout (a cube decision first) or a cube decision's
(none on the first turn; the doubled side's too); GAMES games of each."""
import collections, ctypes, json, multiprocessing as mp, os, random, struct, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT + "/bench"]
opt = lambda n, d: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
CFG = [dict(jacoby=1), dict(jacoby=1, nCube=2, owner=0), dict(jacoby=1, nCube=4, owner=1), dict(jacoby=0, move=1), dict(jacoby=1, move=1), dict(matchto=7, score=(2, 3)), dict(matchto=5, score=(4, 2), crawford=1), dict(matchto=5, score=(4, 2), move=1), dict(matchto=5, score=(2, 4)), dict(matchto=9, score=(1, 5), nCube=2, owner=1, move=1), dict(matchto=3, score=(1, 1)), dict(matchto=13, score=(4, 9), nCube=2, owner=0)]
def setup():
    import cube_tables as ct; G = ct.lib(); import gnubg; null = os.open(os.devnull, os.O_WRONLY); keep = os.dup(1); os.dup2(null, 1)
    for c in ("set rollout cubeful on", "set rollout varredn on", "set rollout chequerplay plies " + opt("--plies", "2"), "set rollout cubedecision plies " + opt("--plies", "2"), "set rollout quasirandom on", "set rollout truncation enable off", "set rollout limit enable off", "set beavers 0", "set threads 1"): gnubg.command(c)
    sys.stdout.flush(); ctypes.CDLL(None).fflush(None); os.dup2(keep, 1); return ct, G
def play(G, ct, board, ci, top, basis, lists, seed, trial, luck):
    """one game by gnubg: its seven numbers"""
    import yg; b = yg.Board.from_buffer_copy(board); o = (ctypes.c_float * 7)(); c = ct.CI.from_buffer_copy(ci); f = (ctypes.c_int * 1)(top); ctx = ctypes.c_void_p.in_dll(G, "rngctxRollout"); rc = ctypes.addressof(ctypes.c_char.in_dll(G, "rcRollout")); flags = ctypes.c_uint.from_address(rc + FLAGS); flags.value = flags.value | 2 if luck else flags.value & ~2
    G.InitRNGSeed(ctypes.c_uint((seed + (trial << 8)) & 0xffffffff), MERSENNE, ctx); G.BasicCubefulRolloutNoLocking(ctypes.byref(b), ctypes.byref(o), 0, trial, ctypes.byref(c), f, 1, ctypes.c_void_p(rc), None, basis, ctypes.byref(lists), ctx, None); return tuple(o)
FLAGS = 10 * 8 + 4 * 16 * 12; MERSENNE = 3       # rolloutcontext: ten evalcontexts and four move filters, then the flags (fCubeful, fVarRedn, ...)
def worker(q, out):
    ct, G = setup(); import roll
    while True:
        x = q.get()
        if x is None: break
        root, bb, kw, top, basis, seed, trials, luck = x; import yg; board = yg.Board.from_buffer_copy(bb); ci = ct.cube(**kw); D = roll.Lists(); roll.yg.load().yg_dice_lists(seed, ctypes.byref(D))
        for t in trials: out.put((root, t, play(G, ct, board, ci, top, basis, D, seed, t, luck)))
    out.close(); out.join_thread(); os._exit(0)
def main():
    a = []; skip = 0
    for x in sys.argv[1:]:
        if skip: skip = 0
        elif x in ("--workers", "--cubin", "--plies", "--ref"): skip = 1
        elif not x.startswith("--"): a.append(int(x))
    NR, NG, SEED = a[0], a[1], a[2] if len(a) > 2 else 1; W = int(opt("--workers", "1")); ref = opt("--ref", None); old = json.load(open(ref)) if ref and os.path.exists(ref) else None; W = 0 if old else W; rng = random.Random(SEED); cx = mp.get_context("spawn"); q, out = cx.Queue(), cx.Queue(); ps = [cx.Process(target=worker, args=(q, out)) for _ in range(W)]; [p.start() for p in ps]
    import cube_tables as ct, yg, roll; R = roll.Roller(1, opt("--cubin", None)); L = R.L; n = NR * 41 * 3; B = (yg.Board * n)(); L.yg_gen_positions(SEED * 733 + 1, n, B, 8, 0); pool = [B[i] for i in range(0, n, 41)]; con = [b for b in pool if L.yg_classify(b) == 10]; oth = [b for b in pool if 4 < L.yg_classify(b) < 10]; roots = []; tg = 0.0; longest = 0
    for r in range(NR):
        b = (oth if r % 4 == 3 and oth else con).pop(rng.randrange(len(oth if r % 4 == 3 and oth else con))); kw = dict(CFG[(r // 3) % len(CFG)]); ci = ct.cube(**kw); _, d = ct.state_of(ci); kind = "play"; top, basis = 1, ci.nCube
        if d is not None and r % 3 == 1: kind, top = "no double", 0
        if d is not None and r % 3 == 2: kind, top, basis = "double", 0, ci.nCube; kw.update(nCube=2 * ci.nCube, owner=1 - ci.fMove); ci = d
        if "--gammon" in sys.argv:      # games that end at once, the cube not yet turned, with a gammon or backgammon in them
            b = yg.Board(); b[1][0] = rng.choice((1, 2)); kind, top = "no double", 0; kw = dict(jacoby=r % 2, move=r // 2 % 2) if r % 3 else dict(matchto=7, score=(2, 3)); ci = ct.cube(**kw); basis = 1
            for _ in range(15): b[0][rng.randrange(6, 23)] += 1
        roots.append((b, kw, ci, kind, top, basis, rng.randrange(1, 10**6), 0 if r % 7 == 3 else 1, [rng.randrange(1296) for _ in range(NG)]))
    mine = {}
    for r, (b, kw, ci, kind, top, basis, seed, luck, trials) in enumerate(roots):
        R.tables([ci]); t = time.time(); alts = [R.alt(b, ci, basis)]
        for tr, o in zip(trials, R.games(alts, [(0, t) for t in trials], seed, top, 0, luck, int(opt("--plies", "2")))): mine[r, tr] = o
        longest = max(longest, R.stat.longest); tg += time.time() - t; q.put((r, bytes(b), kw, top, basis, seed, trials, luck))
    [q.put(None) for _ in ps]; st = collections.Counter(); bad = []; f = lambda v: struct.pack("7f", *v)
    ans = [tuple(x) for x in old] if old else [out.get() for _ in range(sum(len(x[8]) for x in roots))]
    if ref and not old: json.dump(ans, open(ref, "w"))
    for r, tr, o in ans:
        x = roots[r]; k = ("match" if x[2].nMatchTo else "money") + ", " + x[3] + (", luck off" if not x[7] else ""); st[k, "games"] += 1
        if f(o) != f(mine[r, tr]): st[k, "differ"] += 1; bad.append((k, r, tr, x[1], mine[r, tr], o))
    tot = sum(v for k, v in st.items() if k[1] == "games"); nb = sum(v for k, v in st.items() if k[1] == "differ"); print(f"{tot} games of {NR} roots, {nb} differ from gnubg's in any bit; " + "; ".join(f"{k}: {st[k, 'games']} games, {st[k, 'differ']} differ" for k in sorted({k[0] for k in st})) + f"; longest {longest} turns; GPU {tg:.1f} s")
    if "--quiet" not in sys.argv:
        for b in bad[:5]: print("  ", b)
    sys.stdout.flush(); os._exit(1 if nb else 0)
if __name__ == "__main__": main()
