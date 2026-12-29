"""estimate_rollout.py gpu|gnubg SEEDS... [--trials 1296] [--threads 10] : what one rollout of two plays would cost, for step 4 of DESIGN.md 16. The decisions are generated ones (results/2026-12-10-depth/SEED.json).
gpu: plays the games' own work on the card (2-ply cube decision, 21 rolls of luck at 1-ply, 2-ply play; money, to the two-sided database) and times it. NOT a rollout: it adds nothing up and reports no equity.
gnubg: gnubg's own rollout of the same two plays, timed."""
import ctypes, json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT + "/bench"]
mode = sys.argv[1]; opt = lambda n, d: int(sys.argv[sys.argv.index(n) + 1]) if n in sys.argv else d; TR, TH = opt("--trials", 1296), opt("--threads", 10); seeds = []
for x in sys.argv[2:]:
    if x.startswith("--"): break
    seeds.append(int(x))
real = os.dup(1); null = os.open(os.devnull, os.O_WRONLY); os.dup2(null, 1)
def say(*x): os.write(real, (" ".join(map(str, x)) + "\n").encode())
import yg, cube_tables as ct, gnubg
def flat(mv): return tuple(x for p in mv for x in p) if mv and isinstance(mv[0], tuple) else tuple(mv)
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
if mode == "gpu":
    L = yg.load(); L.yg_gpu_error.restype = ctypes.c_char_p
    if L.yg_gpu_init(f"{ROOT}/build/yg_gpu.cubin".encode(), 0, 0) or L.yg_gs_init(1, 2048): sys.exit(L.yg_gpu_error().decode())
    ci = ct.cube(jacoby=1); V, num = ct.tables([ci]); st = {o: num[(0, o)] for o in (-1, 0, 1)}; L.yg_gc_tables(V, 0); w = 5 + V[0].k; U = ctypes.c_uint32
    def ok(r):
        if r: say("GPU:", L.yg_gpu_error().decode()); os._exit(1)
for sd in seeds:
    d = json.load(open(f"{ROOT}/results/2026-12-10-depth/{sd}.json")); t = gnubg.position_from_id(d["position"]); t = (tuple(t[0]), tuple(t[1])); plays = [flat(gnubg.parse_move(m)) for m in d["plays"]]
    if mode == "gnubg":
        for c in ["set automatic game off", "set automatic roll off", "set automatic move off", "set automatic bearoff off", "set jacoby on", "set beavers 0", "set player 0 human", "set player 1 human", "set confirm new off", f"set threads {TH}", "set analysis chequerplay evaluation plies 2", "set analysis cubedecision evaluation plies 0",
                  f"set rollout trials {TR}", "set rollout cubeful on", "set rollout varredn on", "set rollout chequerplay plies 2", "set rollout cubedecision plies 2", "set rollout limit enable off", "new game", "set board " + d["position"], f"set dice {d['dice'][0]} {d['dice'][1]}", "move " + d["plays"][0], "previous", "analyse move"]: gnubg.command(c)
        tm = time.monotonic(); cpu = time.process_time(); gnubg.command("analyse rollout move 1 2"); say(f"gnubg, decision {sd}: 2 plays x {TR} games, {TH} threads: {time.monotonic() - tm:.1f} s, CPU {time.process_time() - cpu:.0f} s"); continue
    rng = random.Random(sd); keys = []
    for p in plays:
        a = apply(t, p); b = yg.board_from_tuple((a[1], a[0])); k = (U * 7)(); L.yg_pack(ctypes.byref(b), 1, k); k[6] |= 0x8000 | st[-1] << 9; keys += [list(k)] * TR
    tm = dict(cube=0.0, luck=0.0, play=0.0); start = time.monotonic(); turns = steps = passes = 0; own = [-1] * len(keys); ev = (ctypes.c_long * 5)()
    while keys:
        turn = (keys[0][6] >> 8) & 1; n = len(keys); steps += 1; ix = [i for i in range(n) if own[i] in (-1, turn)]; dead = set()
        if ix:
            K = (U * (7 * len(ix)))(*[x for i in ix for x in keys[i]]); O = (ctypes.c_float * (w * len(ix)))(); s = time.monotonic(); ok(L.yg_gc_eval(0, K, len(ix), 2, 1, O)); tm["cube"] += time.monotonic() - s
            for j, i in enumerate(ix):
                nd, dt = O[w * j + 5 + st[own[i]]], 2 * O[w * j + 5 + st[1 - turn]]
                if dt >= nd and nd <= 1.0:
                    if dt >= 1.0: dead.add(i)
                    else: own[i] = 1 - turn; keys[i] = keys[i][:6] + [keys[i][6] & ~(15 << 9) | st[own[i]] << 9]
        passes += len(dead); keys, own = [k for i, k in enumerate(keys) if i not in dead], [o for i, o in enumerate(own) if i not in dead]; n = len(keys); turns += n
        if not n: break
        K = (U * (7 * n))(*[x for k in keys for x in k]); s = time.monotonic(); R = (ctypes.c_float * (w * 21 * n))(); L.yg_gc_shallow(1); ok(L.yg_gc_luck(0, K, n, R)); L.yg_gc_shallow(0); tm["luck"] += time.monotonic() - s
        D = (ctypes.c_ubyte * 2 * n)(*[(ctypes.c_ubyte * 2)(*sorted((rng.randint(1, 6), rng.randint(1, 6)), reverse=True)) for _ in range(n)]); A = (U * (7 * n))(); s = time.monotonic(); ok(L.yg_gc_best(0, K, D, n, 2, A, None, ev)); tm["play"] += time.monotonic() - s
        nk, no = [], []
        for i in range(n):
            k = A[7 * i:7 * i + 7]; b = yg.Board(); L.yg_unpack((U * 7)(*k), ctypes.byref(b)); pc = L.yg_classify(b)
            if pc > 5: nk.append(list(k)); no.append(own[i])
        keys, own = nk, no
    say(f"GPU, decision {sd}: 2 plays x {TR} games: {sum(tm.values()):.1f} s on the card's calls ({', '.join(f'{k} {v:.1f}' for k, v in tm.items())}; {time.monotonic() - start:.1f} s with this script's own bookkeeping); {turns / 2 / TR:.1f} turns a game, {steps} steps, {passes} ended by a pass; candidates a turn at 0, 1, 2 plies {', '.join(f'{ev[i] / turns:.1f}' for i in range(3))}")
os._exit(0)
