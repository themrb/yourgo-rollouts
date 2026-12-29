"""prove_cubeful.py PLIES N [SEED] [--cubin FILE] [--quiet] : the card's cubeful evaluations against the installed gnubg's own GeneralEvaluationE() and GeneralCubeDecisionE(), called directly,
bit for bit: the five chances and the cubeful equity of N positions, and where the side on roll may double both numbers of the cube decision. The N are shared out
over money (Jacoby on and off; cube centred, mine, theirs) and match scores: long and short, Crawford, post-Crawford, 2-away 2-away, cubes up to 8."""
import collections, ctypes, os, random, struct, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT + "/bench"]
import yg, cube_tables as ct
from ctypes import byref
cub = sys.argv[sys.argv.index("--cubin") + 1] if "--cubin" in sys.argv else f"{ROOT}/build/yg_gpu.cubin"; a = [x for x in sys.argv[1:] if not x.startswith("--") and x != cub]
if "--faults" in sys.argv:
    import subprocess, build_kernel
    FAULTS = [("two sums of the money formula added in another order (last bit)", "d = (1.5f + w) + L;", "d = 1.5f + (w + L);"), ("equal plays not settled by the cubeless equity", "if (s > best || (s == best && s2 > best2)) {", "if (s > best) {"),
              ("match play: plays compared by match equity, not turned back into equity", "s = cm_mwc2eq(1.0f - V, &g_views[1 - m].s[st]);", "s = 1.0f - V;"), ("the turn does not pass", "(key[6] & 0xff00u) ^ 0x100u : 0;", "(key[6] & 0xff00u) : 0;"),
              ("plays chosen for another cube", "const int m = (k[6] >> 8) & 1, st = (k[6] >> 9) & 15;", "const int m = (k[6] >> 8) & 1, st = 0;"), ("a side too good to double doubles", "if (dt >= nd && nd <= s->dp)", "if (dt >= nd)"),
              ("a race's cube efficiency", "0.00250f : 0.00125f", "0.00250f : 0.00126f"), ("a division for a multiplication (last bit)", "        s[i] *= 1.0f / 36.0f;\n    float *o", "        s[i] /= 36.0f;\n    float *o"),
              ("match play: the wrong side's next cash point", "(c[3] - dtw) * live[1 - k]", "(c[3] - dtw) * live[k]"), ("match play: pruning by money equity", "(k[6] & 0x8000u) && g_views[0].match ?", "0 ?"),
              ("one-sided bearoff added in another order (last bit)", "r += (x3 + x1) + (x2 + x0);", "r += (x0 + x1) + (x2 + x3);"), ("two-sided bearoff: centred and owned cubes changed over", "own == CM_CENTRED ? eq[2] : own == CM_MINE ? eq[1]", "own == CM_CENTRED ? eq[1] : own == CM_MINE ? eq[2]"),
              ("two-sided bearoff, match play: efficiency not held under its limit", "        if (y > x)\n            y = x;\n", ""), ("Jacoby rule not applied past the cash point", "y = jacoby ? x : (((p - cp) * w)", "y = 0 ? x : (((p - cp) * w)")]
    missed = []
    for i, (what, old, new) in enumerate(FAULTS):
        f = f"{ROOT}/build/cfault.cubin"; build_kernel.build(f, subs=[(old, new)]); r = subprocess.run([sys.executable, "-B", __file__, *a, "--cubin", f, "--quiet"], capture_output=True, text=True); os.unlink(f)
        print(f"fault {i}, {what}: {'caught' if r.returncode == 1 and 'differ' in r.stdout else 'MISSED' if r.returncode == 0 else 'stopped: ' + r.stderr[-200:]}: {r.stdout.strip()[:230]}", flush=True); missed += [i] if r.returncode != 1 else []
    print("missed:", missed or "none"); sys.exit(1 if missed else 0)
PL, N, SEED = int(a[0]), int(a[1]), int(a[2]) if len(a) > 2 else 1; rng = random.Random(SEED)
L = yg.load(); L.yg_gpu_error.restype = ctypes.c_char_p; L.yg_gc_tables.argtypes = [ctypes.c_void_p, ctypes.c_int]; L.yg_gc_eval.argtypes = [ctypes.c_int, ctypes.c_void_p] + [ctypes.c_int] * 3 + [ctypes.c_void_p]
if L.yg_gpu_init(cub.encode(), 0, 0) or L.yg_gs_init(1, 1024): sys.exit(L.yg_gpu_error().decode())
G = ct.lib(); Out7 = ctypes.c_float * 7
CFG = [("money", dict(jacoby=j, nCube=c, owner=o, move=m)) for j in (0, 1) for c, o in ((1, -1), (2, 0), (2, 1), (8, 0)) for m in (0, 1)] * 4
for n, sc, cr in ((7, (0, 0), 0), (5, (2, 4), 1), (5, (2, 4), 0), (5, (4, 1), 0), (5, (4, 1), 1), (3, (1, 1), 0), (7, (3, 5), 0), (13, (4, 9), 0), (25, (0, 3), 0), (1, (0, 0), 0), (2, (0, 0), 0), (9, (8, 6), 0), (11, (10, 3), 0), (11, (2, 8), 0)):
    for c, o in ((1, -1), (2, 0), (2, 1), (4, 1), (8, 0)):
        if c > 1 and (cr or max(n - sc[0], n - sc[1]) < c): continue
        CFG += [("match", dict(nCube=c, owner=o, move=m, matchto=n, score=sc, crawford=cr)) for m in (0, 1)]
B = (yg.Board * (N * 23))()
if "--bearoff" in sys.argv:         # only the two-sided database: up to six chequers a side at home
    for i in range(0, N * 23, 23):
        for side in (0, 1):
            for _ in range(rng.randint(1, 6)): B[i][side][rng.randrange(6)] += 1
else: L.yg_gen_positions(SEED * 131 + 7, N * 23, B, 12, 0)
order = list(range(N)); rng.shuffle(order); st = collections.Counter(); bad = []; t_gpu = t_cpu = 0.0; ec = ct.context(PL); f32 = lambda x: struct.pack("f", x)
for ic, (kind, kw) in enumerate(CFG):
    idx = order[N * ic // len(CFG):N * (ic + 1) // len(CFG)]; n = len(idx)
    if not n: continue
    G.EvalCacheFlush()      # gnubg keys a 1-point match and Jacoby-off money alike (DESIGN.md 16.6)
    ci = ct.cube(**kw); s, d = ct.state_of(ci); roots = [ci] + ([d] if d is not None else []); V, num = ct.tables(roots if ic % 2 else roots[::-1]); money = not ci.nMatchTo; key = lambda c: (0 if money else c.nCube, c.fCubeOwner)
    if L.yg_gc_tables(V, int(PL < 2)): sys.exit(L.yg_gpu_error().decode())
    Q = (yg.Board * n)(*[B[i * 23] for i in idx]); K = (ctypes.c_uint32 * (7 * n))(); L.yg_pack(Q, n, K); w = 5 + V[0].k
    for i in range(n): K[7 * i + 6] |= 0x8000 | ci.fMove << 8 | num[key(ci)] << 9
    R = [(ctypes.c_float * (w * n))() for _ in range(2)]; t = time.time()
    for raw in (0, 1):
        if L.yg_gc_eval(0, K, n, PL, raw, R[raw]): sys.exit("GPU: " + L.yg_gpu_error().decode())
    t_gpu += time.time() - t; t = time.time()
    for i in range(n):
        o = Out7(); c2 = ct.CI.from_buffer_copy(ci); G.GeneralEvaluationENoLocking(o, byref(Q[i]), byref(c2), byref(ec)); pc = L.yg_classify(Q[i]); st[kind, "evaluations"] += 1; st["class", pc] += 1
        mine = [R[0][w * i + k] for k in range(5)] + [R[0][w * i + 5 + num[key(ci)]]]; want = list(o[:5]) + [o[6]]
        if any(f32(x) != f32(y) for x, y in zip(mine, want)): st[kind, "differ"] += 1; st["max"] = max(st["max"], max(abs(x - y) for x, y in zip(mine, want))); bad.append((kind, kw, pc, i, mine, want))
        if d is not None:
            D = (Out7 * 2)(); c2 = ct.CI.from_buffer_copy(ci); G.GeneralCubeDecisionENoLocking(D, byref(Q[i]), byref(c2), byref(ec), None); st[kind, "cube decisions"] += 1
            mine = [R[1][w * i + 5 + num[key(ci)]], R[1][w * i + 5 + num[key(d)]] * (2.0 if money else 1.0)]; want = [D[0][6], D[1][6]]
            if any(f32(x) != f32(y) for x, y in zip(mine, want)): st[kind, "decisions differ"] += 1; st["max"] = max(st["max"], max(abs(x - y) for x, y in zip(mine, want))); bad.append((kind + " cube", kw, pc, i, mine, want))
    t_cpu += time.time() - t
print(f"{PL}-ply cubeful, {len(CFG) - 48} cube situations: " + "; ".join(f"{k}: " + ", ".join(f"{st[k, x]} {x}" for x in ("evaluations", "differ", "cube decisions", "decisions differ")) for k in ("money", "match")) + f"; largest difference {st['max']:.1e}; by class {dict((k[1], v) for k, v in sorted(st.items(), key=str) if k[0] == 'class')}; GPU {t_gpu:.2f} s, gnubg {t_cpu:.1f} s")
if "--quiet" not in sys.argv:
    for b in bad[:6]: print("  ", b)
sys.stdout.flush(); os._exit(1 if bad else 0)
