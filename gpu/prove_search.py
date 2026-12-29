"""prove_search.py [N] [SEED] [--faults] : the GPU's plays, pruning and choice (gpu/search.cu) against the CPU's (src/search.c),
on all 21 rolls of N/21 positions. Compared for every task: the plays (same positions, same
order), the pruning scores (bits), the plays kept (same, same order), the play chosen and its five chances (bits).
The CPU's move generator is gnubg's own code; its choice is checked against gnubg itself by prove_2ply.py.
--faults: plants one-token faults one at a time; each must be caught."""
import ctypes, os, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [os.path.join(ROOT, "bench"), HERE]
import yg, build_kernel
args = [a for a in sys.argv[1:] if not a.startswith("--")] if __name__ == "__main__" else []
N = int(args[0]) if args else 4200000; SEED = int(args[1]) if len(args) > 1 else 9; S = 2048
TASK = np.dtype([("off", "<u4"), ("n", "<u4"), ("eoff", "<u4"), ("en", "<u4")])
RES = np.dtype([("key", "<u4", 7), ("v", "<f4", 5), ("cls", "<u4"), ("which", "<u4")])
class Detail(ctypes.Structure): _fields_ = [("n", ctypes.c_int), ("pruned", ctypes.c_int), ("m", ctypes.c_int), ("key", ctypes.c_uint32 * 7 * 4096), ("kept", ctypes.c_int * 4096), ("score", ctypes.c_float * 4096)]
class Stats(ctypes.Structure): _fields_ = [(k, ctypes.c_double) for k in ("t_gen", "t_prune", "t_eval")] + [(k, ctypes.c_long) for k in ("plays", "tasks", "pruned", "evals", "cpu_rows", "over", "splits")]
ROLLS = [(a, b) for a in range(1, 7) for b in range(1, a + 1)]

def start(cub, contexts=1, s=S):
    L = yg.load(os.environ.get("YG_LIB")); L.yg_gpu_error.restype = ctypes.c_char_p; vp, ci = ctypes.c_void_p, ctypes.c_int
    if L.yg_gpu_init(cub.encode(), 0, 0) or L.yg_gs_init(contexts, s): sys.exit("GPU: " + L.yg_gpu_error().decode())
    L.yg_gs_level.argtypes = [ci, vp, ci, ci]; L.yg_gs_res.restype = vp; L.yg_gs_lists.argtypes = [ci, ci] + [vp] * 5; L.yg_choose.argtypes = [vp, ci, ci, vp, vp]
    L.yg_gs_eval.argtypes = [ci, vp, ci, ci, vp]; L.yg_pack.argtypes = [vp, ci, vp]; L.yg_eval_ply_mt.argtypes = [vp, ci, ci, vp, ci]; L.yg_eval_ply.argtypes = [vp, ci, vp]
    return L

def positions(L, n, seed):
    """the set of tests/equiv_play.py (games with 15 in 100 plays random), less finished games"""
    B = np.zeros((n, 2, 25), "<u4"); L.yg_gen_positions(seed * 31 + 5, n, B.ctypes.data_as(ctypes.POINTER(yg.Board)), 15, 0)
    B = B[(B.sum(2) > 0).all(1)]; K = np.zeros((len(B), 7), "<u4"); L.yg_pack(B.ctypes.data, len(B), K.ctypes.data); return B, K

def check(L, ntasks, quiet=False):
    B, K = positions(L, ntasks // 21 + S, SEED); K = K[:ntasks // 21].copy(); T = 21 * S
    bad = dict(number=0, plays=0, scores=0, kept=0, chosen=0, chances=0); tot = plays = pruned = none = 0; t0 = time.time(); d = Detail(); c = np.zeros(1, RES)
    tk = np.zeros(T, TASK); P = np.zeros((T * 60, 7), "<u4"); sc = np.zeros(T * 60, "<f4"); E = np.zeros((T * 48, 7), "<u4"); es = np.zeros(T * 48, "<u2")
    for lo in range(0, len(K), S):
        k = np.ascontiguousarray(K[lo:lo + S]); n = len(k)
        if L.yg_gs_level(0, k.ctypes.data, n, 0): sys.exit("GPU: " + L.yg_gpu_error().decode())
        res = np.frombuffer((ctypes.c_char * (21 * n * RES.itemsize)).from_address(L.yg_gs_res(0)), RES).copy()
        L.yg_gs_lists(0, 21 * n, tk.ctypes.data, P.ctypes.data, sc.ctypes.data, E.ctypes.data, es.ctypes.data)
        for r, (d0, d1) in enumerate(ROLLS):
            for i in range(n):
                t = r * n + i; q = tk[t]; off, pn, eo, en = int(q["off"]), int(q["n"]), int(q["eoff"]), int(q["en"])
                L.yg_choose(k.ctypes.data + 28 * i, d0, d1, c.ctypes.data, ctypes.byref(d)); tot += 1; w = max(d.n, 1); plays += d.n; none += d.n == 0
                g = P[off:off + pn] if pn else E[eo:eo + en]
                ref = np.frombuffer(d.key, "<u4", w * 7).reshape(w, 7)
                if len(g) != w: bad["number"] += 1
                elif not np.array_equal(g, ref): bad["plays"] += 1
                if d.pruned:
                    pruned += 1
                    if pn != w or not np.array_equal(sc[off:off + pn].view("<u4"), np.frombuffer(d.score, "<u4", w)): bad["scores"] += 1
                if en != d.m or not np.array_equal(es[eo:eo + en], np.frombuffer(d.kept, "<i4", d.m)): bad["kept"] += 1
                x = res[t]
                if x["which"] != c["which"][0] or x["cls"] != c["cls"][0] or not np.array_equal(x["key"], c["key"][0]): bad["chosen"] += 1
                if x["v"].tobytes() != c["v"][0].tobytes(): bad["chances"] += 1
        if not quiet: print(f"  {tot} rolls, {time.time() - t0:.0f} s, {bad}", file=sys.stderr, flush=True)
    return bad, tot, plays, pruned, none

FAULTS = [("bearing off: the rearmost chequer may not use a larger number", "if (back < die)", "if (back <= die - 2 && 0)"),
          ("the next chequer may not come from the 24 point", "dbl && s != 24 ? s : 23", "dbl && s != 24 ? s : 22"),
          ("the rule that the larger number must be played dropped", "moves < maxMoves || pips < maxPips)", "moves < maxMoves)"),
          ("a hit blot not put back when a play is taken back", "g.blot |= 1u << dest;", "g.blot |= 0u << dest;"),
          ("repeats not removed", "if (ws[i] == sig) {", "if (0) {"),
          ("the two dice the other way round first (the order of the plays)", "const int first = pass ? d1 : d0, second = pass ? d0 : d1;", "const int first = pass ? d0 : d1, second = pass ? d1 : d0;"),
          ("pruning keeps one play fewer", "const int prune_moves = 5 + floor_log2((u32) n), m", "const int prune_moves = 4 + floor_log2((u32) n), m"),
          ("pruning net: the opponent's fourth chequer counted wrong", "ADDS(at + 3, 0.5f * (float) (nc - 3));", "ADDS(at + 3, 0.5f * (float) (nc - 2));"),
          ("the equity added up in plain C's order", "((v[0] + v[0]) - v[3] - v[4]) + ((v[1] + v[2]) - 1.0f)", "v[0] * 2.0f - 1.0f + (v[1] - v[3]) + (v[2] - v[4])"),
          ("a race's certain gammon", "else if (gcross[0] > 4 * (turns[1] - 1))", "else if (gcross[0] > 4 * (turns[1]))")]
if __name__ == "__main__":
    if "--one" in sys.argv:
        k = int(args[2]); cub = f"{ROOT}/build/sfault{k}.cubin"; build_kernel.build(cub, subs=[FAULTS[k][1:]]); bad, tot, *_ = check(start(cub), N, True); os.unlink(cub)
        print(f"fault {k}, {FAULTS[k][0]}: {bad} of {tot}", flush=True); sys.exit(0 if any(bad.values()) else 1)
    if "--faults" in sys.argv:
        missed = [k for k in range(len(FAULTS)) if subprocess.run([sys.executable, __file__, str(N), str(SEED), str(k), "--one"]).returncode]
        print("missed:", missed or "none"); sys.exit(1 if missed else 0)
    cub = f"{ROOT}/build/yg_gpu.cubin"; build_kernel.build(cub); L = start(cub); bad, tot, plays, pruned, none = check(L, N); st = Stats.in_dll(L, "yg_gs_stat")
    print(f"{tot} positions with a roll, {plays} plays ({none} rolls with none, {pruned} pruned, {st.over} with more than 64 plays, {st.cpu_rows} answers finished on the CPU): differing {bad}")
    sys.exit(1 if any(bad.values()) else 0)
