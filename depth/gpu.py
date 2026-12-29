"""gpu.py OUT.jsonl COUNT [TRIALS] [THREADS] [SEED] : the depth question on many decisions, cubeless, with this repository's own GPU search and rollouts.
Each decision: a game from the start by 0-ply choice; at a random turn (4 to 40) with contact, a roll whose two best plays by 3-ply are within 0.03
(so neither 4-ply nor 5-ply picks it). Both plays at 3, 4 and 5 plies (gnubg's cubeless evaluation, bit for bit) and rolled out: cubeless, 0-ply play,
variance reduction, to the bearoff databases, the same dice for both plays."""
import ctypes, json, os, random, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT + "/bench", ROOT + "/gpu"]
import yg, prove_search as ps
OUT, COUNT = sys.argv[1], int(sys.argv[2]); TR = int(sys.argv[3]) if len(sys.argv) > 3 else 2592; TH = int(sys.argv[4]) if len(sys.argv) > 4 else 4; rng = random.Random(int(sys.argv[5]) if len(sys.argv) > 5 else 1)
L = yg.load(); L.yg_gpu_error.restype = ctypes.c_char_p; L.yg_gs_eval.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]; L.yg_pack.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
os.environ["YG_GPU_BLOCK"] = "1"
if L.yg_gpu_init(f"{ROOT}/build/yg_gpu.cubin".encode(), TH + 1, 16384) or L.yg_gs_init(1, 2048): sys.exit(L.yg_gpu_error().decode())
M = np.zeros((4096, 2, 25), "<u4"); pM = M.ctypes.data_as(ctypes.POINTER(yg.Board)); S = [0] * 5 + [5, 0, 3] + [0] * 4 + [5] + [0] * 10 + [2, 0]
eq = lambda o: -(2 * o[:, 0] - 1 + o[:, 1] - o[:, 3] + o[:, 2] - o[:, 4])          # for the side that has just played
def plays(b, d):
    n = L.yg_moves(b.ctypes.data_as(ctypes.POINTER(yg.Board))[0], max(d), min(d), pM, 4096); m = M[:n, ::-1].copy(); o = np.zeros((n, 5), "<f4")
    if n: L.yg_eval(m.ctypes.data_as(ctypes.POINTER(yg.Board)), n, o.ctypes.data_as(ctypes.POINTER(yg.Out5)), 0)
    return m, eq(o)
def ply(m, p):
    m = np.ascontiguousarray(m); k = np.zeros((len(m), 7), "<u4"); L.yg_pack(m.ctypes.data, len(m), k.ctypes.data); o = np.zeros((len(m), 5), "<f4")
    if L.yg_gs_eval(0, k.ctypes.data, len(m), p, o.ctypes.data): sys.exit(L.yg_gpu_error().decode())
    return eq(o.astype(float))
def rollout(b, seed):
    o = yg.RolloutOpts(TR, 0, 1, 1, TH, 2, seed, 32, 0); r = yg.RolloutResult(); bb = yg.board_from_tuple(b.tolist()); L.yg_rollout(bb, ctypes.byref(o), ctypes.byref(r)); return -r.mean[5], r.se[5]
done = 0; tries = 0; t0 = time.time()
with open(OUT, "a") as f:
    while done < COUNT:
        tries += 1; b = np.array([S, S], "<u4"); dice = lambda: (rng.randint(1, 6), rng.randint(1, 6)); turn = rng.randint(4, 40); ok = True
        for k in range(turn):
            d = dice()
            while k == 0 and d[0] == d[1]: d = dice()
            m, e = plays(b, d); b = m[int(e.argmax())].copy() if len(m) else b[::-1].copy()
            if L.yg_classify(b.ctypes.data_as(ctypes.POINTER(yg.Board))[0]) != 10: ok = False; break
        if not ok: continue
        d = dice(); m, e = plays(b, d)
        if len(m) < 3: continue
        i = np.argsort(-e)[:12]; i = i[e[i] > e[i[0]] - 0.24]; e2 = ply(m[i], 2); j = np.argsort(-e2)[:6]; i = i[j]
        if len(i) < 2: continue
        e3 = ply(m[i], 3); j = np.argsort(-e3)[:2]; i = i[j]; e3 = e3[j]
        if e3[0] - e3[1] > 0.03: continue
        e4, e5 = ply(m[i], 4), ply(m[i], 5); sd = rng.getrandbits(40); R = [rollout(m[q], sd) for q in i]; done += 1
        f.write(json.dumps(dict(board=b.tolist(), dice=d, turn=turn, e2=e2[np.argsort(-e2)[:6]][j].tolist(), e3=e3.tolist(), e4=e4.tolist(), e5=e5.tolist(), roll=[r[0] for r in R], se=[r[1] for r in R])) + "\n"); f.flush()
        if done % 10 == 0: print(done, tries, f"{time.time() - t0:.0f} s", flush=True)
