"""bench_search.py OUT.json [POSITIONS] [CONTEXTS] : the GPU search kernels, timed on contact and mixed game positions.
1. one level (21 rolls of S positions) by stage: plays a second generated, generated and pruned, and all the way to the choice;
2. cubeless 2-ply evaluations a second, with the per-stage seconds."""
import json, os, sys, time, ctypes, threading
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import prove_search as ps, build_kernel
OUT = sys.argv[1]; NP = int(sys.argv[2]) if len(sys.argv) > 2 else 1000; NC = int(sys.argv[3]) if len(sys.argv) > 3 else 1
cub = f"{ps.ROOT}/build/yg_gpu.cubin"; build_kernel.build(cub); L = ps.start(cub, NC); st = ps.Stats.in_dll(L, "yg_gs_stat"); res = {}
def reset(): ctypes.memset(ctypes.byref(st), 0, ctypes.sizeof(st))
def show(): return {k: getattr(st, k) for k, _ in st._fields_}
STEP = 37; B = np.zeros((NP * STEP, 2, 25), "<u4"); L.yg_gen_positions(284, NP * STEP, B.ctypes.data_as(ctypes.POINTER(ps.yg.Board)), 15, 0)
cls = np.array([L.yg_classify(b.ctypes.data_as(ctypes.POINTER(ps.yg.Board))[0]) for b in B[::STEP]]); K = np.zeros((len(B), 7), "<u4"); L.yg_pack(B.ctypes.data, len(B), K.ctypes.data); mixed = K[::STEP][cls > 5].copy(); contact = K[::STEP][cls == 10].copy()
lv = np.ascontiguousarray(np.resize(contact, (2048, 7)))
for stop, name in ((1, "generate"), (2, "generate and prune"), (0, "to the choice")):
    L.yg_gs_level(0, lv.ctypes.data, 2048, stop); reset(); ts = []
    for _ in range(15): t = time.perf_counter(); L.yg_gs_level(0, lv.ctypes.data, 2048, stop); ts.append(time.perf_counter() - t)
    p = st.plays / 15; m = sorted(ts)[7]; res[name] = p / m; print(f"one level, 2,048 contact positions, {name}: {m*1e3:.2f} ms, {p:.0f} plays, {p/m/1e6:.1f} M plays/s, {show()}", flush=True)
for name, k in (("contact", contact), ("mixed", mixed)):
    k = np.ascontiguousarray(k); n = len(k); O = np.zeros((n, 5), "<f4"); reset(); t = time.perf_counter()
    def work(c):
        L.yg_gpu_attach(); lo, hi = n * c // NC, n * (c + 1) // NC
        if L.yg_gs_eval(c, k.ctypes.data + 28 * lo, hi - lo, 2, O.ctypes.data + 20 * lo): print(L.yg_gpu_error())
    th = [threading.Thread(target=work, args=(c,)) for c in range(NC)]; [x.start() for x in th]; [x.join() for x in th]
    s = time.perf_counter() - t; d = show(); res["2ply " + name] = dict(n=n, seconds=s, per_second=n / s, plays_per_second=d["plays"] / s, **d)
    print(f"2-ply cubeless, {n} {name} positions: {s:.3f} s, {n/s:.0f} a second, {d['plays']/s/1e6:.1f} M plays/s; {d}", flush=True)
json.dump(res, open(OUT, "w"), indent=1)
