"""bench_cubeful.py OUT.json [POOL] : cubeful evaluations a second (money, Jacoby, centred cube), the card against ten gnubgs (processes of one thread), the same positions: contact only and every kind.
Run it with a Python that imports gnubg."""
import ctypes, json, multiprocessing as mp, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT + "/bench"]
SETS = [(2, 4000), (3, 700), (4, 80)]; W = 10
def pool(L, yg, n, only):
    B = (yg.Board * (4000 * 37))(); L.yg_gen_positions(284, 4000 * 37, B, 15, 0); return [B[i] for i in range(0, 4000 * 37, 37) if (L.yg_classify(B[i]) == 10 if only else L.yg_classify(B[i]) > 5)][:n]
def worker(w, bar, q):
    import yg, cube_tables as ct; L = yg.load(); G = ct.lib()
    for only in (1, 0):
        for pl, n in SETS:
            P = pool(L, yg, n, only)[w::W]; ci = ct.cube(jacoby=1); ec = ct.context(pl); o = (ctypes.c_float * 7)(); bar.wait(); t = time.monotonic()
            for b in P: c = ct.CI.from_buffer_copy(ci); G.GeneralEvaluationENoLocking(o, ctypes.byref(b), ctypes.byref(c), ctypes.byref(ec))
            q.put((only, pl, len(P), time.monotonic() - t))
    q.put(None); q.close(); q.join_thread(); os._exit(0)
if __name__ == "__main__":
    cx = mp.get_context("spawn"); bar, q = cx.Barrier(W), cx.Queue(); ps = [cx.Process(target=worker, args=(w, bar, q)) for w in range(W)]; [p.start() for p in ps]; R = {}; end = 0
    while end < W:
        x = q.get()
        if x is None: end += 1; continue
        r = R.setdefault(x[:2], [0, 0.0]); r[0] += x[2]; r[1] = max(r[1], x[3])
    import yg, cube_tables as ct; L = yg.load(); L.yg_gpu_error.restype = ctypes.c_char_p
    if L.yg_gpu_init(f"{ROOT}/build/yg_gpu.cubin".encode(), 0, 0) or L.yg_gs_init(1, 2048): sys.exit(L.yg_gpu_error().decode())
    ci = ct.cube(jacoby=1); V, num = ct.tables([ci]); L.yg_gc_tables(V, 0); out = []
    for only in (1, 0):
        for pl, n in SETS:
            P = pool(L, yg, n, only); n = len(P); Q = (yg.Board * n)(*P); K = (ctypes.c_uint32 * (7 * n))(); L.yg_pack(Q, n, K); O = (ctypes.c_float * (n * (5 + V[0].k)))()
            for i in range(n): K[7 * i + 6] |= 0x8000
            L.yg_gc_eval(0, K, min(n, 8), pl, 0, O); t = time.monotonic(); r = L.yg_gc_eval(0, K, n, pl, 0, O); s = time.monotonic() - t
            if r: sys.exit(L.yg_gpu_error().decode())
            t = time.monotonic(); [L.yg_gc_eval(0, ctypes.byref(K, 28 * i), 1, pl, 0, O) for i in range(min(n, 20))]; one = (time.monotonic() - t) / min(n, 20); g = R[only, pl]
            out.append(dict(kind="contact" if only else "every kind", plies=pl, n=n, gpu=n / s, gnubg10=g[0] / g[1], gain=n / s / (g[0] / g[1]), one_ms=one * 1e3)); print(f"{out[-1]['kind']}, {pl}-ply: GPU {n/s:.0f} a second, ten gnubgs {g[0]/g[1]:.1f} ({n} positions, {g[1]:.1f} s): {out[-1]['gain']:.1f} times; one position alone on the card {one*1e3:.1f} ms", flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1); os._exit(0)
