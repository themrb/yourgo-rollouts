"""bench_deep.py : one position at a time, cubeless, 3, 4 and 5 plies, on the GPU (no repeats removed); with --gnubg also gnubg's own time on one
thread at 3 and 4 plies and whether the bits agree. Run with a Python that imports gnubg."""
import ctypes, os, struct, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, os.path.join(ROOT, "bench"))
import yg
L = yg.load(); L.yg_gpu_error.restype = ctypes.c_char_p
if L.yg_gpu_init(f"{ROOT}/build/yg_gpu.cubin".encode(), 0, 0) or L.yg_gs_init(1, 2048): sys.exit(L.yg_gpu_error().decode())
n = 37 * 60; B = (yg.Board * n)(); L.yg_gen_positions(4242, n, B, 0, 0); pos = [B[i] for i in range(7, n, 37) if L.yg_classify(B[i]) == 10][:8]
tot = {}
for b in pos:
    K = (ctypes.c_uint32 * 7)(); L.yg_pack(ctypes.byref(b), 1, K); O = yg.Out5(); line = []
    for p in (3, 4, 5):
        t = time.perf_counter(); r = L.yg_gs_eval(0, K, 1, p, ctypes.byref(O)); s = time.perf_counter() - t; tot.setdefault(p, []).append(s)
        if r: sys.exit(L.yg_gpu_error().decode())
        x = f"{p}-ply {s*1e3:.1f} ms"
        if "--gnubg" in sys.argv and p < 5:
            import gnubg
            t = time.process_time(); g = gnubg.evaluate((tuple(b[0]), tuple(b[1])), gnubg.cubeinfo(1, -1, 0, 0, (0, 0), 0), gnubg.evalcontext(0, p, 1, 1, 0.0)); s = time.process_time() - t; tot.setdefault(f"gnubg {p}", []).append(s)
            x += f" (gnubg {s*1e3:.0f} ms CPU, {'same bits' if all(struct.pack('f', O[k]) == struct.pack('f', g[k]) for k in range(5)) else 'DIFFERS'})"
        line.append(x)
    print("; ".join(line), flush=True)
print({k: f"mean {sum(v)/len(v)*1e3:.1f} ms" for k, v in tot.items()}); sys.stdout.flush(); os._exit(0)
