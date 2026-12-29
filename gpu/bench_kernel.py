"""bench_kernel.py OUT.json [--plain] : positions a second of the GPU kernel (inputs and net together), generated game
positions of every kind, by batch size. Four figures, each the median of several runs:
  card      keys already on the card, the two kernels only
  latency   one batch at a time: keys copied in, kernels, outputs copied back, wait
  through   two batches in flight, so a copy overlaps the other's kernels (what a busy search would see)
  whole     from boards as gnubg holds them, one CPU thread: pack, latency, then the bearoff lookups and race corrections
"""
import ctypes, json, os, statistics, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [os.path.join(ROOT, "bench"), HERE]
import yg, build_kernel
plain = "--plain" in sys.argv; out = sys.argv[1]
cub = f"{ROOT}/build/{'plain' if plain else 'yg_gpu'}.cubin"; build_kernel.build(cub, plain)
L = yg.load(os.environ.get("YG_LIB")); L.yg_gpu_error.restype = ctypes.c_char_p
TOP = 262144
if L.yg_gpu_init(cub.encode(), 2, TOP): sys.exit("GPU: " + L.yg_gpu_error().decode())
L.yg_gpu_keys.restype = ctypes.c_void_p; L.yg_pack.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
L.yg_gpu_eval.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
B = np.zeros((TOP, 2, 25), "<u4"); L.yg_gen_positions(77, TOP, B.ctypes.data_as(ctypes.POINTER(yg.Board)), 10, 0)
for s in (0, 1): L.yg_pack(B.ctypes.data, TOP, L.yg_gpu_keys(s))
O = np.zeros((TOP, 5), "<f4"); cls = np.array([L.yg_classify(B[i].ctypes.data_as(ctypes.POINTER(yg.Board))[0]) for i in range(0, TOP, 8)])
print("kinds:", {yg_c: f"{(cls == yg_c).mean():.1%}" for yg_c in np.unique(cls)})
res = []
def med(f, reps, secs):
    f(); ts = []; end = time.perf_counter() + secs
    while len(ts) < reps or time.perf_counter() < end:
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return statistics.median(ts)
print(f"{'batch':>8s} {'card M/s':>9s} {'latency M/s':>12s} {'ms':>7s} {'through M/s':>12s} {'whole M/s':>10s}")
for n in [64, 256, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144]:
    def card(): L.yg_gpu_run(0, n); L.yg_gpu_wait(0)
    def lat(): L.yg_gpu_submit(0, n); L.yg_gpu_wait(0)
    K = max(4, min(40, 400000 // n))
    def thr():
        L.yg_gpu_submit(0, n); L.yg_gpu_submit(1, n)
        for k in range(K - 2): L.yg_gpu_wait(k & 1); L.yg_gpu_submit(k & 1, n)
        L.yg_gpu_wait(0); L.yg_gpu_wait(1)
    def whole(): L.yg_gpu_eval(0, B.ctypes.data, n, O.ctypes.data)
    lat(); a, b, c, d = med(card, 9, .2), med(lat, 9, .2), med(thr, 5, .2) / K, med(whole, 9, .2)
    res.append(dict(batch=n, card=n / a, latency=n / b, latency_ms=b * 1e3, through=n / c, whole=n / d))
    print(f"{n:8d} {n/a/1e6:9.1f} {n/b/1e6:12.1f} {b*1e3:7.3f} {n/c/1e6:12.1f} {n/d/1e6:10.1f}", flush=True)
json.dump(res, open(out, "w"), indent=1)
