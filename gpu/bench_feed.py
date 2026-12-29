"""bench_feed.py OUT.json : the GPU evaluator fed by real CPU threads.
1. whole evaluations (boards in, all five chances out, bearoff lookups and race corrections included), by threads;
2. the lock-step cubeless 0-ply rollout of this repository on ten threads, CPU and GPU with the same seed: candidates a
   second, trials a second, and whether the two results are the same numbers."""
import ctypes, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [os.path.join(ROOT, "bench"), HERE]
import yg, build_kernel
cub = f"{ROOT}/build/yg_gpu.cubin"; build_kernel.build(cub)
L = yg.load(os.environ.get("YG_LIB")); L.yg_gpu_error.restype = ctypes.c_char_p
if L.yg_gpu_init(cub.encode(), 12, 16384): sys.exit("GPU: " + L.yg_gpu_error().decode())
N = 1 << 20; B = np.zeros((N, 2, 25), "<u4"); pB = B.ctypes.data_as(ctypes.POINTER(yg.Board))
L.yg_gen_positions(77, N, pB, 10, 0); out = {"load": os.getloadavg(), "whole": [], "rollout": []}
O = {m: np.zeros((N, 5), "<f4") for m in (0, 2)}
for mode in (0, 2):
    for th in (1, 2, 4, 6, 8, 10):
        best = 1e9
        for _ in range(7 if mode else 3):
            t = time.perf_counter(); L.yg_eval_mt(pB, N, O[mode].ctypes.data_as(ctypes.POINTER(yg.Out5)), mode, th); best = min(best, time.perf_counter() - t)
        out["whole"].append(dict(mode=mode, threads=th, per_second=N / best)); print("GPU" if mode else "CPU", th, "threads", f"{N/best/1e6:.1f} M/s", flush=True)
same = (O[0].view("<u4") == O[2].view("<u4")).all(); out["same"] = bool(same); print("the same bits:", same)
start = [0, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0]
for trunc, trials in ((10, 5184), (0, 2592)):
    for mode, batch in ((0, 16), (2, 16), (2, 64), (2, 256)):
        b = yg.board_from_tuple((start, start)); o = yg.RolloutOpts(trials, trunc, 1, 1, 10, mode, 42, batch, 0); r = yg.RolloutResult()
        L.yg_rollout(b, ctypes.byref(o), ctypes.byref(r))
        d = dict(truncate=trunc, mode=mode, batch=batch, trials_s=trials / r.seconds, evals_s=r.evals / r.seconds, fresh_s=r.fresh_evals / r.seconds, mean=list(r.mean), seconds=r.seconds)
        out["rollout"].append(d); print(f"truncate {trunc}, {'GPU' if mode else 'CPU'}, {batch} trials a thread: {d['trials_s']:.0f} trials/s, {d['fresh_s']/1e6:.1f} M evaluated/s, equity {r.mean[5]:.9f}", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
