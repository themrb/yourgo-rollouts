"""throughput.py [OUT.json] : positions evaluated per second, ours against gnubg's, on this machine.

Run it on an otherwise idle machine:  JOB_THREADS=10 python bench/throughput.py out.json
Threads used for the many-thread figures: $JOB_THREADS else 1.

Measured:
  ours, one thread: the whole 0-ply evaluation (classify, encode, net, corrections) on generated game positions and on
    gnubg-calibrate-style boards, in the exact mode (gnubg's sums) and with fused multiply-add; the split by stage;
    encoding alone; the contact net alone (sparse exact, sparse FMA, dense as a GPU would compute it)
  ours, many threads: the whole evaluation
  gnubg, one and many threads: its own `calibrate` command (native C loop over 0-ply evaluations of scattered boards,
    evaluation cache in use as in real work); and, one thread, gnubg.evaluate called from Python on the game positions,
    less the cost of the call itself (a second pass, all cache hits)
Every figure is the best of 3 runs."""
import sys, os, time, json, re, ctypes, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yg
T = int(os.environ.get("JOB_THREADS", "1"))
L = yg.load()
R = {"threads": T}
def best(f, reps=3):
    b = 1e99
    for _ in range(reps):
        t = time.perf_counter(); f(); b = min(b, time.perf_counter() - t)
    return b
NREAL, NCAL = 400000, 200000
real = (yg.Board * NREAL)(); L.yg_gen_positions(77, NREAL, real, 10, 0)
cal = (yg.Board * NCAL)(); L.yg_gen_positions(78, NCAL, cal, 0, 1)
out = (yg.Out5 * NREAL)()
cls = {}
for i in range(0, NREAL, 7): c = L.yg_classify(real[i]); cls[c] = cls.get(c, 0) + 1
R["game_positions_class_mix"] = {str(k): v / sum(cls.values()) for k, v in sorted(cls.items())}
for name, P, n in (("game", real, NREAL), ("calibrate", cal, NCAL)):
    for mode, mn in ((0, "exact"), (1, "fma")):
        R[f"ours_1thread_{name}_{mn}"] = n / best(lambda: L.yg_eval(P, n, out, mode))
t = yg.Times(); L.yg_eval_timed(real, NREAL, out, 0, ctypes.byref(t))
tot = t.encode + t.net + t.post
R["ours_stage_split_exact_game"] = {"classify_encode": t.encode / tot, "net": t.net / tot, "corrections": t.post / tot,
                                    "seconds_per_position": tot / NREAL, "net_positions": t.n_net, "database_positions": t.n_db}
inp = (ctypes.c_float * (NREAL * 250))(); ci = (ctypes.c_int * NREAL)()
R["ours_1thread_encode_only_game"] = NREAL / best(lambda: L.yg_encode_only(real, NREAL, inp, ci))
# the contact net alone, on the contact positions' inputs packed together
idx = [i for i in range(NREAL) if ci[i] == 10][:200000]; nc = len(idx)
cin = (ctypes.c_float * (nc * 250))()
for k, i in enumerate(idx): ctypes.memmove(ctypes.byref(cin, k * 1000), ctypes.byref(inp, i * 1000), 1000)
nz = sum(1 for k in range(0, nc * 250, 97) if cin[k] != 0.0) / len(range(0, nc * 250, 97))
R["contact_inputs_nonzero_fraction"] = nz
co = (yg.Out5 * nc)()
R["ours_1thread_contact_net_sparse_exact"] = nc / best(lambda: L.yg_net_batch(2, cin, nc, co, 0))
R["ours_1thread_contact_net_sparse_fma"] = nc / best(lambda: L.yg_net_batch(2, cin, nc, co, 1))
R["ours_1thread_contact_net_dense_fma"] = nc / best(lambda: L.yg_net_dense(2, cin, nc, co))
if T > 1:
    for name, P, n in (("game", real, NREAL), ("calibrate", cal, NCAL)):
        for mode, mn in ((0, "exact"), (1, "fma")):
            def f():
                for _ in range(5): L.yg_eval_mt(P, n, out, mode, T)
            R[f"ours_{T}threads_{name}_{mn}"] = 5 * n / best(f)
# gnubg
import gnubg
def calibrate(threads, iters):
    fd, path = tempfile.mkstemp(); real_out = os.dup(1); sys.stdout.flush(); os.dup2(fd, 1)
    try:
        gnubg.command(f"set threads {threads}"); gnubg.command(f"calibrate {iters}")
    finally:
        os.dup2(real_out, 1); os.close(fd)
    m = re.search(r"Calibration result: (\d+)", open(path).read()); os.remove(path)
    return int(m.group(1)) if m else None
R["gnubg_calibrate_1thread"] = max(calibrate(1, 400) for _ in range(3))
if T > 1: R[f"gnubg_calibrate_{T}threads"] = max(calibrate(T, 400) for _ in range(3))
gnubg.command("set threads 1")
gci = gnubg.cubeinfo(1, -1, 0, 0, (0, 0), 0); gec = gnubg.evalcontext(0, 0, 1, 0, 0.0)
NG = 100000
tup = [(tuple(real[i][0]), tuple(real[i][1])) for i in range(0, NG)]
ev = gnubg.evaluate
def g_eval():
    for t in tup: ev(t, gci, gec)
# the first pass evaluates; a second pass finds every position in gnubg's cache, so it costs the Python call and a
# cache lookup: the difference is gnubg's own time to evaluate a fresh position (a slight underestimate of it)
gnubg.command("clear cache")
t1 = time.perf_counter(); g_eval(); t1 = time.perf_counter() - t1
t2 = best(g_eval)
R["gnubg_python_evaluate_1thread_game_raw"] = NG / t1
R["gnubg_python_call_and_cache_hit_seconds"] = t2 / NG
R["gnubg_1thread_game_fresh_evaluations_estimate"] = NG / (t1 - t2)
for k, v in R.items(): print(f"{k:50s} {v:,.0f}" if isinstance(v, float) and v > 100 else f"{k:50s} {v}")
if len(sys.argv) > 1: json.dump(R, open(sys.argv[1], "w"), indent=1)
