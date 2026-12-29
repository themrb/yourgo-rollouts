"""prove.py [N] [SEED] [--faults] : the GPU kernel against the CPU evaluator, bit for bit, on the N positions of
tests/equiv_eval.py (same generator, same seeds). Two comparisons: every one of the 250 (race: 214) inputs, and the five
outputs after everything (bearoff lookups and corrections included). The CPU evaluator is itself the reference gnubg's
bit for bit (tests/equiv_eval.py). --faults: instead, plants one-token faults in the kernel one at a time and says
which comparison catches each. Exit status 1 if anything differs (or a fault is missed)."""
import ctypes, os, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "bench"), HERE]
import yg, build_kernel
args = [a for a in sys.argv[1:] if not a.startswith("--")]
N = int(args[0]) if args else 2000000; SEED = int(args[1]) if len(args) > 1 else 11
CH = 100000; PARTS = [(0, 0), (10, 0), (40, 0), (0, 1)]
NAMES = {0: "over", 4: "bearoff two-sided", 6: "bearoff one-sided", 8: "race", 9: "crashed", 10: "contact"}
REC = np.dtype([("cls", "u1"), ("nact", "u1"), ("off0", "u1"), ("off1", "u1"), ("act", "<u2", 42), ("h", "<f4", 50)])
INP = ["off1", "off2", "off3", "break contact", "back chequer", "back anchor", "forward anchor", "piploss", "p1", "p2",
       "backescapes", "acontain", "acontain2", "contain", "contain2", "mobility", "moment2", "enter", "enter2", "timing",
       "backbone", "backg", "backg1", "freepip", "backrescapes"]

def ptr(a, t): return a.ctypes.data_as(ctypes.POINTER(t))

def expand(r):
    """a record of the kernel as the 250 inputs"""
    n = len(r); x = np.zeros((n, 250), "<f4"); act = r["act"]; idx = act & 255; v2 = act >> 8
    for k in range(int(r["nact"].max(initial=0))):
        on = np.nonzero((r["nact"] > k))[0]; i = idx[on, k]; v = v2[on, k]
        val = np.where(v == 255, r["h"][on, (i > 107).astype(int)], v.astype("<f4") * np.float32(0.5))
        x[on, i] = val
    c = r["cls"] >= 9; x[c, 200:] = r["h"][c]
    return x

def check(L, n_total, quiet=False):
    st = {}; per = np.zeros((11, 250), int); worst = np.zeros((11, 250)); distinct = {}
    t0 = time.time(); done = 0; CAP = 50000
    for pi, (rnd, cal) in enumerate(PARTS):
        want = n_total // len(PARTS)
        while want > 0:
            n = min(CH, want); want -= n
            B = np.zeros((n, 2, 25), "<u4"); L.yg_gen_positions(SEED * 1000003 + pi * 7919 + want, n, ptr(B, yg.Board), rnd, cal)
            for lo in range(0, n, CAP):
                b = B[lo:lo + CAP].copy(); m = len(b)
                x = np.zeros((m, 250), "<f4"); cls = np.zeros(m, "<i4"); o = np.zeros((m, 5), "<f4"); g = np.zeros((m, 5), "<f4")
                L.yg_encode_only(ptr(b, yg.Board), m, ptr(x, ctypes.c_float), ptr(cls, ctypes.c_int))
                # the CPU encoder writes rows of 250; a race uses 214 of them and leaves the rest alone
                x[cls == 8, 214:] = 0; x[cls < 8] = 0
                L.yg_eval(ptr(b, yg.Board), m, ptr(o, yg.Out5), 0)
                if L.yg_gpu_eval(0, ptr(b, yg.Board), m, ptr(g, yg.Out5)): sys.exit(L.yg_gpu_error().decode())
                r = np.zeros(m, REC); L.yg_gpu_records(0, m, r.ctypes.data)
                y = expand(r); y[r["cls"] == 8, 214:] = 0
                y[r["cls"] < 8] = 0
                # compared as bits, but a minus zero is a zero: the net passes over both
                dx = (x.view("<u4") != y.view("<u4")) & ~((x == 0) & (y == 0)); do = (o.view("<u4") != g.view("<u4")).any(1)
                dc = cls != r["cls"]
                for c in np.unique(cls):
                    w = cls == c; s = st.setdefault(int(c), [0, 0, 0, 0, 0, 0.0])
                    s[0] += int(w.sum()); s[1] += int(dc[w].sum()); s[2] += int(dx[w].any(1).sum()); s[3] += int(dx[w].sum())
                    s[4] += int(do[w].sum()); s[5] = max(s[5], float(np.abs(o[w] - g[w]).max()))
                    per[c] += dx[w].sum(0); worst[c] = np.maximum(worst[c], np.where(dx[w], np.abs(x[w] - y[w]), 0).max(0))
            done += n
            if not quiet: print(f"  {done} positions, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    return st, per, worst

def report(st, per, worst):
    print(f"{'class':20s} {'positions':>10s} {'class differs':>14s} {'inputs differ':>14s} {'(inputs)':>9s} {'outputs differ':>15s} {'largest':>9s}")
    for c in sorted(st):
        s = st[c]; print(f"{NAMES[c]:20s} {s[0]:10d} {s[1]:14d} {s[2]:14d} {s[3]:9d} {s[4]:15d} {s[5]:9.1e}")
    for c in (8, 9, 10):
        for i in np.nonzero(per[c])[0]:
            nm = INP[(i - 200) % 25] if c > 8 and i >= 200 else f"input {i}"
            print(f"  {NAMES[c]} input {i} ({nm}): {per[c][i]} differ, largest {worst[c][i]:.1e}")
    return sum(s[1] + s[2] + s[4] for s in st.values())

def start(cubin):
    L = yg.load(os.environ.get("YG_LIB")); L.yg_gpu_error.restype = ctypes.c_char_p
    L.yg_gpu_eval.argtypes = [ctypes.c_int, ctypes.POINTER(yg.Board), ctypes.c_int, ctypes.POINTER(yg.Out5)]
    L.yg_gpu_records.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    if L.yg_gpu_init(cubin.encode(), 1, 50000): sys.exit("GPU: " + L.yg_gpu_error().decode())
    return L

FAULTS = [("the pip loss of a double's indirect shot (three dice instead of two)", "const unsigned int e1 = aShot[2 * a] & ~b1;", "const unsigned int e1 = aShot[3 * a] & ~b1;"),
          ("the weights of a point 7 to 11 pips away read one bit off", "acBackbone5[(mFront >> 20) & 0x1f]", "acBackbone5[(mFront >> 19) & 0x1f]"),
          ("a division instead of the rounded reciprocal (last bit of one input)", "afInput[I_MOBILITY] = (float) n OVER(3600.0f);", "afInput[I_MOBILITY] = (float) n / (3600.0f);"),
          ("the output sums folded in another order (last bit of an output)", "((q[0] + q[1]) + (q[2] + q[3]))", "((q[0] + q[2]) + (q[1] + q[3]))"),
          ("crashed: one chequer more", "const int N = 6;", "const int N = 7;"),
          ("a gammon chance just under 0.0001 kept", "if (v[k] < 1 / 10000.0f)", "if (v[k] < 1 / 10001.0f)"),
          ("race: the crossover count from the 7 point on, wrong weight", "cross += b[j][i] * k;", "cross += b[j][i] * 1;")]

if __name__ == "__main__":
    os.makedirs(f"{ROOT}/build", exist_ok=True); cub = f"{ROOT}/build/yg_gpu.cubin"
    if "--one" in sys.argv:         # one fault, in its own process
        k = int(args[2]); cub = f"{ROOT}/build/fault{k}.cubin"; build_kernel.build(cub, subs=[FAULTS[k][1:]])
        st, per, worst = check(start(cub), N, True); os.unlink(cub)
        print(f"fault {k}, {FAULTS[k][0]}: class differs {sum(s[1] for s in st.values())}, positions with an input differing "
              f"{sum(s[2] for s in st.values())}, with an output differing {sum(s[4] for s in st.values())} of {sum(s[0] for s in st.values())}")
        sys.exit(0 if any(s[1] + s[2] + s[4] for s in st.values()) else 1)
    if "--faults" in sys.argv:
        missed = [k for k in range(len(FAULTS)) if subprocess.run([sys.executable, __file__, str(N), str(SEED), str(k), "--one"]).returncode]
        print("missed:", missed or "none"); sys.exit(1 if missed else 0)
    build_kernel.build(cub); st, per, worst = check(start(cub), N); bad = report(st, per, worst)
    print(f"total {sum(s[0] for s in st.values())} positions: {'identical in every bit' if not bad else 'DIFFERENCES'}"); sys.exit(1 if bad else 0)
