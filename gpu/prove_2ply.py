"""prove_2ply.py [N] [SEED] [PLIES] : gnubg's own cubeless n-ply evaluation (the installed module, pruning on) against the GPU's
(yg_gs_eval) and the CPU reference's, bit for bit, on N positions of tests/equiv_play.py's kind. Run with a Python that imports gnubg."""
import ctypes, os, struct, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, os.path.join(ROOT, "bench"))
import yg, gnubg
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5000; SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 9; PL = int(sys.argv[3]) if len(sys.argv) > 3 else 2
L = yg.load(); L.yg_gpu_error.restype = ctypes.c_char_p; vp = ctypes.c_void_p
if L.yg_gpu_init(f"{ROOT}/build/yg_gpu.cubin".encode(), 0, 0) or L.yg_gs_init(1, 2048): sys.exit(L.yg_gpu_error().decode())
STEP = 37; B = (yg.Board * (N * STEP))(); L.yg_gen_positions(SEED * 31 + 5, N * STEP, B, 15, 0)    # every 37th, so neighbours are not all one roll's plays
Q = (yg.Board * N)()
for i in range(N): ctypes.memmove(ctypes.byref(Q[i]), ctypes.byref(B[i * STEP]), ctypes.sizeof(yg.Board))
K = (ctypes.c_uint32 * (7 * N))(); L.yg_pack(Q, N, K); G = (yg.Out5 * N)(); C = (yg.Out5 * N)()
t = time.time(); r = L.yg_gs_eval(0, K, N, PL, G); tg = time.time() - t
if r: sys.exit(L.yg_gpu_error().decode())
ci = gnubg.cubeinfo(1, -1, 0, 0, (0, 0), 0); ec = gnubg.evalcontext(0, PL, 1, 1, 0.0); st = {}; first = []; f32 = lambda x: struct.pack("f", x); tc = time.time()
for i in range(N):
    b = (tuple(Q[i][0]), tuple(Q[i][1])); g = gnubg.evaluate(b, ci, ec); L.yg_eval_ply(ctypes.byref(K, 28 * i), PL, ctypes.byref(C[i])); s = st.setdefault(gnubg.classify(b), [0, 0, 0, 0.0]); s[0] += 1
    dg = max(abs(G[i][k] - g[k]) for k in range(5)); s[3] = max(s[3], dg)
    if any(f32(G[i][k]) != f32(g[k]) for k in range(5)):
        s[1] += 1
        if len(first) < 4: first.append((gnubg.position_id(b), gnubg.classify(b), list(G[i]), list(C[i]), g[:5]))
    if any(f32(G[i][k]) != f32(C[i][k]) for k in range(5)): s[2] += 1
for c in sorted(st): print(f"class {c:2d}: {st[c][0]:6d} positions, GPU differs from gnubg {st[c][1]}, GPU from our CPU {st[c][2]}, largest {st[c][3]:.1e}")
print(f"{N} positions at {PL}-ply cubeless: {sum(s[1] for s in st.values())} differ from gnubg (GPU {tg:.2f} s)")
for x in first: print("differs:", x)
sys.stdout.flush(); os._exit(1 if any(s[1] for s in st.values()) else 0)
