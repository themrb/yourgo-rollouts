"""prove_play.py PLIES N [SEED] : the play of a roll through the Normal move filter (yg_gc_best) against the installed gnubg's own FindBestMove(), N positions over money and match cubes: the
position after the play must be the same. Where it is not, says whether gnubg's two plays have the same equity to the last bit (a tie, whose order gnubg leaves to the C library)."""
import collections, ctypes, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT + "/bench"]
import yg, cube_tables as ct
from ctypes import byref
PL, N, SEED = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1; rng = random.Random(SEED)
L = yg.load(); L.yg_gpu_error.restype = ctypes.c_char_p; G = ct.lib()
if L.yg_gpu_init(f"{ROOT}/build/yg_gpu.cubin".encode(), 0, 0) or L.yg_gs_init(1, 1024): sys.exit(L.yg_gpu_error().decode())
CFG = [dict(jacoby=1), dict(jacoby=1, nCube=2, owner=0), dict(jacoby=1, nCube=2, owner=1), dict(jacoby=0, move=1), dict(matchto=7, score=(2, 3)), dict(matchto=5, score=(4, 2), crawford=1), dict(matchto=5, score=(4, 2)), dict(matchto=9, score=(1, 5), nCube=2, owner=1, move=1)]
class MF(ctypes.Structure): _fields_ = [("a", ctypes.c_int), ("e", ctypes.c_int), ("t", ctypes.c_float)]
F = (MF * 16).in_dll(G, "defaultFilters"); B = (yg.Board * (N * 23))(); L.yg_gen_positions(SEED * 97 + 3, N * 23, B, 12, 0); good = [i * 23 for i in range(N) if L.yg_classify(B[i * 23]) > 0]; st = collections.Counter(); tg = tc = 0.0; ec = ct.context(PL)
for ic, kw in enumerate(CFG):
    idx = good[len(good) * ic // len(CFG):len(good) * (ic + 1) // len(CFG)]; n = len(idx); ci = ct.cube(**kw); _, d = ct.state_of(ci); V, num = ct.tables([ci] + ([d] if d is not None else [])); L.yg_gc_tables(V, int(PL < 2))
    Q = (yg.Board * n)(*[B[i] for i in idx]); K = (ctypes.c_uint32 * (7 * n))(); L.yg_pack(Q, n, K); dice = (ctypes.c_ubyte * 2 * n)(*[(ctypes.c_ubyte * 2)(*sorted((rng.randint(1, 6), rng.randint(1, 6)), reverse=True)) for _ in range(n)]); A = (ctypes.c_uint32 * (7 * n))(); S = (ctypes.c_float * n)()
    for i in range(n): K[7 * i + 6] |= 0x8000 | ci.fMove << 8
    t = time.time(); r = L.yg_gc_best(0, K, dice, n, PL, A, S, None); tg += time.time() - t
    if r: sys.exit(L.yg_gpu_error().decode())
    t = time.time()
    for i in range(n):
        b = yg.Board.from_buffer_copy(Q[i]); mv = (ctypes.c_int * 8)(); c2 = ct.CI.from_buffer_copy(ci); G.FindBestMoveNoLocking(mv, int(dice[i][0]), int(dice[i][1]), byref(b), byref(c2), byref(ec), byref(F)); sw = yg.Board(); sw[0][:] = b[1][:]; sw[1][:] = b[0][:]; k = (ctypes.c_uint32 * 7)(); L.yg_pack(byref(sw), 1, k); st["n"] += 1
        if any((A[7 * i + j] & (0xff if j == 6 else 0xffffffff)) != k[j] for j in range(7)):
            e0 = ct.context(0); st["differ"] += 1
            def eq(key):
                q = yg.Board(); L.yg_unpack(key, byref(q)); o = (ctypes.c_float * 7)(); c3 = ct.cube(ci.nCube, ci.fCubeOwner, 1 - ci.fMove, ci.nMatchTo, (ci.s0, ci.s1), ci.fCrawford, ci.fJacoby); G.GeneralEvaluationENoLocking(o, byref(q), byref(c3), byref(ec)); return o[6]
            st["ties"] += eq((ctypes.c_uint32 * 7)(*A[7 * i:7 * i + 7])) == eq(k)
    tc += time.time() - t
print(f"{PL}-ply play, Normal filter: {st['n']} positions, another play in {st['differ']}, of which ties to the last bit {st['ties']}; GPU {tg:.2f} s, gnubg {tc:.1f} s"); sys.stdout.flush(); os._exit(1 if st["differ"] > st["ties"] else 0)
