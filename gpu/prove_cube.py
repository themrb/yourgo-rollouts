"""prove_cube.py [N] [SEED] : cubemath.h's formulas against the installed gnubg's own Cl2CfMoney() and Cl2CfMatch(), bit for bit: N random sets of five chances for
money (with and without the Jacoby rule, three cubes) and N for match play over random scores to 25 points, cubes and Crawford."""
import ctypes, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, HERE + "/../bench"]
import cube_tables as ct
L = ctypes.CDLL(HERE + "/../build/libyg.so"); G = ct.lib(); assert L.yg_cm_sizes(0) == ctypes.sizeof(ct.State) and L.yg_cm_sizes(1) == ctypes.sizeof(ct.View)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300000; rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 1); B = 500
def chances():
    r = rng.random(); p = rng.random() if r < .8 else rng.choice((0.0, 1.0, 1e-8, 0.99999994, 1e-6, rng.random() * 1e-3, 1 - rng.random() * 1e-3)); g = p * rng.random() ** rng.choice((1, 3)); b = g * rng.random() ** 3; h = (1 - p) * rng.random() ** rng.choice((1, 3)); c = h * rng.random() ** 3
    return (p, g, b, h, c) if rng.random() < .9 else (p, 0.0, 0.0, h, c) if rng.random() < .5 else (p, g, b, 0.0, 0.0)
def run(ci, fn):
    V, num = ct.tables([ci], 0); m = ci.fMove; v = (ctypes.c_float * 5 * B)(*[(ctypes.c_float * 5)(*chances()) for _ in range(B)]); x = (ctypes.c_float * B)(*[rng.choice((0.68, 0.76, 0.6, 0.0, 1.0, rng.random())) for _ in range(B)])
    want = (ctypes.c_float * B)(*[fn(ctypes.byref(v[i]), ctypes.byref(ci), x[i]) for i in range(B)]); first = ctypes.c_int(); bad = L.yg_cm_compare(ctypes.byref(V[m]), 0, v, x, want, B, ctypes.byref(first))
    if bad: i = first.value; return bad, (list(v[i]), x[i], want[i], (ci.nCube, ci.fCubeOwner, ci.fMove, ci.nMatchTo, ci.s0, ci.s1, ci.fCrawford, ci.fJacoby))
    return 0, None
tot = {"money": [0, 0], "match": [0, 0]}; ex = []
while tot["money"][0] < N:
    for jac in (0, 1):
        for own in (-1, 0, 1):
            for m in (0, 1): b, e = run(ct.cube(1, own, m, jacoby=jac), G.Cl2CfMoney); tot["money"][0] += B; tot["money"][1] += b; ex += [e] if e else []
while tot["match"][0] < N:
    n = rng.randint(1, 25); sc = (rng.randrange(n), rng.randrange(n)) if rng.random() < .6 else rng.choice(((n - 1, rng.randrange(n)), (rng.randrange(n), n - 1), (max(n - 2, 0), max(n - 2, 0)))); cr = int((n - 1 in sc) and rng.random() < .4); q = rng.choice((1, 1, 2, 4, 8))
    b, e = run(ct.cube(q, rng.choice((0, 1)) if q > 1 else -1, rng.choice((0, 1)), n, sc, cr), G.Cl2CfMatch); tot["match"][0] += B; tot["match"][1] += b; ex += [e] if e else []
for k, (n, b) in tot.items(): print(f"{k}: {n} answers, {b} differ in any bit")
for e in ex[:6]: print("  first:", e)
sys.stdout.flush(); os._exit(1 if any(b for _, b in tot.values()) else 0)
