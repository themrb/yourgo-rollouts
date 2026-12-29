"""equiv_play.py [N] [SEED] : 0-ply play selection, ours against gnubg's, on N generated positions with random rolls.

For each position and roll: gnubg.find_best_moves at 0-ply cubeless gives every legal play with its equity; ours is
yg_moves + yg_eval + the cubeless equity. Compared: the number of plays, the equities as multisets (to 0.0000005: the equity is a sum of the chances, and gnubg's -ffast-math build
adds them in another order than plain C does), and
that the position after gnubg's best play is the position after ours. Exit status 1 on any difference."""
import sys, os, struct, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))
import yg, gnubg
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1
L = yg.load(); rng = random.Random(SEED)
ci = gnubg.cubeinfo(1, -1, 1, 0, (0, 0), 0); ec = gnubg.evalcontext(0, 0, 1, 0, 0.0)
f32 = lambda x: struct.unpack("f", struct.pack("f", x))[0]

def apply(t, mv):
    """the board after the play mv = (from, to, from, to, ...) by the side on roll (t[1]); points 1..24, 25 the bar, 0 off"""
    opp, me = list(t[0]), list(t[1])
    for k in range(0, len(mv), 2):
        a, b = mv[k], mv[k + 1]
        if a <= 0: break
        me[a - 1] -= 1
        if b > 0:
            o = 23 - (b - 1)
            if opp[o] == 1: opp[o] = 0; opp[24] += 1
            me[b - 1] += 1
    return (tuple(opp), tuple(me))

B = (yg.Board * N)(); L.yg_gen_positions(SEED * 31 + 5, N, B, 15, 0)
M = (yg.Board * 4096)(); O = (yg.Out5 * 4096)()
n = bad_count = bad_eq = bad_best = skipped = 0; ties = cut = inexact = 0; worst = 0.0
for i in range(N):
    if L.yg_classify(B[i]) == 0: skipped += 1; continue
    d0, d1 = rng.randint(1, 6), rng.randint(1, 6)
    t = (tuple(B[i][0]), tuple(B[i][1]))
    g = gnubg.find_best_moves(t, ci, ec, (d0, d1))
    m = L.yg_moves(B[i], d0, d1, M, 4096)
    n += 1
    if m != len(g): bad_count += 1; continue
    if m == 0: continue
    for k in range(m):       # swap: the other side on roll
        for p in range(25): M[k][0][p], M[k][1][p] = M[k][1][p], M[k][0][p]
    L.yg_eval(M, m, O, 0)
    eq = []
    for k in range(m):
        o = O[k]; e = f32(f32(f32(o[0] * 2.0) - 1.0) + f32(o[1] - o[3]))   # float arithmetic in gnubg's order
        eq.append(-f32(e + f32(o[2] - o[4])))
    d = max(abs(a - b) for a, b in zip(sorted(eq), sorted(f32(x["score"]) for x in g))); worst = max(worst, d)
    if d > 5e-7: bad_eq += 1; continue
    if d > 0: inexact += 1
    top = max(eq)
    if eq.count(top) > 1: ties += 1; continue
    k = eq.index(top)
    ours = (tuple(M[k][1]), tuple(M[k][0]))      # back to the mover's side on roll
    mv = g[0]["move"]
    if len(mv) % 2 or 0 in mv: cut += 1; continue    # a play that bears off: the module's tuple stops at the first 'off'
    if apply(t, mv) != ours: bad_best += 1
print(f"{n} positions with a roll ({skipped} finished games skipped): plays counted differently in {bad_count}, "
      f"equities differing by more than 0.0000005 in {bad_eq} (largest difference {worst:.1e}; {inexact} positions differ at all:"
      f" gnubg's build adds the five chances up in another order, the chances themselves are the same bits), another best play in {bad_best}; {ties} with tied best plays and {cut} whose best play bears off not compared play for play (their equities are)")
sys.exit(1 if bad_count + bad_eq + bad_best else 0)
