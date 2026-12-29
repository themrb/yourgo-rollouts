"""movegen.py : move generation alone, one thread: for generated game positions, all plays of all 21 rolls
(what one step of a variance-reduced rollout asks for). Prints positions per second and resulting plays per second."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yg
L = yg.load(); N = 20000
P = (yg.Board * N)(); L.yg_gen_positions(99, N, P, 10, 0); M = (yg.Board * 4096)()
best = 1e99; tot = 0
for _ in range(3):
    t = time.perf_counter(); tot = 0
    for i in range(N):
        b = P[i]
        for a in range(1, 7):
            for c in range(1, a + 1): tot += L.yg_moves(b, a, c, M, 4096)
    best = min(best, time.perf_counter() - t)
# the Python loop itself: the same calls on a finished game cost nothing but the call
print(f"{N} positions x 21 rolls: {tot} plays, {tot / (N * 21):.1f} per roll; {best:.2f} s: {tot / best:,.0f} plays per second "
      f"(includes about 0.3 microseconds of Python per call, {N * 21 * 0.3e-6:.2f} s)")
