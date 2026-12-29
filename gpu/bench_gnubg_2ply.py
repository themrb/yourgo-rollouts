"""bench_gnubg_2ply.py [PROCESSES] [POSITIONS] : gnubg's own cubeless 2-ply evaluations a second on the contact positions of bench_search.py,
shared out over PROCESSES one-thread gnubgs (each with its own cache)."""
import multiprocessing as mp, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bench"))
def run(a):
    w, W, NP = a; import yg, gnubg; L = yg.load(); S = 37; B = (yg.Board * (NP * S))(); L.yg_gen_positions(284, NP * S, B, 15, 0)
    pos = [(tuple(B[i][0]), tuple(B[i][1])) for i in range(0, NP * S, S) if L.yg_classify(B[i]) == 10][w::W]; ci = gnubg.cubeinfo(1, -1, 0, 0, (0, 0), 0); ec = gnubg.evalcontext(0, 2, 1, 1, 0.0)
    bar.wait(); t = time.monotonic()
    for p in pos: gnubg.evaluate(p, ci, ec)
    return len(pos), time.monotonic() - t
def init(b): global bar; bar = b
if __name__ == "__main__":
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 10; NP = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    with mp.get_context("spawn").Pool(W, init, (mp.get_context("spawn").Barrier(W),)) as p: r = p.map(run, [(w, W, NP) for w in range(W)], 1)
    n = sum(x[0] for x in r); t = max(x[1] for x in r); print(f"gnubg, {W} processes: {n} contact positions at 2-ply cubeless in {t:.2f} s: {n / t:.0f} a second", flush=True); os._exit(0)
