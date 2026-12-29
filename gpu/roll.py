"""roll.py : the rollout loop's Python side (DESIGN.md 17): a decision rolled out as the site's "rollout by hand" does, its statistics and stop rule. Needs a Python that imports gnubg (for the cube's tables).
  R = Roller(streams=2); R.plays(board, cube, plays) or R.double(board, cube)
board: gnubg's, the side on roll second; cube: cube_tables.cube(); plays: the positions after each play as gnubg holds them (the side that played second)."""
import ctypes, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [p for p in (HERE, ROOT + "/bench") if p not in sys.path]
import yg, cube_tables as ct
U = ctypes.c_uint32
class Alt(ctypes.Structure): _fields_ = [("key", U * 7), ("cube", ctypes.c_int), ("basis", ctypes.c_int)]
class Lists(ctypes.Structure): _fields_ = [("a", ctypes.c_ubyte * 36 * 128 * 6), ("seed", ctypes.c_int)]
class Job(ctypes.Structure): _fields_ = [("alt", ctypes.c_void_p), ("dice", ctypes.c_void_p)] + [(k, ctypes.c_int) for k in ("plies", "luck", "dectop", "invert")]
class Stat(ctypes.Structure): _fields_ = [(k, ctypes.c_long) for k in ("turns", "cubes", "doubles", "passes", "longest")] + [(k, ctypes.c_double) for k in ("t_cube", "t_luck", "t_play")]
class GpuError(RuntimeError): pass
NAMES = ("win", "win gammon", "win backgammon", "lose gammon", "lose backgammon", "cubeless", "cubeful")
class Roller:
    def __init__(self, streams=2, cubin=None, size=2048):
        self.L = L = yg.load(); L.yg_gpu_error.restype = ctypes.c_char_p; self.streams = streams
        if L.yg_gpu_init((cubin or f"{ROOT}/build/yg_gpu.cubin").encode(), 0, 0) or L.yg_gs_init(streams, size): raise GpuError(L.yg_gpu_error().decode())
    def tables(self, cubes):
        self.V, self.num = ct.tables(cubes, 12); self.match = bool(cubes[0].nMatchTo)
        if self.L.yg_gc_tables(self.V, 0): raise GpuError(self.L.yg_gpu_error().decode())
    def alt(self, board, ci, basis):
        """board: the side on roll second; ci: the cube with that side on roll"""
        b = board if isinstance(board, yg.Board) else yg.board_from_tuple(board); a = Alt(); self.L.yg_pack(ctypes.byref(b), 1, a.key); a.key[6] |= 0x8000 | ci.fMove << 8 | self.num[(ci.nCube if self.match else 0, ci.fCubeOwner)] << 9; a.cube, a.basis = ci.nCube, basis; return a
    def games(self, alts, which, seed, dectop, invert, luck=1, plies=2):
        """which: (position, game number) pairs. Their results, seven numbers each."""
        A = (Alt * len(alts))(*alts); D = Lists(); self.L.yg_dice_lists(seed, ctypes.byref(D)); J = Job(ctypes.addressof(A), ctypes.addressof(D), plies, luck, dectop, invert); n = len(which); W = (ctypes.c_int * 2 * n)(*[(ctypes.c_int * 2)(*w) for w in which]); O = (ctypes.c_float * 7 * n)(); self.stat = Stat()
        if self.L.yg_roll(self.streams, ctypes.byref(J), W, n, O, ctypes.byref(self.stat)): raise GpuError(self.L.yg_gpu_error().decode())
        return [tuple(o) for o in O]
    def run(self, alts, seed, dectop, invert, cis, cube_rollout=False, trials=1296, minimum=144, limit=0.008, luck=1, plies=2, round_=144):
        """Games in rounds of `round_` until a play's cubeless and cubeful standard errors are both within `limit` (None: no stop rule) or it has had `trials`. The two sides of a cube decision stop together."""
        res = [[] for _ in alts]; on = set(range(len(alts))); t = time.monotonic(); self.turns = 0
        while on:
            n = min(len(res[a]) for a in on); m = min(trials - n, round_ if limit else trials); which = [(a, len(res[a]) + i) for a in sorted(on) for i in range(m)]
            for (a, _), o in zip(which, self.games(alts, which, seed, dectop, invert, luck, plies)): res[a].append(o)
            self.turns += self.stat.turns
            for a in list(on):
                s = stats(res[a]); c0 = cis[0] if cube_rollout else cis[a]
                if len(res[a]) >= trials or (limit and len(res[a]) >= minimum and self.error(s, 5, cis[a], c0, cube_rollout) <= limit and self.error(s, 6, cis[a], c0, cube_rollout) <= limit): on.discard(a)
            if cube_rollout and 0 < len(on) < len(alts): on = {a for a in range(len(alts)) if len(res[a]) < trials}
        self.seconds = time.monotonic() - t; return Result(res, cis, cube_rollout, self.seconds, seed)
    def error(self, s, k, ci, c0, cube_rollout):
        """the stop rule's standard error: in equity (gnubg's check_sds())"""
        e = s["se"][k]
        if not self.match: return e * (ci.nCube // c0.nCube if cube_rollout and k == 5 else 1)
        return e * span(ci) / span(c0) if k == 5 else e * 2 / span(c0)
    def plays(self, plays, ci, seed=1, **kw):
        op = ct.cube(ci.nCube, ci.fCubeOwner, 1 - ci.fMove, ci.nMatchTo, (ci.s0, ci.s1), ci.fCrawford, ci.fJacoby); self.tables([op]); return self.run([self.alt((p[1], p[0]), op, ci.nCube) for p in plays], seed, 1, 1, [ci] * len(plays), **kw)
    def double(self, board, ci, seed=1, **kw):
        _, d = ct.state_of(ci)
        if d is None: raise ValueError("the side on roll may not double")
        self.tables([ci, d]); return self.run([self.alt(board, ci, ci.nCube), self.alt(board, d, ci.nCube)], seed, 0, 0, [ci, d], cube_rollout=True, **kw)
def span(ci):
    """match equity between winning and losing the cube's worth"""
    G = ct.lib(); me = lambda who: G.getME(ci.s0, ci.s1, ci.nMatchTo, ci.fMove, ci.nCube, who, ci.fCrawford, G._met, G._pc); return me(ci.fMove) - me(1 - ci.fMove)
def mwc2eq(x, ci):
    G = ct.lib(); me = lambda who: G.getME(ci.s0, ci.s1, ci.nMatchTo, ci.fMove, ci.nCube, who, ci.fCrawford, G._met, G._pc); w, l = me(ci.fMove), me(1 - ci.fMove); return (2 * x - (w + l)) / (w - l)
def stats(rows):
    n = len(rows); mean = [math.fsum(r[k] for r in rows) / n for k in range(7)]; var = [math.fsum((r[k] - mean[k]) ** 2 for r in rows) / (n - 1) if n > 1 else 0.0 for k in range(7)]; return dict(n=n, mean=mean, se=[math.sqrt(v / n) for v in var])
class Result:
    def __init__(self, res, cis, cube_rollout, seconds, seed):
        self.rows, self.cis, self.seconds, self.seed = res, cis, seconds, seed; self.alts = []; match = bool(cis[0].nMatchTo); c = lambda a: cis[0] if cube_rollout else cis[a]
        for a, r in enumerate(res):
            s = stats(r); s["equity"] = mwc2eq(s["mean"][6], c(a)) if match else s["mean"][6]; s["equity_se"] = s["se"][6] * 2 / span(c(a)) if match else s["se"][6]; self.alts.append(s)
        self.match = match; self.c = c
    def difference(self, a, b):
        """a's equity less b's: the difference, gnubg's joint standard error, and the paired one over the games both played (the same dice)"""
        x, y = self.alts[a], self.alts[b]; n = min(x["n"], y["n"]); d = [self.rows[a][i][6] - self.rows[b][i][6] for i in range(n)]; m = math.fsum(d) / n; se = math.sqrt(math.fsum((v - m) ** 2 for v in d) / (n - 1) / n) * (2 / span(self.c(0)) if self.match else 1); return x["equity"] - y["equity"], math.hypot(x["equity_se"], y["equity_se"]), se
    def __str__(self):
        out = [f"{a + 1}. {s['n']} games: equity {s['equity']:+.4f} (se {s['equity_se']:.4f}); " + ", ".join(f"{NAMES[k]} {s['mean'][k]:.4f} ({s['se'][k]:.4f})" for k in range(6)) + (f", match equity {s['mean'][6]:.4f} ({s['se'][6]:.4f})" if self.match else "") for a, s in enumerate(self.alts)]
        out += [f"1 less {b + 1}: {d:+.4f}, joint se {j:.4f}, paired se {p:.4f}" for b in range(1, len(self.alts)) for d, j, p in [self.difference(0, b)]]; return "\n".join(out) + f"\n{self.seconds:.1f} s"
