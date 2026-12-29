"""Tables of cube states (src/cubemath.h, cm_view) made by asking the installed gnubg's own exported functions, and direct calls to its
evaluation for the proofs. Needs a Python that imports gnubg. No numpy."""
import ctypes, importlib, os
from ctypes import c_int, c_float, c_uint, POINTER, byref, Structure
K, LV = 14, 7
class CI(Structure): _fields_ = [(n, c_int) for n in ("nCube", "fCubeOwner", "fMove", "nMatchTo", "s0", "s1", "fCrawford", "fJacoby", "fBeavers")] + [("gp", c_float * 4), ("bgv", c_int)]
class EC(Structure): _fields_ = [("bits", c_uint), ("noise", c_float)]
class State(Structure): _fields_ = [("kind", c_int), ("dbl", c_int), ("own", c_int), ("dp", c_float), ("gw", c_float), ("gl", c_float), ("bw", c_float), ("bl", c_float), ("W", c_float), ("L", c_float),
                                    ("nd", c_float * 6), ("np", c_int), ("alive", c_int * LV), ("c", c_float * 7 * 2 * LV)]
class View(Structure): _fields_ = [("match", c_int), ("jacoby", c_int), ("k", c_int), ("pad", c_int), ("s", State * K)]
Views = View * 2
_G = None
def lib():
    global _G
    if _G: return _G
    import gnubg
    d = os.path.dirname(gnubg.__file__); so = [f for f in os.listdir(d) if f.startswith("_gnubg") and f.endswith(".so")][0]; _G = G = ctypes.CDLL(os.path.join(d, so))
    G.getME.restype = c_float; G.Cl2CfMoney.restype = G.Cl2CfMatch.restype = c_float; G.Cl2CfMoney.argtypes = G.Cl2CfMatch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, c_float]
    G._met = ctypes.addressof(c_float.in_dll(G, "aafMET")); G._pc = ctypes.addressof(c_float.in_dll(G, "aafMETPostCrawford"))
    G.getME.argtypes = [c_int] * 7 + [ctypes.c_void_p] * 2; G.getMEMultiple.argtypes = [c_int] * 7 + [ctypes.c_void_p] * 4
    G.SetCubeInfo.argtypes = [POINTER(CI), c_int, c_int, c_int, c_int, POINTER(c_int * 2), c_int, c_int, c_int, c_int]
    return G
def cube(nCube=1, owner=-1, move=0, matchto=0, score=(0, 0), crawford=0, jacoby=0):
    ci = CI()
    if lib().SetCubeInfo(byref(ci), nCube, owner, move, matchto, byref((c_int * 2)(*score)), crawford, jacoby, 0, 0): raise ValueError("not a cube position")
    return ci
def context(plies, cubeful=1): return EC(cubeful | plies << 1 | 1 << 5 | 1 << 6, 0.0)
def state_of(ci):
    """the state as ci's side on roll sees it; its doubled state (a CI, the same side on roll) or None"""
    G = lib(); s = State(); m = ci.fMove; fc, dp = c_int(), c_float(); G.GetDPEq(byref(fc), byref(dp), byref(ci)); s.dp = dp.value
    s.own = 1 if ci.fCubeOwner == -1 else 2 if ci.fCubeOwner == m else 3; s.kind = s.own
    s.gw, s.gl, s.bw, s.bl = ci.gp[m], ci.gp[1 - m], ci.gp[2 + m], ci.gp[3 - m]
    if ci.nMatchTo:
        N = ci.nMatchTo
        if (ci.s0 + ci.nCube >= N and ci.s1 + ci.nCube >= N) or (ci.s0 == ci.s1 == N - 2) or ci.fCrawford: s.kind = 0
        me = lambda who: G.getME(ci.s0, ci.s1, N, m, ci.nCube, who, ci.fCrawford, G._met, G._pc); s.W, s.L = me(m), me(1 - m); R = (c_float * 30 * 2)()
        G.getMEMultiple(ci.s0, ci.s1, N, ci.nCube, -1, -1, ci.fCrawford, G._met, G._pc, byref(R[0]), byref(R[1]))
        for i, j in enumerate((0, 1, 2, 5, 6, 7)): s.nd[i] = R[m][j]
        if s.kind:
            i, j = N - ci.s0 - 1, N - ci.s1 - 1; n, c = 0, ci.nCube
            while i >= 2 * c and j >= 2 * c: n += 1; c *= 2
            s.np = n; prime = lambda a, b, c: 2 * c if a < 2 * c and b >= 2 * c else c
            for q in range(n + 1):
                c = ci.nCube << q; G.getMEMultiple(ci.s0, ci.s1, N, c, prime(i, j, c), prime(j, i, c), ci.fCrawford, G._met, G._pc, byref(R[0]), byref(R[1])); s.alive[q] = int(not (i < 2 * c or j < 2 * c))
                for rel in (0, 1):
                    k = m ^ rel; r = R[k]; o = 10 if k else 0
                    for x, y in enumerate(((6, 6, 6, 0, 1, 3, 4) if s.alive[q] else (16 + o, 18 + o, 19 + o, 0, 11 + o, 13 + o, 14 + o))): s.c[q][rel][x] = r[y]
    d = cube(2 * ci.nCube, 1 - m, m, ci.nMatchTo, (ci.s0, ci.s1), ci.fCrawford, ci.fJacoby) if fc.value else None
    return s, d
def tables(roots, turns=6):
    """roots: cube positions (CI) at one score. Returns (the two sides' views, {(cube size or 0, owner): state number})."""
    V = Views(); money = not roots[0].nMatchTo; key = lambda c: (0 if money else c.nCube, c.fCubeOwner); num, todo = {}, []
    for c in roots:
        if key(c) not in num: num[key(c)] = len(num); todo.append((c, 0))
    while todo:
        c, depth = todo.pop(0); i = num[key(c)]
        for m in (0, 1):
            ci = cube(c.nCube, c.fCubeOwner, m, c.nMatchTo, (c.s0, c.s1), c.fCrawford, roots[0].fJacoby); s, d = state_of(ci); s.dbl = -1
            if d is not None and depth < turns:
                if key(d) not in num:
                    if len(num) == K: raise ValueError("more cube states than a table holds")
                    num[key(d)] = len(num); todo.append((d, depth + 1))
                s.dbl = num[key(d)]
            V[m].s[i] = s
    for m in (0, 1): V[m].match, V[m].jacoby, V[m].k = int(not money), roots[0].fJacoby, len(num)
    return V, num
