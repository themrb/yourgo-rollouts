"""prove_dice.py : our rollout dice against the installed gnubg's own. (1) RolloutDice() past the 128 turns of its lists, the generator seeded as its rollout loop does; (2) the lists themselves, which gnubg keeps to itself: one 36-game rollout by
gnubg's own command, its seed given, against ours with that seed: the printed equities and errors must be the same to the last digit printed."""
import ctypes, os, re, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT + "/bench"]
import prove_rollout as pr; ct, G = pr.setup(); import roll, yg, gnubg
L = yg.load(); D = roll.Lists(); bad = n = 0; ctx = ctypes.c_void_p.in_dll(G, "rngctxRollout")
for seed in (1, 31415, 987654):
    L.yg_dice_lists(seed, ctypes.byref(D))
    for game in range(0, 1296, 7):
        G.InitRNGSeed(ctypes.c_uint(seed + (game << 8)), pr.MERSENNE, ctx); late = ctypes.c_void_p()
        for turn in [0, 1, 5, 127] + list(range(128, 150)):
            d = (ctypes.c_uint * 2)(); o = (ctypes.c_ubyte * 2)(); rn = ctypes.c_int(pr.MERSENNE); G.RolloutDice(turn, game, 0, d, ctypes.byref(rn), ctx, 1, ctypes.byref(D)); L.yg_dice(ctypes.byref(D), game, turn, ctypes.byref(late), o); n += 1; bad += sorted(d) != sorted(o)
        L.yg_dice_free(ctypes.byref(late))
print(f"dice: {n} rolls, {bad} differ from gnubg's"); sys.stdout.flush()
pid, dice, mv = "4HPwATDgc/ABMA", (3, 1), "8/5 6/5"; seed = 31415; f = tempfile.mkdtemp() + "/r.txt"; keep = os.dup(1); os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
for c in ["set automatic game off", "set automatic roll off", "set automatic move off", "set jacoby on", "set beavers 0", "set player 0 human", "set player 1 human", "set confirm new off", "set output digits 6", "set threads 1", f"set rollout seed {seed}", "set rollout trials 36", "new game", "set board " + pid, "set dice 3 1", "move " + mv, "previous", "set analysis chequerplay evaluation plies 0", "analyse move", "analyse rollout move 1 2", f"export position text {f}"]: gnubg.command(c)
ctypes.CDLL(None).fflush(None); os.dup2(keep, 1); text = open(f).read(); rows = re.findall(r"\d+\. Rollout\s+(.+?)\s+Eq\.:\s+([-+][\d.]+)[^\n]*\n\s+([\d.]+) ([\d.]+) ([\d.]+) - [\d.]+ ([\d.]+) ([\d.]+) CL\s+([-+][\d.]+) CF\s+([-+][\d.]+)\s*\n\s+\[([\d.]+) ([\d.]+) ([\d.]+) - [\d.]+ ([\d.]+) ([\d.]+) CL\s+([\d.]+) CF\s+([\d.]+)\]", text)
t = gnubg.position_from_id(pid); t = (tuple(t[0]), tuple(t[1]))
def apply(t, mv):
    me = list(t[1]); opp = list(t[0]); m = gnubg.parse_move(mv); m = [x for p in m for x in p] if isinstance(m[0], tuple) else list(m)
    for k in range(0, len(m) - 1, 2):
        if m[k] <= 0: break
        me[m[k] - 1] -= 1; o = 24 - m[k + 1]
        if m[k + 1] > 0 and opp[o] == 1: opp[o] = 0; opp[24] += 1
        if m[k + 1] > 0: me[m[k + 1] - 1] += 1
    return (tuple(opp), tuple(me))
R = roll.Roller(1); ok = len(rows) == 2
for move in (1, 0):
    ci = ct.cube(jacoby=1, move=move); r = R.plays([apply(t, x[0]) for x in rows], ci, seed=seed, trials=36, limit=None)
    for x, s in zip(rows, r.alts):
        mine = [s["mean"][k] for k in (0, 1, 2, 3, 4, 5, 6)]; gn = [float(v) for v in x[2:9]]; e = [s["se"][k] for k in range(7)]; ge = [float(v) for v in x[9:16]]; d = max(abs(a - b) for a, b in zip(mine, gn)); de = max(abs(a - b) for a, b in zip(e, ge)); print(f"gnubg's rollout command, play {x[0]}: largest difference in seven numbers {d:.7f}, in their errors {de:.7f}; CF gnubg {gn[6]:+.6f} ours {mine[6]:+.6f}"); ok &= d < 2e-6 and de < 3e-6
sys.stdout.flush(); os._exit(0 if ok and not bad else 1)
