"""one.py SEED OUTDIR [TRIALS] : one close decision for "is 5-ply nearer a long rollout than 4-ply?" (DESIGN.md 15).
A money game (Jacoby, centred cube) played from the start by gnubg's 0-ply choice; at a random turn (4 to 34) with contact, a
roll whose two best plays by 3-ply are within 0.03, neither side near a double and a pass (equity within 0.7) (so neither 4-ply nor 5-ply picks the decision). Those two
plays at 3, 4 and 5 plies (cubeful, with pruning), then rolled out: cubeful, variance reduction, 2-ply play and cube, to the
bearoff databases, the same seed for both plays. Seeds that give no such decision are passed over for the next of their own
sequence. One thread. Writes OUTDIR/SEED.json."""
import json, os, random, re, sys, tempfile, time
seed, outdir, trials = int(sys.argv[1]), os.path.abspath(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1296
if os.path.exists(f"{outdir}/{seed}.json"): sys.exit(0)
work = tempfile.mkdtemp(prefix=f"d{seed}-", dir=os.environ.get("YG_TMP")); log = os.open(work + "/log", os.O_WRONLY | os.O_CREAT, 0o600); real = os.dup(1); os.dup2(log, 1); os.dup2(log, 2)
def say(*x): os.write(real, (" ".join(map(str, x)) + "\n").encode())
import gnubg
cmd = gnubg.command; rng = random.Random(seed * 7919 + 13)
F = [(p, l, a, e, t) for p in (3, 4) for l, a, e, t in ((0, 0, 16, 0.32), (1, 0, 12, 0.16), (2, 0, 6, 0.08))] + [(4, 3, 2, 0, 0)]
for c in ["set automatic game off", "set automatic roll off", "set automatic move off", "set automatic bearoff off", "set jacoby on", "set beavers 0", "set player 0 human",
          "set player 1 human", "set confirm new off", "set threads 1", "set output digits 6", "set export moves number 1000", "set analysis luck off",
          *(f"set analysis movefilter {p} {l} {a} {e} {t:.3g}" for p, l, a, e, t in F),
          f"set rollout trials {trials}", "set rollout cubeful on", "set rollout varredn on", "set rollout quasirandom on", "set rollout chequerplay plies 2",
          "set rollout cubedecision plies 2", "set rollout limit enable off", "set rollout truncation enable off", "set rollout bearofftruncation exact on",
          "set rollout bearofftruncation onesided on", "set rollout seed 31415"]: cmd(c)
START = tuple([0] * 5 + [5, 0, 3] + [0] * 4 + [5] + [0] * 10 + [2, 0]); ci = gnubg.cubeinfo(1, -1, 1, 0, (0, 0), 0); ec0 = gnubg.evalcontext(0, 0, 1, 0, 0.0)
def apply(t, mv):
    opp, me = list(t[0]), list(t[1])
    for k in range(0, len(mv) - 1, 2):
        f, to = mv[k], mv[k + 1]
        if f <= 0: break
        me[f - 1] -= 1
        if to > 0:
            o = 23 - (to - 1)
            if opp[o] == 1: opp[o] = 0; opp[24] += 1
            me[to - 1] += 1
    return (tuple(opp), tuple(me))
ROW = re.compile(r"^\s*\*?\s+(\d+)\. (Cubeful (\d)-ply|Rollout)\s+(.+?)\s+Eq\.:\s+([-+][\d.]+)", re.M)
def export(name):
    f = f"{work}/{name}.txt"; cmd(f"export position text {f}"); return open(f).read()
def depth(p):
    cmd(f"set analysis chequerplay evaluation plies {p}"); cmd("set analysis cubedecision evaluation plies 0"); t = time.process_time(); cmd("analyse move")
    return [(m[3], int(m[2]), float(m[4])) for m in ((x[0], x[1], x[2], x[3], x[4]) for x in ROW.findall(export(f"p{p}"))) if m[2]], time.process_time() - t
while True:
    t = (START, START); turn = rng.randint(4, 34); ok = True
    for k in range(turn):
        d = (rng.randint(1, 6), rng.randint(1, 6))
        while k == 0 and d[0] == d[1]: d = (rng.randint(1, 6), rng.randint(1, 6))
        g = gnubg.find_best_moves(t, ci, ec0, d)
        if g and (len(g[0]["move"]) % 2 or 0 in g[0]["move"]): ok = False; break
        if g: t = apply(t, g[0]["move"])
        t = (t[1], t[0])
        if gnubg.classify(t) != 10: ok = False; break
    if not ok: continue
    d = (rng.randint(1, 6), rng.randint(1, 6)); g = gnubg.find_best_moves(t, ci, ec0, d)
    if len(g) < 3 or len(g[0]["move"]) % 2 or 0 in g[0]["move"]: continue
    cmd("new game"); cmd("set board " + gnubg.position_id(t)); cmd(f"set dice {d[0]} {d[1]}")
    if gnubg.board() != t: continue
    cmd("move " + gnubg.move_tuple_to_string(g[0]["move"], t)); cmd("previous")
    r3, s3 = depth(3); top = sorted([x for x in r3 if x[1] == 3], key=lambda x: -x[2])[:2]
    if len(top) < 2 or top[0][2] - top[1][2] > 0.03 or abs(top[0][2]) > 0.7: continue
    plays = [x[0] for x in top]; r4, s4 = depth(4); e4 = {m: e for m, p, e in r4 if p == 4}
    if not all(m in e4 for m in plays): continue
    r5, s5 = depth(5); e5 = {m: e for m, p, e in r5 if p == 5}
    if not all(m in e5 for m in plays): say(seed, "5-ply lacks a play", r5[:4]); continue
    idx = {m: i + 1 for i, (m, p, e) in enumerate(r5)}
    ts = time.process_time(); cmd(f"analyse rollout move {idx[plays[0]]} {idx[plays[1]]}"); sr = time.process_time() - ts; text = export("roll"); R = {}
    for m in plays:
        x = re.search(r"\d+\. Rollout\s+" + re.escape(m) + r"\s+Eq\.:\s+([-+][\d.]+)[^\n]*\n[^\n]*CF\s+([-+][\d.]+)\s*\n\s+\[[^\n]*CF\s+([\d.]+)\]", text)
        if x: R[m] = (float(x[2]), float(x[3]))
    if len(R) < 2: say(seed, "rollout not read", text[:3000]); sys.exit(1)
    json.dump(dict(seed=seed, position=gnubg.position_id(t), dice=d, turn=turn, plays=plays, e3=[x[2] for x in top], e4=[e4[m] for m in plays], e5=[e5[m] for m in plays],
                   roll=[R[m][0] for m in plays], se=[R[m][1] for m in plays], trials=trials, cpu=dict(p3=s3, p4=s4, p5=s5, roll=sr)), open(f"{outdir}/{seed}.json", "w"))
    say(open(f"{outdir}/{seed}.json").read()); os._exit(0)
