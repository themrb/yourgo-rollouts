"""sum.py : the depth question answered from results/2026-12-10-depth: gpu.jsonl (cubeless, many) and N.json (gnubg, cubeful, few).
d = first play's equity less the second's. Error of a depth: d at that depth less the rollout's d. Cost: the rolled-out equity given up by the play the depth prefers."""
import glob, json, math, os, random
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/results/2026-12-10-depth/"
def boot(x, n=4000):
    r = random.Random(1); m = sorted(sum(r.choice(x) for _ in x) / len(x) for _ in range(n)); return m[int(.025 * n)], m[int(.975 * n)]
for name, rows in (("cubeless, GPU", [json.loads(l) for l in open(R + "gpu.jsonl")]), ("cubeful, gnubg", [json.load(open(f)) for f in sorted(glob.glob(R + "[0-9]*.json"))])):
    if not rows: continue
    D = [{k: r[k][0] - r[k][1] for k in ("e3", "e4", "e5", "roll")} for r in rows]; n = len(D); se2 = [r["se"][0] ** 2 + r["se"][1] ** 2 for r in rows]
    print(f"{name}: {n} decisions; rollout se of the difference (if independent): mean {sum(math.sqrt(x) for x in se2)/n:.4f}")
    for k in ("e3", "e4", "e5"):
        e = [d[k] - d["roll"] for d in D]; c = [max(0.0, -d["roll"] if d[k] >= 0 else d["roll"]) for d in D]
        print(f"  {k[1]}-ply: mean abs error {sum(map(abs, e))/n:.4f}, rms {math.sqrt(sum(x*x for x in e)/n):.4f}, mean error {sum(e)/n:+.4f}; prefers the rollout's worse play {sum(x > 0 for x in c)}; cost a decision {sum(c)/n:.5f}")
    x = [abs(d["e4"] - d["roll"]) - abs(d["e5"] - d["roll"]) for d in D]; y = [(d["e4"] - d["roll"]) ** 2 - (d["e5"] - d["roll"]) ** 2 for d in D]
    c = [max(0.0, -d["roll"] if d["e4"] >= 0 else d["roll"]) - max(0.0, -d["roll"] if d["e5"] >= 0 else d["roll"]) for d in D]; fl = [(i, d) for i, d in enumerate(D) if (d["e4"] >= 0) != (d["e5"] >= 0)]
    print(f"  5-ply nearer than 4-ply in {sum(v > 0 for v in x)} of {n}; abs error less by {sum(x)/n:.5f} (95% {boot(x)[0]:+.5f} to {boot(x)[1]:+.5f}); squared error less by {sum(y)/n:.7f} (95% {boot(y)[0]:+.7f} to {boot(y)[1]:+.7f})")
    print(f"  4 and 5 prefer different plays in {len(fl)}; rollout sides with 5-ply in {sum((d['e5'] >= 0) == (d['roll'] >= 0) for _, d in fl)}; beyond 2 se: 5-ply {sum((d['e5'] >= 0) == (d['roll'] >= 0) and abs(d['roll']) > 2*math.sqrt(se2[i]) for i, d in fl)}, 4-ply {sum((d['e5'] >= 0) != (d['roll'] >= 0) and abs(d['roll']) > 2*math.sqrt(se2[i]) for i, d in fl)}; cost saved by 5-ply {sum(c)/n:.5f} a decision (95% {boot(c)[0]:+.5f} to {boot(c)[1]:+.5f})")
    print(f"  mean abs change 4 to 5: {sum(abs(d['e4']-d['e5']) for d in D)/n:.4f}; 3 to 4: {sum(abs(d['e3']-d['e4']) for d in D)/n:.4f}")
    if n > 100:
        x = [abs(d["e3"] - d["roll"]) - abs(d["e4"] - d["roll"]) for d in D]; print(f"  for scale, 4-ply over 3-ply: abs error less by {sum(x)/n:.5f} (95% {boot(x)[0]:+.5f} to {boot(x)[1]:+.5f}); average of 4 and 5: mean abs error {sum(abs((d['e4']+d['e5'])/2-d['roll']) for d in D)/n:.4f}")
