"""sum_looks.py looks.jsonl : the looks of tools/count_search.py added up: totals, means, batch sizes by depth, and what a
5-ply evaluation would add (each kind of work at the deepest level times the growth from the level before it)."""
import json, sys, collections
L = [json.loads(x) for x in open(sys.argv[1])]; n = len(L); S = collections.Counter()
for d in L:
    for k, v in d.items():
        if isinstance(v, int): S[k] += v
cls = [sum(d["evals_by_class"][c] for d in L) for c in range(11)]; tot = sum(cls)
print(n, "looks"); 
for k in S: print(f"  {k:18s} total {S[k]:>12,d}  mean {S[k]/n:>12,.0f}")
print("  classes:", {c: f"{v/tot:.2%}" for c, v in enumerate(cls) if v})
ask0 = S["cubeful0_hits"] + S["cubeful0_miss"]
print(f"  0-ply answers asked {ask0:,}; from the cache {1 - S['evals']/ask0:.1%}; worked out {S['evals']:,}, different {S['evals_distinct']:,} ({1-S['evals_distinct']/S['evals']:.1%} repeats)")
print(f"  pruning asked {S['prune']+S['prune_cache_hits']:,}; from the cache {S['prune_cache_hits']/(S['prune']+S['prune_cache_hits']):.1%}; worked out, repeats {1-S['prune_distinct']/S['prune']:.1%}")
T = collections.defaultdict(lambda: collections.defaultdict(list))
for d in L:
    for t in d["table"]:
        if t["plies"]:
            for k in ("nodes", "nodes_distinct", "rolls", "plays", "prune", "evals", "evals_distinct"): T[(t["stage"], t["plies"])][k].append(t[k])
print("stage depth looks | mean nodes, distinct | rolls | plays | prune | evals worked out (min median max)")
for k in sorted(T, key=lambda k: (k[0], -k[1])):
    v = T[k]; m = lambda x: sum(v[x]) / len(v[x]); e = sorted(v["evals"])
    print(f"{k[0]:3d} {k[0] % 16 - k[1]:2d} {len(e):3d} | {m('nodes'):9.0f} {m('nodes_distinct'):9.0f} | {m('rolls'):9.0f} | {m('plays'):10.0f} | {m('prune'):10.0f} | {e[0]} {e[len(e)//2]} {e[-1]} mean {m('evals'):.0f} distinct {m('evals_distinct'):.0f}")
for st in (4, 20):
    for x in ("nodes_distinct", "plays", "prune", "evals", "evals_distinct"):
        a = sum(T[(st, 2)][x]); b = sum(T[(st, 1)][x]); print(st, x, "growth deepest / one before:", round(b / a, 1))
big = sorted(d["evals"] for d in L); print("evals a look:", big)
for s in (0, 1, 2, 3, 4, 20): print("asked stage", s, [d["asked"].get(str(s), 0) for d in L])
