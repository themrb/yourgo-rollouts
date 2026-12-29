"""count_search.py LOG [...] : what one n-ply look asked for, from an instrumented engine's log (tools/instrument_gnubg.py).
Prints one JSON object a log: totals, and a table by (stage, depth): the positions whose rolls were played, how many are
different positions, the plays generated, the pruning and 0-ply answers worked out and how many different."""
import json, sys
import numpy as np
D = np.dtype([("kind", "u1"), ("stage", "u1"), ("plies", "u1"), ("cls", "u1"), ("n", "<u4"), ("h", "<u8")])
for path in sys.argv[1:]:
    r = np.fromfile(path, D); k = np.bincount(r["kind"], minlength=11); out = {"log": path.split("/")[-1], "kinds": k.tolist()}
    e = r[r["kind"] == 3]; p = r[r["kind"] == 4]; g = r[r["kind"] == 2]; n = r[r["kind"] == 1]
    out["evals"] = len(e); out["evals_distinct"] = len(np.unique(e["h"])); out["evals_by_class"] = np.bincount(e["cls"], minlength=11).tolist()
    out["prune"] = len(p); out["prune_distinct"] = len(np.unique(p["h"])); out["prune_cache_hits"] = int(k[7])
    out["rolls"] = len(g); out["plays"] = int(g["n"].sum()); out["nodes"] = len(n)
    out["cubeful_asked"] = int(k[5] + k[6]); out["cubeful_hits"] = int(k[5]); c6 = r[r["kind"] == 6]; c5 = r[r["kind"] == 5]
    out["cubeful0_hits"] = int((c5["cls"] == 0).sum()); out["cubeful0_miss"] = int((c6["cls"] == 0).sum())
    out["cubefuln_hits"] = int((c5["cls"] > 0).sum()); out["cubefuln_miss"] = int((c6["cls"] > 0).sum()); out["plain0_hits"] = int(k[8])
    asked = r[r["kind"] == 9]; out["asked"] = {int(s): int((asked["stage"] == s).sum()) for s in np.unique(asked["stage"])}
    t = []
    for s in np.unique(r["stage"]):
        rs = r[r["stage"] == s]
        for pl in sorted(np.unique(rs["plies"]))[::-1]:
            x = rs[rs["plies"] == pl]; nd = x[x["kind"] == 1]; gg = x[x["kind"] == 2]; ee = x[x["kind"] == 3]; pp = x[x["kind"] == 4]
            t.append(dict(stage=int(s), plies=int(pl), nodes=len(nd), nodes_distinct=len(np.unique(nd["h"])), rolls=len(gg), plays=int(gg["n"].sum()),
                          prune=len(pp), evals=len(ee), evals_distinct=len(np.unique(ee["h"]))))
    out["table"] = t; print(json.dumps(out), flush=True)
