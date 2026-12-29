"""Other readings after whole sorts: share of the shift that remains with weights.

python other_readings_analysis.py FOLDER OUT.json      (FOLDER holds the results of other_readings.py)"""
import json
import sys
from pathlib import Path

import numpy as np
from planned_sorts_analysis import GROUPS, group
from scipy import stats

Z = 1.959963984540054


def upper(x):
    x = np.asarray(x, float)
    n = len(x)
    return dict(
        n=n,
        mean=float(x.mean()),
        median=float(np.median(x)),
        upper=float(x.mean() + stats.t.ppf(0.95, n - 1) * x.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
        largest=float(x.max()),
    )


def main(folder, out):
    rows = [r for f in sorted(Path(folder).glob("*_[0-9]*.json")) for r in json.loads(f.read_text())]
    per = []
    for key in sorted({(r["name"], r["reading"], r["k"]) for r in rows}):
        g = [r for r in rows if (r["name"], r["reading"], r["k"]) == key]
        c = {a: sum(r["methods"][a]["c"] for r in g) for a in ("none", "weights", "uniform")}
        J = {a: np.array([[x for x in r["methods"][a]["Cj"]] for r in g]) for a in c}
        R = J["none"].shape[1]
        se = lambda v: float(np.sqrt(sum((R - 1) / R * ((q - q.mean()) ** 2).sum() for q in v)))
        share = c["weights"] / c["none"]
        d = J["weights"] - share * J["none"]
        base = c["none"] - c["uniform"]
        per.append(
            dict(
                name=key[0],
                group=group(key[0]),
                reading=key[1],
                k=key[2],
                designs=len(g),
                none=c["none"],
                counts=bool(c["none"] - Z * se(J["none"]) > 0),
                share=share,
                share_se=se(d) / c["none"],
                uniform=c["uniform"] / c["none"],
                residual=(c["weights"] - c["uniform"]) / base if base > 0 else None,
                guard=bool(c["uniform"] <= 0.25 * c["none"]),
                noise={a: float(np.mean([r["methods"][a]["n"] for r in g])) for a in c},
                relative=float(np.mean([r["methods"]["none"]["c"] for r in g]) / np.mean([r["size"] for r in g])),
            )
        )
    S = {}
    for q in ("fate", "entropy", "steps", "composition", "expression", "pseudotime"):
        for k in (15, 60):
            v = [p for p in per if p["reading"] == q and p["k"] == k and p["counts"]]
            S[f"{q} {k}"] = dict(
                share=upper([p["share"] for p in v]),
                uniform=upper([p["uniform"] for p in v]),
                residual=upper([p["residual"] for p in v if p["guard"]]) if sum(p["guard"] for p in v) > 1 else None,
                less=int(sum(p["share"] < 1 for p in v)),
            )
            for g in GROUPS.values():
                w = [p["share"] for p in v if p["group"] == g]
                S[f"{q} {k} {g}"] = upper(w) if len(w) > 1 else None
    Path(out).write_text(json.dumps(dict(summary=S, per=per)))


if __name__ == "__main__":
    main(*sys.argv[1:3])
