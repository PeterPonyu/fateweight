"""Planned sorts: errors of the fates of rare populations and of all fates, against the same number of unsorted cells.

python planned_sorts_analysis.py FOLDER OUT.json      (FOLDER holds the results of planned_sorts.py)"""
import json
import sys
from pathlib import Path

import numpy as np
from main_study_analysis import FAMILIES
from scipy import stats

ARMS, LISTS, RARE = ("unsorted", "even_none", "even_graph", "even_all", "root_all"), (15, 60), 0.05
GROUPS = dict(A="atlas", F="lineage", new="cellxgene")


def group(name):
    """Source of a dataset, as in the article."""
    return GROUPS[next((g for g, names in FAMILIES.items() if name in names), "new")]


def interval(x):
    """Geometric mean of ratios over datasets with a 95% t interval, from their logarithms."""
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return dict(
        n=n, ratio=float(np.exp(m)), low=float(np.exp(m - h)), high=float(np.exp(m + h)), below=int((x < 0).sum())
    )


def read(folder):
    """One row per dataset, number of cells, method and list length: errors for all and for rare fates, and the share of the leading cells found."""
    rows = []
    for f in sorted(Path(folder).glob("*_*.npz")):
        name, B = f.stem.rsplit("_", 1)
        B = int(B)
        if B == 0:
            continue
        z, ref = np.load(f), np.load(Path(folder) / (name + "_0.npz"))
        ids, n = z["ids"], z["n"]
        E = int(z["n_ends"])
        size = np.array([n[ids == e][0] if (ids == e).any() else 0 for e in range(E)]) / n.sum()
        ends = np.array([n[ids == e][0] if (ids == e).any() else 0 for e in range(E)], float)
        rare = (size > 0) & (size < RARE)
        rare = rare if rare.any() else size == size[size > 0].min()
        draws = sorted({int(k.rsplit("_", 1)[1]) for k in z.files if k.startswith("unsorted_15_")})
        for k in LISTS:
            full = ref[f"full_{k}"].astype(float)
            known = np.isfinite(full).all(1)
            top = {
                e: np.argsort(-full[known, e], kind="stable")[: max(1, int(round(0.1 * known.sum())))]
                for e in np.flatnonzero(rare)
            }
            expect = B * n / n.sum()
            times = {
                a: float(np.mean([z["cells_" + a][ids == e][0] / expect[ids == e][0] for e in np.flatnonzero(rare)]))
                for a in ("even", "root")
            }
            held = {
                a: float(np.mean([z["cells_" + a][ids == e][0] for e in np.flatnonzero(rare)]))
                for a in ("even", "root")
            }
            held["unsorted"] = float(np.mean([expect[ids == e][0] for e in np.flatnonzero(rare)]))
            times["unsorted"] = 1.0
            for arm in ARMS:
                sq, found, none, empty = [], [], [], []
                plan = arm.split("_")[0]
                for r in draws:
                    p = z[f"{arm}_{k}_{r}"].astype(float)[known]
                    bad = ~np.isfinite(p).all(1)
                    none.append(bad.mean())
                    empty.append(bad.all())
                    # a cell without an answer gets the average of the sample; a sample without any answer, the shares of the terminal populations
                    p[bad] = ends / ends.sum() if bad.all() else p[~bad].mean(0)
                    sq.append(((p - full[known]) ** 2).mean(0))
                    found.append(
                        np.mean(
                            [
                                len(np.intersect1d(np.argsort(-p[:, e], kind="stable")[: len(t)], t)) / len(t)
                                for e, t in top.items()
                            ]
                        )
                    )
                sq = np.array(sq)
                rows.append(
                    dict(
                        name=name,
                        group=group(name),
                        budget=B,
                        k=k,
                        arm=arm,
                        cells=int(n.sum()),
                        rare_fates=int(rare.sum()),
                        rare_share=float(size[rare].sum()),
                        all=float(np.sqrt(sq.sum(1).mean())),
                        rare=float(np.sqrt(sq[:, rare].sum(1).mean())),
                        found=float(np.mean(found)),
                        none=float(np.mean(none)),
                        empty=int(sum(empty)),
                        draws=len(draws),
                        more=times[plan],
                        held=held[plan],
                    )
                )
    return rows


def main(folder, out):
    rows = read(folder)
    T = {(r["name"], r["budget"], r["k"], r["arm"]): r for r in rows}
    names = sorted({r["name"] for r in rows})
    budgets = sorted({r["budget"] for r in rows})
    S = dict(datasets=len(names), more={}, ratio={}, by_budget={}, by_group={}, saved={}, found={}, none={})
    for k in LISTS:
        for a, b in (
            ("even_all", "unsorted"),
            ("even_graph", "unsorted"),
            ("root_all", "unsorted"),
            ("even_none", "unsorted"),
            ("even_all", "even_none"),
            ("root_all", "even_all"),
            ("even_graph", "even_all"),
        ):
            for what in ("rare", "all"):
                per = {
                    c: np.mean(
                        [np.log(T[c, B, k, a][what] / T[c, B, k, b][what]) for B in budgets if (c, B, k, a) in T]
                    )
                    for c in names
                }
                S["ratio"][f"{what} {a}/{b} {k}"] = interval(list(per.values()))
                for g in GROUPS.values():
                    v = [x for c, x in per.items() if group(c) == g]
                    S["by_group"][f"{what} {a}/{b} {k} {g}"] = interval(v)
                for B in budgets:
                    v = [np.log(T[c, B, k, a][what] / T[c, B, k, b][what]) for c in names if (c, B, k, a) in T]
                    S["by_budget"][f"{what} {a}/{b} {k} {B}"] = interval(v)
        gain = []       # unsorted cells that give the same error for rare fates as the sort with weights, over the cells of the sort
        for c in names:
            have = [B for B in budgets if (c, B, k, "unsorted") in T]
            x, y = np.log(have), np.log([T[c, B, k, "unsorted"]["rare"] for B in have])
            if len(have) < 2:
                continue
            slope = np.polyfit(x, y, 1)[0]
            one = []
            two = []
            for B in have:
                for a, o in (("even_all", one), ("root_all", two)):
                    o.append((np.log(T[c, B, k, a]["rare"]) - np.log(T[c, B, k, "unsorted"]["rare"])) / slope)
            gain.append(
                dict(name=c, saved=float(np.exp(np.mean(one))), root=float(np.exp(np.mean(two))), slope=float(slope))
            )
        S["saved"][k] = dict(
            per=gain,
            n=len(gain),
            slope=float(np.median([g["slope"] for g in gain])),
            **{
                a: dict(median=float(np.median([g[a] for g in gain])), more_than_one=int(sum(g[a] > 1 for g in gain)))
                for a in ("saved", "root")
            },
        )
        for arm in ARMS:
            for B in budgets:
                v = [T[c, B, k, arm] for c in names if (c, B, k, arm) in T]
                S["found"][f"{arm} {k} {B}"] = float(np.mean([q["found"] for q in v]))
                S["none"][f"{arm} {k} {B}"] = float(np.mean([q["none"] for q in v]))
    for a in ("even", "root"):
        for B in budgets:
            v = [T[c, B, 15, a + "_all"] for c in names if (c, B, 15, a + "_all") in T]
            S["more"][f"{a} {B}"] = dict(
                n=len(v),
                times=float(np.exp(np.mean(np.log([q["more"] for q in v])))),
                held=float(np.median([q["held"] for q in v])),
                unsorted=float(np.median([T[q["name"], B, 15, "unsorted"]["held"] for q in v])),
            )
    Path(out).write_text(json.dumps(dict(summary=S, rows=rows)))


if __name__ == "__main__":
    main(*sys.argv[1:3])
