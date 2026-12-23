"""Which thinned populations and sort designs can be read, and the samples without an answer."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

KEYS = dict(main=('pop', 'f'), placement=('pop', 'f'), progenitors=('defn', 'regime', 'f', 'end'), sorts=('design',))
GROUP = dict(main=('f',), placement=('f',), progenitors=('defn', 'regime', 'f'), sorts=())


def paths(a, r):
    n = r['task'] + '.npz'
    if a.kind == 'placement':
        return [a.out / 'draws' / r['cohort'] / n, a.out / 'placement' / r['cohort'] / n]
    if a.kind in ('main', 'progenitors'):
        return [a.out / 'draws' / r['cohort'] / n]
    return [a.out / ('k%d' % a.k) / 'draws' / r['cohort'] / n]


def load(p, need):
    with np.load(p, allow_pickle=False) as z:
        n = json.loads(str(z['meta'])).get('n_nan', {})
        bad = {h for h in z.files if h != 'meta' and (n.get(h, 1) if isinstance(n, dict) else 1)}
        return {h: np.isfinite(z[h]).all(axis=1) for h in bad}, [h for h in z.files if h != 'meta']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', choices=tuple(KEYS), required=True)
    ap.add_argument('--k', type=int, required=True)
    for x in ('out', 'tasks', 'tasks-out', 'json'):
        ap.add_argument('--' + x, type=Path, required=True)
    ap.add_argument('--full', type=Path, nargs='+', required=True)
    ap.add_argument('--codes', required=True)
    ap.add_argument('--fractions')
    a = ap.parse_args()
    ln = a.tasks.read_text().splitlines()
    head = ln[0].split('\t')
    rows = [(x, dict(zip(head, x.split('\t')))) for x in ln[1:]]
    codes = a.codes.split(',')
    fr = [float(x) for x in a.fractions.split(',')] if a.fractions else None
    units = defaultdict(list)
    for x, r in rows:
        if r['cohort'] in codes and (fr is None or float(r['f']) in fr):
            units[(r['cohort'],) + tuple(r[k] for k in KEYS[a.kind])].append((x, r))
    full, share, none, some, total, missing = {}, {}, defaultdict(Counter), defaultdict(Counter), Counter(), []
    for u, rs in units.items():
        c = u[0]
        if c not in full:
            p = next((d / (c + '.npz') for d in a.full if (d / (c + '.npz')).exists()), None)
            with np.load(p, allow_pickle=False) as z:
                full[c] = np.isfinite(z['H_full']).all(axis=1)
        ok = full[c].copy()
        for x, r in rs:
            for i, p in enumerate(paths(a, r)):
                if not p.exists():
                    missing.append(str(p.name))
                    continue
                bad, arms = load(p, len(ok))
                for h in arms:
                    if i == 0 or h not in ('H_none', 'H_PLW'):
                        total[(c, h)] += 1
                for h, m in bad.items():
                    ok &= m
                    if not m.all():
                        some[c][h] += 1
                    if 2 * int(m.sum()) < len(m):
                        none[c][h] += 1
        share[u] = float(ok.mean())
    good = {u: s >= 0.5 for u, s in share.items()}
    grp = defaultdict(list)
    for u in units:
        r = units[u][0][1]
        grp[(u[0],) + tuple(r[k] for k in GROUP[a.kind])].append(u)
    lost = [g for g, us in grp.items() if 2 * sum(good[u] for u in us) < len(us)]
    keep = {u for g, us in grp.items() if g not in lost for u in us if good[u]}
    a.tasks_out.write_text('\n'.join([ln[0]] + [x for u in units if u in keep for x, _ in units[u]]) + '\n')
    res = dict(rule='readable', kind=a.kind, k=a.k, units=len(units), readable=sum(good.values()), n_missing=len(missing), missing=missing[:10],
               unreadable_units=['|'.join(u) for u in units if not good[u]], cohorts_without_enough_units=['|'.join(g) for g in lost],
               samples_without_answer={c: dict(v) for c, v in none.items()}, samples_with_any_unread_cell={c: dict(v) for c, v in some.items()},
               samples={'%s|%s' % k: v for k, v in total.items()}, lowest_share=min(share.values()) if share else None)
    a.json.write_text(json.dumps(res, indent=1) + '\n')
    print('%s k %d: %d of %d units readable, %d files missing; samples without an answer: %s' % (a.kind, a.k, sum(good.values()), len(units), len(missing), json.dumps(res['samples_without_answer'])))


if __name__ == '__main__':
    main()
