"""Residual shift, noise cost, neighbours found, and the total error against that of the exact search."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cellrank_kernel as KERNEL  # noqa: E402
import whole_sorts_analysis as SORTS_A  # noqa: E402  (sets the methods, which are replaced below)

MAIN_A = SORTS_A.MAIN_A
STORED = dict(one=dict(twin='H_twin', none='H_ga', PLW='H_gaw'), sort=dict(twin='H_twin', none='H_none', LW='H_LW', PLW='H_PLW'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, choices=(15, 60), required=True)
    ap.add_argument('--kind', choices=('one', 'sort'), required=True)
    ap.add_argument('--fractions', default='0.2')
    for x in ('out', 'tasks', 'json', 'md', 'exact'):
        ap.add_argument('--' + x, type=Path, required=True)
    ap.add_argument('--exact-full', type=Path, nargs='+', required=True)
    ap.add_argument('--codes', required=True)
    ap.add_argument('--family', required=True)
    a = ap.parse_args()
    arms, st = ('LW', 'PLW'), STORED[a.kind]
    codes = tuple(a.codes.split(','))
    by, missing, unread, checked, off = defaultdict(list), [], [], 0, 0.0
    for r in KERNEL.rows(a):
        if r['cohort'] in codes:
            by[(r['cohort'], r['design'] if a.kind == 'sort' else (r['pop'], r['f']))].append(r)
    root = a.out / ('k%d' % a.k)
    per, exact, cross, units = defaultdict(dict), defaultdict(dict), defaultdict(dict), defaultdict(int)
    nan, recall, gaps = defaultdict(int), defaultdict(list), defaultdict(int)
    for (c, g), rs in sorted(by.items()):
        units[c] += 1
        rs = sorted(rs, key=lambda r: r['draw'])
        ps = [root / a.kind / c / (r['task'] + '.npz') for r in rs]
        qs = [a.exact / c / (r['task'] + '.npz') for r in rs]
        fx = next((d / (c + '.npz') for d in a.exact_full if (d / (c + '.npz')).exists()), a.exact_full[0] / (c + '.npz'))
        lost = [str(p) for p in ps + qs + [root / 'full' / (c + '.npz'), fx] if not p.exists()]
        if lost:
            missing += lost
            continue
        fz = MAIN_A.load_npz(root / 'full' / (c + '.npz'))
        full, fulx = fz['H_full'], MAIN_A.load_npz(fx)['H_full']
        if not recall[c]:
            recall[c].append(fz['meta']['search'][0]['recall'])
        da, dx = [], []
        for p, q in zip(ps, qs):
            z, y = MAIN_A.load_npz(p), MAIN_A.load_npz(q)
            m = z['meta']
            recall[c] += [s['recall'] for s in m['search'] if 'recall' in s]
            gaps[c] += sum(s['gaps'] for s in m['search'])
            for x in ('none', 'PLW'):
                if 'H_exact_' + x in z:
                    u, v = z['H_exact_' + x], y[st[x]]
                    w = np.isfinite(u) & np.isfinite(v)
                    assert (np.isfinite(u) == np.isfinite(v)).all()
                    if w.any():                             # a sample without any answer has nothing to compare
                        off, checked = max(off, float(np.abs(u[w] - v[w]).max())), checked + 1
            da.append(dict(meta=z['meta'], **{'H_' + x: z['H_' + x].astype(np.float64) for x in ('twin', 'none') + arms}))
            dx.append(dict(meta=z['meta'], **{'H_' + x: y[k].astype(np.float64) for x, k in st.items()}))
            for x in ('twin', 'none') + arms:
                nan[x] += int(np.isnan(z['H_' + x]).any(axis=1).all())
        MAIN_A.ARMS = (('twin', 'H_twin'), ('GA', 'H_none')) + tuple((x, 'H_' + x) for x in arms)
        t, ok = MAIN_A.group_terms(full, da)
        cr, _ = MAIN_A.group_terms(fulx, da)                        # approximate samples against the exact search's full answer
        MAIN_A.ARMS = (('twin', 'H_twin'), ('GA', 'H_none')) + tuple((x, 'H_' + x) for x in st if x in arms)
        tx, okx = MAIN_A.group_terms(fulx, dx)
        if ok.sum() * 2 < len(ok) or okx.sum() * 2 < len(okx):
            unread.append('%s %s' % (c, g))
            continue
        per[c][g], exact[c][g], cross[c][g] = (dict(terms=v, ok=int(o.sum())) for v, o in ((t, ok), (tx, okx), (cr, ok)))
    per = {c: v for c, v in per.items() if len(v) * 2 >= units[c]}

    def read(p, names):
        MAIN_A.ARMS = (('twin', 'H_twin'), ('GA', 'H_none')) + tuple((x, 'H_' + x) for x in names)
        rows = {x: {c: MAIN_A.cohort_reading(sorted(p[c]), p[c], x) for c in per} for x in names}
        return rows, {x: MAIN_A.family_reading(rows[x], codes) for x in names}
    rows, fam = read(per, arms)
    rowx, famx = read(exact, [x for x in st if x in arms])

    def ratio(p, x, q, y):
        """Geometric mean over cohorts of error(p, x) / error(q, y), with a 95% t interval on the logarithm."""
        from scipy.stats import t
        v = np.log([SORTS_A.error(p, c, x) / SORTS_A.error(q, c, y) for c in codes if c in per])
        h = float(t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
        return dict(k=len(v), ratio=float(np.exp(v.mean())), ci95=[float(np.exp(v.mean() - h)), float(np.exp(v.mean() + h))])
    R = {'PLW / none': ratio(per, 'PLW', per, 'GA'), 'LW / PLW': ratio(per, 'LW', per, 'PLW'),
         'PLW, approximate / exact': ratio(per, 'PLW', exact, 'PLW'), 'none, approximate / exact': ratio(per, 'GA', exact, 'GA'),
         'twin, approximate / exact': ratio(per, 'twin', exact, 'twin'), 'PLW against the exact full answer, approximate / exact': ratio(cross, 'PLW', exact, 'PLW')}
    count = fam['PLW']['counting']
    res = dict(study='approximate_search', family=a.family, kind=a.kind, k=a.k, n_missing=len(missing), missing=missing[:20], unread=unread, cohorts=list(codes),
               samples_without_an_answer=dict(nan), check=dict(comparisons=checked, largest_difference=off), arms=fam, arms_exact=famx, error_ratio=R,
               recall={c: dict(smallest=min(v), median=float(np.median(v))) for c, v in recall.items() if v}, rows_completed_exactly=dict(gaps),
               errors={c: dict(approximate={x: SORTS_A.error(per, c, x) for x in ('twin', 'GA') + arms}, exact={x: SORTS_A.error(exact, c, x) for x in ['twin', 'GA'] + list(famx)}) for c in per},
               per_cohort={c: dict(guard=rows['PLW'][c]['guard'], **{x: dict(e_S=rows[x][c]['e_S'], q=rows[x][c]['q']) for x in arms},
                                   exact={x: dict(e_S=rowx[x][c]['e_S'], q=rowx[x][c]['q']) for x in famx}) for c in per})
    a.json.write_text(json.dumps(res, indent=1, default=float) + '\n')
    f = MAIN_A.fmt
    L = ['# Approximate search, group %s, %s, %d-cell lists' % (a.family, {'one': 'one population thinned (f = %s)' % a.fractions, 'sort': 'whole sorts'}[a.kind], a.k), '',
         'Missing files: %d. Units not read: %d. Counting: %d of %d cohorts. Check: %d comparisons, largest difference %.1e.' % (len(missing), len(unread), len(count), len(codes), checked, off), '',
         '| Search | Arm | Mean e_S | Upper | S | Mean q | Upper | P |', '|---|---|---|---|---|---|---|---|']
    for n, F in (('approximate', fam), ('exact', famx)):
        for x in F:
            s, p = F[x].get('S', {}), F[x].get('P', {})
            L.append('| %s | %s | %s | %s | %s | %s | %s | %s |' % (n, x, f(s.get('mean'), 3), f(s.get('upper'), 3), s.get('outcome'), f(p.get('mean'), 3), f(p.get('upper'), 3), p.get('outcome')))
    L += ['', '| Cohort | Guard | Smallest recall | e_S PLW, approximate | e_S PLW, exact | Error PLW, approximate / exact |', '|---|---|---|---|---|---|']
    for c in per:
        L.append('| %s | %s | %.4f | %s | %s | %.3f |' % (c, 'holds' if rows['PLW'][c]['guard']['holds'] else 'fails', min(recall[c]), f(rows['PLW'][c]['e_S']['value'], 3),
                 f(rowx['PLW'][c]['e_S']['value'], 3), SORTS_A.error(per, c, 'PLW') / SORTS_A.error(exact, c, 'PLW')))
    L += ['', '| Error C + N, geometric mean over cohorts | Ratio | 95% |', '|---|---|---|']
    L += ['| %s | %.3f | %.3f to %.3f |' % (x, v['ratio'], v['ci95'][0], v['ci95'][1]) for x, v in R.items()]
    a.md.write_text('\n'.join(L) + '\n')
    print('family %s %s k %d: missing %d, unread %d, counting %d of %d, check %.1e over %d, recall at least %.4f'
          % (a.family, a.kind, a.k, len(missing), len(unread), len(count), len(codes), off, checked, min((min(v) for v in recall.values() if v), default=float('nan'))))


if __name__ == '__main__':
    main()
