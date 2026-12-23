"""Residual shift, noise cost, total error, neighbours found and running time on the organogenesis atlas."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import whole_sorts as SORTS  # noqa: E402
import whole_sorts_analysis as SORTS_A  # noqa: E402  (sets the methods, which are replaced below)

MAIN_A, ARMS = SORTS_A.MAIN_A, ('LW', 'PLW')
MAIN_A.ARMS = (('twin', 'H_twin'), ('GA', 'H_none')) + tuple((x, 'H_' + x) for x in ARMS)


def tv(a, b):
    w = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    return float(0.5 * np.abs(a[w] - b[w]).sum(1).mean())


def ratio(per, x, y):
    """Geometric mean over units of error(x) / error(y), with a 95% t interval on the logarithm."""
    from scipy.stats import t
    v = np.log([SORTS_A.error({'u': {g: p}}, 'u', x) / SORTS_A.error({'u': {g: p}}, 'u', y) for g, p in per.items()])
    h = float(t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return dict(k=len(v), ratio=float(np.exp(v.mean())), ci95=[float(np.exp(v.mean() - h)), float(np.exp(v.mean() + h))])


def main():
    ap = argparse.ArgumentParser()
    for x in ('out', 'one', 'sort', 'json', 'md'):
        ap.add_argument('--' + x, type=Path, required=True)
    ap.add_argument('--draws', type=int, default=4)
    a = ap.parse_args()
    fz = MAIN_A.load_npz(a.out / 'full.npz')
    res, L = dict(study='organogenesis', draws=a.draws, full=dict(notes=fz['meta']['notes'], seconds=fz['meta']['seconds'], peak_gb=fz['meta']['peak_gb'],
                  tv_approximate_exact={k: tv(fz['H_full_k%d' % k], fz['H_full_exact_k%d' % k]) for k in (15, 60)}), readings={}), []
    for kind, tasks in (('one', a.one), ('sort', a.sort)):
        by = defaultdict(list)
        for r in (SORTS if kind == 'sort' else MAIN_A).read_tasks(tasks):
            if int(r['draw']) < a.draws:
                by[r['design'] if kind == 'sort' else r['pop']].append(r)
        parts, missing = {}, []
        for g, rs in sorted(by.items()):
            ps = [[a.out / kind / p / (r['task'] + '.npz') for p in ('twin', 'kept', 'weighted')] for r in sorted(rs, key=lambda r: int(r['draw']))]
            lost = [str(p) for q in ps for p in q if not p.exists()]
            missing += lost
            if not lost:
                parts[g] = [[MAIN_A.load_npz(p) for p in q] for q in ps]
        recall, exact, seconds, peak = defaultdict(list), defaultdict(list), defaultdict(list), []
        for g, ds in parts.items():
            for d in ds:
                for p, z in zip(('twin', 'kept', 'weighted'), d):
                    peak.append(z['meta']['peak_gb'])
                    for n in z['meta']['notes']:
                        if n['step'] == 'recall':
                            recall[n['k']].append(n['recall'])
                        for x in ('seconds', 'seconds_system', 'seconds_solve'):
                            if x in n:
                                seconds['%s%s%s' % (n['step'], ' k%d' % n['k'] if 'k' in n else '', '' if x == 'seconds' else ' ' + x[8:])].append(n[x])
        for k in (15, 60):
            full, per, unread, nan = fz['H_full_k%d' % k].astype(np.float64), {}, [], defaultdict(int)
            for g, ds in parts.items():
                draws = [dict(meta=d[0]['meta'], **{'H_' + x: z['H_%s_k%d' % (x, k)].astype(np.float64)
                                                   for z, xs in zip(d, (('twin',), ('none', 'LW'), ('PLW',))) for x in xs}) for d in ds]
                t, ok = MAIN_A.group_terms(full, draws)
                for q in draws:
                    for x in ('twin', 'none') + ARMS:
                        nan[x] += int(np.isnan(q['H_' + x]).any(axis=1).sum())
                if ok.sum() * 2 < len(ok):
                    unread.append(str(g))
                    continue
                per[g] = dict(terms=t, ok=int(ok.sum()))
                e = ds[0]
                exact[k].append(dict(unit=int(g), none=tv(e[1]['H_none_k%d' % k], e[1]['H_none_exact_k%d' % k]), PLW=tv(e[2]['H_PLW_k%d' % k], e[2]['H_PLW_exact_k%d' % k]),
                                     none_to_full=tv(e[1]['H_none_k%d' % k], full), PLW_to_full=tv(e[2]['H_PLW_k%d' % k], full), twin_to_full=tv(e[0]['H_twin_k%d' % k], full)))
            if len(per) < 2:
                continue
            rows = {x: MAIN_A.cohort_reading(sorted(per), per, x) for x in ARMS}
            v = {}
            for x in ARMS:
                s, q = rows[x]['e_S'], rows[x]['q']
                v[x] = dict(S=bool(s['value'] <= MAIN_A.RULE_S[0] and s['ci95'][1] < MAIN_A.RULE_S[1]), P=bool(q['ci95'][1] < MAIN_A.RULE_P_UPPER))
            err = {str(g): {x: SORTS_A.error({'u': {g: p}}, 'u', x) for x in ('twin', 'GA') + ARMS} for g, p in per.items()}
            res['readings']['%s_%d' % (kind, k)] = dict(units=len(per), missing=len(missing), unread=unread, cells_without_an_answer=dict(nan), guard=rows['PLW']['guard'],
                arms={x: dict(e_S=rows[x]['e_S'], q=rows[x]['q'], **v[x]) for x in ARMS},
                error_ratio={'%s / %s' % p: ratio(per, *p) for p in (('PLW', 'GA'), ('LW', 'GA'), ('LW', 'PLW'), ('PLW', 'twin'), ('GA', 'twin'))}, errors=err,
                exact_search=dict(recall_smallest=min(recall[k], default=None), per_unit=exact[k]))
            L += ['', '## %s, %d-cell lists: %d units, %d files missing, guard %s' % ({'one': 'One population cut to 20%', 'sort': 'Whole sorts'}[kind], k, len(per), len(missing),
                  'holds' if rows['PLW']['guard']['holds'] else 'fails'), '', '| Arm | e_S | 95% | S | q | 95% | P |', '|---|---|---|---|---|---|---|']
            for x in ARMS:
                s, q = rows[x]['e_S'], rows[x]['q']
                L.append('| %s | %.3f | %.3f to %.3f | %s | %.3f | %.3f to %.3f | %s |' % (x, s['value'], s['ci95'][0], s['ci95'][1], 'holds' if v[x]['S'] else 'fails',
                         q['value'], q['ci95'][0], q['ci95'][1], 'holds' if v[x]['P'] else 'fails'))
            L += ['', '| Error C + N, geometric mean over units | Ratio | 95% |', '|---|---|---|']
            L += ['| %s | %.3f | %.3f to %.3f |' % (n, r['ratio'], *r['ci95']) for n, r in res['readings']['%s_%d' % (kind, k)]['error_ratio'].items()]
            m = {x: float(np.mean([e[x] for e in exact[k]])) for x in ('none', 'PLW', 'none_to_full', 'PLW_to_full', 'twin_to_full')}
            L += ['', 'Draw 0, mean total variation: approximate against exact lists %.4f (none), %.4f (PLW); to the full answer %.4f (none), %.4f (PLW), %.4f (twin). Smallest recall %s.'
                  % (m['none'], m['PLW'], m['none_to_full'], m['PLW_to_full'], m['twin_to_full'], min(recall[k], default=None))]
        res['cost_' + kind] = dict(median_seconds={s: float(np.median(v)) for s, v in seconds.items()}, peak_gb=max(peak, default=None))
    a.json.write_text(json.dumps(res, indent=1, default=float) + '\n')
    a.md.write_text('\n'.join(['# The organogenesis atlas, 1,949,131 cells at full size, approximate neighbours, processors only'] + L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
