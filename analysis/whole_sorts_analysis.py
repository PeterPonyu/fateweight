"""Residual shift, noise cost, paired differences and ratios of the total error after whole sorts."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_study_analysis as MAIN_A  # noqa: E402
import whole_sorts as SORTS  # noqa: E402

ARMS = ('PLW', 'LW', 'W', 'T', 'down')
MAIN_A.ARMS = (('twin', 'H_twin'), ('GA', 'H_none')) + tuple((x, 'H_' + x) for x in ARMS)


def paired(rows, a, b, cohorts):
    """Mean over counting cohorts of e_S(a) - e_S(b), with a two-sided 95% t interval."""
    from scipy.stats import t
    v = np.array([rows[a][c]['e_S']['value'] - rows[b][c]['e_S']['value'] for c in cohorts])
    h = float(t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None
    return dict(k=len(v), mean=float(v.mean()) if len(v) else None, ci95=[float(v.mean()) - h, float(v.mean()) + h] if h is not None else None)


CANDIDATES = ('LW', 'PLW', 'W')


def error(per, c, x):
    """C + N of an arm on a cohort (the mean squared error against the unthinned answer), averaged over its designs."""
    return float(np.mean([v['terms'][x]['c'].mean() + v['terms'][x]['n'].mean() for v in per[c].values()]))


def decide(per, codes):
    """The candidate with the lowest geometric-mean error; LW if its ratio to LW includes 1."""
    g = {x: float(np.exp(np.mean([np.log(error(per, c, x)) for c in codes]))) for x in CANDIDATES}
    best = min(CANDIDATES, key=lambda x: g[x])
    r = error_ratio(per, codes, best, 'LW') if best != 'LW' else None
    return dict(geometric_mean_error=g, best=best, best_over_LW=r, chosen='LW' if r is None or r['ci95'][1] >= 1 else best)


def error_ratio(per, codes, a, b):
    """Geometric mean over cohorts of the ratio of two arms' errors, with a 95% t interval on the logarithm."""
    from scipy.stats import t
    v = np.log([error(per, c, a) / error(per, c, b) for c in codes if c in per])
    h = float(t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return dict(k=len(v), ratio=float(np.exp(v.mean())), ci95=[float(np.exp(v.mean() - h)), float(np.exp(v.mean() + h))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, choices=(15, 60), required=True)
    for x in ('out', 'tasks', 'json', 'md'):
        ap.add_argument('--' + x, type=Path, required=True)
    ap.add_argument('--full', type=Path, nargs='+', required=True, help='folders of unthinned answers, searched in this order')
    ap.add_argument('--codes', required=True)
    ap.add_argument('--family', required=True)
    a = ap.parse_args()
    codes = tuple(a.codes.split(','))
    by, missing = defaultdict(list), []
    for r in SORTS.read_tasks(a.tasks):
        if r['cohort'] in codes:
            by[(r['cohort'], r['design'])].append(r)
    per, moved = defaultdict(dict), defaultdict(dict)
    for (c, g), rs in sorted(by.items()):
        ps = [a.out / ('k%d' % a.k) / 'draws' / c / (r['task'] + '.npz') for r in sorted(rs, key=lambda r: r['draw'])]
        fp = next((d / (c + '.npz') for d in a.full if (d / (c + '.npz')).exists()), a.full[0] / (c + '.npz'))
        lost = [p.name for p in ps + [fp] if not p.exists()]
        if lost:
            missing += lost
            continue
        full = MAIN_A.load_npz(fp)['H_full']
        draws = [{h: (v.astype(np.float64) if h != 'meta' else v) for h, v in MAIN_A.load_npz(p).items()} for p in ps]
        terms, ok = MAIN_A.group_terms(full, draws)
        per[c][g] = dict(terms=terms, ok=int(ok.sum()))
    rows = {x: {c: MAIN_A.cohort_reading(sorted(per[c]), per[c], x) for c in per} for x in ARMS}
    fam = {x: MAIN_A.family_reading(rows[x], codes) for x in ARMS}
    count = fam['PLW']['counting']
    res = dict(study='whole_sorts', family=a.family, k=a.k, n_missing=len(missing), missing=missing[:20], cohorts=list(codes), arms=fam,
               paired={'T - PLW': paired(rows, 'T', 'PLW', count), 'LW - PLW': paired(rows, 'LW', 'PLW', count), 'W - PLW': paired(rows, 'W', 'PLW', count), 'T - LW': paired(rows, 'T', 'LW', count), 'down - LW': paired(rows, 'down', 'LW', count)},
               error_ratio={'%s / %s' % (x, y): error_ratio(per, codes, x, y) for x in ('LW', 'PLW', 'W', 'T', 'down') for y in ('GA', 'twin', 'down', 'LW', 'PLW') if x != y},
               errors={c: {x: error(per, c, x) for x in ('twin', 'GA') + ARMS} for c in per}, decision=decide(per, [c for c in codes if c in per]),
               per_cohort={c: dict(guard=rows['PLW'][c]['guard'], **{x: dict(e_S=rows[x][c]['e_S'], q=rows[x][c]['q']) for x in ARMS}) for c in per},
               per_design={c: {str(g): {x: float(per[c][g]['terms'][x]['c'].mean()) for x in per[c][g]['terms']} for g in per[c]} for c in per})
    a.json.write_text(json.dumps(res, indent=1, default=float) + '\n')
    f = MAIN_A.fmt
    L = ['# whole_sorts, family %s, %d-cell lists' % (a.family, a.k), '', 'Missing files: %d. Counting: %d of %d cohorts.' % (len(missing), len(count), len(codes)), '',
         '| Arm | Mean e_S | Upper | S | Mean q | Upper | P |', '|---|---|---|---|---|---|---|']
    for x in ARMS:
        s, p = fam[x].get('S', {}), fam[x].get('P', {})
        L.append('| %s | %s | %s | %s | %s | %s | %s |' % (x, f(s.get('mean'), 3), f(s.get('upper'), 3), s.get('outcome'), f(p.get('mean'), 3), f(p.get('upper'), 3), p.get('outcome')))
    L += ['', '| Cohort | Guard | C(GA) | C(twin) | e_S PLW [95%] | e_S T | q PLW |', '|---|---|---|---|---|---|---|']
    for c in per:
        v, g = rows['PLW'][c], rows['PLW'][c]['guard']
        L.append('| %s | %s | %.3g | %.3g | %s [%s, %s] | %s | %s |' % (c, 'holds' if g['holds'] else 'fails', g['C_GA'], g['C_twin'], f(v['e_S']['value'], 3),
                 f(v['e_S']['ci95'][0], 3), f(v['e_S']['ci95'][1], 3), f(rows['T'][c]['e_S']['value'], 3), f(v['q']['value'], 3)))
    L += ['', 'Paired differences of e_S on the counting cohorts: ' + json.dumps(res['paired'], default=float)]
    L += ['', '| Error C + N, geometric mean over cohorts | Ratio | 95% |', '|---|---|---|']
    L += ['| %s | %.3f | %.3f to %.3f |' % (x, v['ratio'], v['ci95'][0], v['ci95'][1]) for x, v in res['error_ratio'].items()]
    L += ['', 'Choice on these cohorts: ' + json.dumps(res['decision'], default=float)]
    a.md.write_text('\n'.join(L) + '\n')
    print('family %s k %d: missing %d, counting %d of %d' % (a.family, a.k, len(missing), len(count), len(codes)))


if __name__ == '__main__':
    main()
