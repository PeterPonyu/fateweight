"""Residual shift, noise cost and ratios of the total error for the three versions of the kernel weights."""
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

MAIN_A, ARMS = SORTS_A.MAIN_A, ('W', 'DW', 'PW')
MAIN_A.ARMS = (('twin', 'H_twin'), ('GA', 'H_none')) + tuple((x, 'H_' + x) for x in ARMS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, choices=(15, 60), required=True)
    ap.add_argument('--kind', choices=('one', 'sort'), required=True)
    ap.add_argument('--fractions', default='0.2')
    for x in ('out', 'tasks', 'json', 'md'):
        ap.add_argument('--' + x, type=Path, required=True)
    ap.add_argument('--codes', required=True)
    ap.add_argument('--family', required=True)
    a = ap.parse_args()
    codes = tuple(a.codes.split(','))
    by, missing = defaultdict(list), []
    for r in KERNEL.rows(a):
        if r['cohort'] in codes:
            by[(r['cohort'], r['design'] if a.kind == 'sort' else (r['pop'], r['f']))].append(r)
    root, per = a.out / ('k%d' % a.k), defaultdict(dict)
    for (c, g), rs in sorted(by.items()):
        ps = [root / a.kind / c / (r['task'] + '.npz') for r in sorted(rs, key=lambda r: r['draw'])]
        lost = [p.name for p in ps + [root / 'full' / (c + '.npz')] if not p.exists()]
        if lost:
            missing += lost
            continue
        full = MAIN_A.load_npz(root / 'full' / (c + '.npz'))['H_full']
        terms, ok = MAIN_A.group_terms(full, [{h: (v.astype(np.float64) if h != 'meta' else v) for h, v in MAIN_A.load_npz(p).items()} for p in ps])
        per[c][g] = dict(terms=terms, ok=int(ok.sum()))
    rows = {x: {c: MAIN_A.cohort_reading(sorted(per[c]), per[c], x) for c in per} for x in ARMS}
    fam = {x: MAIN_A.family_reading(rows[x], codes) for x in ARMS}
    count = fam['W']['counting']
    pairs = [(x, y) for x in ARMS for y in ('GA', 'twin', 'W') if x != y]
    res = dict(study='cellrank_kernel', family=a.family, kind=a.kind, k=a.k, fractions=a.fractions if a.kind == 'one' else None, n_missing=len(missing),
               missing=missing[:20], cohorts=list(codes), arms=fam, paired={'%s - W' % x: SORTS_A.paired(rows, x, 'W', count) for x in ('DW', 'PW')},
               error_ratio={'%s / %s' % p: SORTS_A.error_ratio(per, codes, *p) for p in pairs},
               errors={c: {x: SORTS_A.error(per, c, x) for x in ('twin', 'GA') + ARMS} for c in per},
               per_cohort={c: dict(guard=rows['W'][c]['guard'], **{x: dict(e_S=rows[x][c]['e_S'], q=rows[x][c]['q']) for x in ARMS}) for c in per})
    a.json.write_text(json.dumps(res, indent=1, default=float) + '\n')
    f = MAIN_A.fmt
    L = ['# cellrank_kernel, family %s, %s, %d neighbours' % (a.family, {'one': 'one population thinned (f = %s)' % a.fractions, 'sort': 'whole sorts'}[a.kind], a.k), '',
         'Missing files: %d. Counting: %d of %d cohorts.' % (len(missing), len(count), len(codes)), '',
         '| Arm | Mean e_S | Upper | S | Mean q | Upper | P |', '|---|---|---|---|---|---|---|']
    for x in ARMS:
        s, p = fam[x].get('S', {}), fam[x].get('P', {})
        L.append('| %s | %s | %s | %s | %s | %s | %s |' % (x, f(s.get('mean'), 3), f(s.get('upper'), 3), s.get('outcome'), f(p.get('mean'), 3), f(p.get('upper'), 3), p.get('outcome')))
    L += ['', '| Cohort | Guard | C(none) | C(twin) | e_S W [95%] | e_S DW | e_S PW |', '|---|---|---|---|---|---|---|']
    for c in per:
        v, g = rows['W'][c], rows['W'][c]['guard']
        L.append('| %s | %s | %.3g | %.3g | %s [%s, %s] | %s | %s |' % (c, 'holds' if g['holds'] else 'fails', g['C_GA'], g['C_twin'], f(v['e_S']['value'], 3),
                 f(v['e_S']['ci95'][0], 3), f(v['e_S']['ci95'][1], 3), f(rows['DW'][c]['e_S']['value'], 3), f(rows['PW'][c]['e_S']['value'], 3)))
    L += ['', '| Error C + N, geometric mean over cohorts | Ratio | 95% |', '|---|---|---|']
    L += ['| %s | %.3f | %.3f to %.3f |' % (x, v['ratio'], v['ci95'][0], v['ci95'][1]) for x, v in res['error_ratio'].items()]
    a.md.write_text('\n'.join(L) + '\n')
    print('family %s %s k %d: missing %d, counting %d of %d' % (a.family, a.kind, a.k, len(missing), len(count), len(codes)))


if __name__ == '__main__':
    main()
