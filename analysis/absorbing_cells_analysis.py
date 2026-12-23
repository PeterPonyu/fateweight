"""Residual shift, noise cost and ratios of the total error with fewer absorbing cells."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rule', choices=('m30', 's10'), required=True)
    ap.add_argument('--k', type=int, choices=(15, 60), required=True)
    ap.add_argument('--kind', choices=('one', 'sort'), required=True)
    ap.add_argument('--fractions', default='0.2')
    for x in ('out', 'tasks', 'json', 'md'):
        ap.add_argument('--' + x, type=Path, required=True)
    ap.add_argument('--codes', required=True)
    ap.add_argument('--family', required=True)
    ap.add_argument('--check', type=Path, help='folder <cohort>/<task>.npz with the stored unweighted answers')
    ap.add_argument('--check-key', default='H_ga')
    a = ap.parse_args()
    arms = ('w', 'scaled') if a.rule == 'm30' else ('w',)
    MAIN_A.ARMS = (('twin', 'H_twin'), ('GA', 'H_none')) + tuple((x, 'H_' + x) for x in arms)
    codes, pre = tuple(a.codes.split(',')), 'H_%s_' % a.rule
    by, missing, unread, checked, off = defaultdict(list), [], [], 0, 0.0
    for r in KERNEL.rows(a):
        if r['cohort'] in codes:
            by[(r['cohort'], r['design'] if a.kind == 'sort' else (r['pop'], r['f']))].append(r)
    root, per, units, nan = a.out / ('k%d' % a.k), defaultdict(dict), defaultdict(int), defaultdict(int)
    for (c, g), rs in sorted(by.items()):
        units[c] += 1
        ps = [root / a.kind / c / (r['task'] + '.npz') for r in sorted(rs, key=lambda r: r['draw'])]
        lost = [p.name for p in ps + [root / 'full' / (c + '.npz')] if not p.exists()]
        if lost:
            missing += lost
            continue
        full = MAIN_A.load_npz(root / 'full' / (c + '.npz'))['H_' + a.rule]
        dr = []
        for p in ps:
            z = MAIN_A.load_npz(p)
            if a.check and 'H_all_none' in z:
                y = MAIN_A.load_npz(a.check / c / p.name)[a.check_key]
                m = np.isfinite(y) & np.isfinite(z['H_all_none'])
                off, checked = max(off, float(np.abs(y[m] - z['H_all_none'][m]).max())), checked + 1
            dr.append(dict(meta=z['meta'], **{'H_' + x: z[pre + x].astype(np.float64) for x in ('twin', 'none') + arms}))
            for x in ('twin', 'none') + arms:
                nan[x] += int(np.isnan(z[pre + x]).any(axis=1).all())
        terms, ok = MAIN_A.group_terms(full, dr)
        if ok.sum() * 2 < len(ok):
            unread.append('%s %s' % (c, g))
            continue
        per[c][g] = dict(terms=terms, ok=int(ok.sum()))
    per = {c: v for c, v in per.items() if len(v) * 2 >= units[c]}
    rows = {x: {c: MAIN_A.cohort_reading(sorted(per[c]), per[c], x) for c in per} for x in arms}
    fam = {x: MAIN_A.family_reading(rows[x], codes) for x in arms}
    count = fam['w']['counting']
    pairs = [(x, y) for x in arms for y in ('GA', 'twin', 'w') if x != y] + [('GA', 'twin')]
    res = dict(study='absorbing_cells', rule=a.rule, family=a.family, kind=a.kind, k=a.k, n_missing=len(missing), missing=missing[:20], unread=unread,
               samples_without_an_answer=dict(nan), check=dict(files=checked, largest_difference=off), cohorts=list(codes), arms=fam,
               error_ratio={'%s / %s' % p: SORTS_A.error_ratio(per, codes, *p) for p in pairs},
               errors={c: {x: SORTS_A.error(per, c, x) for x in ('twin', 'GA') + arms} for c in per},
               per_cohort={c: dict(guard=rows['w'][c]['guard'], **{x: dict(e_S=rows[x][c]['e_S'], q=rows[x][c]['q']) for x in arms}) for c in per})
    a.json.write_text(json.dumps(res, indent=1, default=float) + '\n')
    f = MAIN_A.fmt
    L = ['# Absorbing cells: %s, group %s, %s, %d-cell lists' % ({'m30': '30 absorbing cells per terminal population', 's10': 'a tenth of each terminal population absorbs'}[a.rule], a.family,
         {'one': 'one population thinned (f = %s)' % a.fractions, 'sort': 'whole sorts'}[a.kind], a.k), '',
         'Missing files: %d. Units not read: %d. Counting: %d of %d cohorts. Check: %d files, largest difference %.1e.' % (len(missing), len(unread), len(count), len(codes), checked, off), '',
         '| Arm | Mean e_S | Upper | S | Mean q | Upper | P |', '|---|---|---|---|---|---|---|']
    for x in arms:
        s, p = fam[x].get('S', {}), fam[x].get('P', {})
        L.append('| %s | %s | %s | %s | %s | %s | %s |' % (x, f(s.get('mean'), 3), f(s.get('upper'), 3), s.get('outcome'), f(p.get('mean'), 3), f(p.get('upper'), 3), p.get('outcome')))
    L += ['', '| Cohort | Guard | C(none) | C(twin) | ' + ' | '.join('e_S %s' % x for x in arms) + ' |', '|---|---|---|---|' + '---|' * len(arms)]
    for c in per:
        g = rows['w'][c]['guard']
        L.append('| %s | %s | %.3g | %.3g | %s |' % (c, 'holds' if g['holds'] else 'fails', g['C_GA'], g['C_twin'], ' | '.join(f(rows[x][c]['e_S']['value'], 3) for x in arms)))
    L += ['', '| Error C + N, geometric mean over cohorts | Ratio | 95% |', '|---|---|---|']
    L += ['| %s | %.3f | %.3f to %.3f |' % (x, v['ratio'], v['ci95'][0], v['ci95'][1]) for x, v in res['error_ratio'].items()]
    a.md.write_text('\n'.join(L) + '\n')
    print('%s family %s %s k %d: missing %d, unread %d, counting %d of %d, check %.1e over %d files, without an answer %s'
          % (a.rule, a.family, a.kind, a.k, len(missing), len(unread), len(count), len(codes), off, checked, dict(nan)))


if __name__ == '__main__':
    main()
