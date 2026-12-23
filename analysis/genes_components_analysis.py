"""Residual shift, noise cost and ratios of the total error for the choice of genes and components."""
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

MAIN_A, ARMS = SORTS_A.MAIN_A, ('PLW', 'LW')
MAIN_A.ARMS = (('twin', 'H_twin'), ('GA', 'H_none')) + tuple((x, 'H_' + x) for x in ARMS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--setting', choices=('genes', 'c20', 'c100'), required=True)
    ap.add_argument('--k', type=int, choices=(15, 60), required=True)
    ap.add_argument('--kind', choices=('one', 'sort'), required=True)
    ap.add_argument('--fractions', default='0.2')
    for x in ('out', 'tasks', 'json', 'md'):
        ap.add_argument('--' + x, type=Path, required=True)
    ap.add_argument('--codes', required=True)
    ap.add_argument('--family', required=True)
    ap.add_argument('--full', type=Path, help="the stored full answers of the new datasets, to check the setting `genes` on the full data")
    a = ap.parse_args()
    codes, by, missing, unread, off, shared = tuple(a.codes.split(',')), defaultdict(list), [], [], 0.0, defaultdict(list)
    for r in KERNEL.rows(a):
        if r['cohort'] in codes:
            by[(r['cohort'], r['design'] if a.kind == 'sort' else (r['pop'], r['f']))].append(r)
    root, per, units, nan = a.out / ('k%d' % a.k), defaultdict(dict), defaultdict(int), defaultdict(int)
    for (c, g), rs in sorted(by.items()):
        units[c] += 1
        ps = [root / a.setting / a.kind / c / (r['task'] + '.npz') for r in sorted(rs, key=lambda r: r['draw'])]
        lost = [p.name for p in ps + [root / 'full' / (c + '.npz')] if not p.exists()]
        if lost:
            missing += lost
            continue
        ref = MAIN_A.load_npz(root / 'full' / (c + '.npz'))
        if a.full and a.setting == 'genes':
            y = MAIN_A.load_npz(a.full / (c + '.npz'))
            y = y[next(k for k in y if k.startswith('H_'))]
            m = np.isfinite(y) & np.isfinite(ref['H_genes'])
            off = max(off, float(np.abs(y[m] - ref['H_genes'][m]).max()))
        dr = []
        for p in ps:
            z = MAIN_A.load_npz(p)
            dr.append(dict(meta=z['meta'], **{'H_' + x: z['H_' + x].astype(np.float64) for x in ('twin', 'none') + ARMS}))
            for x in ('twin', 'none') + ARMS:
                nan[x] += int(np.isnan(z['H_' + x]).any(axis=1).all())
            meta = z['meta'] if isinstance(z['meta'], dict) else json.loads(str(z['meta']))
            for x, v in (meta.get('genes_shared') or {}).items():
                shared[x].append(v)
        terms, ok = MAIN_A.group_terms(ref['H_' + a.setting], dr)
        if ok.sum() * 2 < len(ok):
            unread.append('%s %s' % (c, g))
            continue
        per[c][g] = dict(terms=terms, ok=int(ok.sum()))
    per = {c: v for c, v in per.items() if len(v) * 2 >= units[c]}
    rows = {x: {c: MAIN_A.cohort_reading(sorted(per[c]), per[c], x) for c in per} for x in ARMS}
    fam = {x: MAIN_A.family_reading(rows[x], codes) for x in ARMS}
    count = fam['PLW']['counting']
    pairs = [(x, y) for x in ARMS for y in ('GA', 'twin')] + [('LW', 'PLW'), ('GA', 'twin')]
    genes = {x: dict(median=float(np.median(v)), smallest=int(min(v))) for x, v in shared.items()}
    res = dict(study='genes_components', setting=a.setting, family=a.family, kind=a.kind, k=a.k, n_missing=len(missing), missing=missing[:20], unread=unread, samples_without_an_answer=dict(nan),
               full_check=off, genes_shared_with_the_full_data=genes, cohorts=list(codes), arms=fam, error_ratio={'%s / %s' % p: SORTS_A.error_ratio(per, codes, *p) for p in pairs},
               errors={c: {x: SORTS_A.error(per, c, x) for x in ('twin', 'GA') + ARMS} for c in per},
               per_cohort={c: dict(guard=rows['PLW'][c]['guard'], **{x: dict(e_S=rows[x][c]['e_S'], q=rows[x][c]['q']) for x in ARMS}) for c in per})
    a.json.write_text(json.dumps(res, indent=1, default=float) + '\n')
    f = MAIN_A.fmt
    L = ['# Genes and components: %s, group %s, %s, %d-cell lists' % (dict(genes='variable genes chosen on the sample', c20='20 components', c100='100 components')[a.setting], a.family,
         {'one': 'one population thinned (f = %s)' % a.fractions, 'sort': 'whole sorts'}[a.kind], a.k), '',
         'Missing files: %d. Units not read: %d. Counting: %d of %d datasets. Full-data check: %.1e. Genes shared with the full data: %s.' % (len(missing), len(unread), len(count), len(codes), off, genes or 'not applicable'), '',
         '| Arm | Mean e_S | Upper | S | Mean q | Upper | P |', '|---|---|---|---|---|---|---|']
    for x in ARMS:
        s, p = fam[x].get('S', {}), fam[x].get('P', {})
        L.append('| %s | %s | %s | %s | %s | %s | %s |' % (x, f(s.get('mean'), 3), f(s.get('upper'), 3), s.get('outcome'), f(p.get('mean'), 3), f(p.get('upper'), 3), p.get('outcome')))
    L += ['', '| Dataset | Guard | C(none) | C(twin) | e_S PLW | e_S LW |', '|---|---|---|---|---|---|']
    for c in per:
        g = rows['PLW'][c]['guard']
        L.append('| %s | %s | %.3g | %.3g | %s |' % (c, 'holds' if g['holds'] else 'fails', g['C_GA'], g['C_twin'], ' | '.join(f(rows[x][c]['e_S']['value'], 3) for x in ARMS)))
    L += ['', '| Error C + N, geometric mean over datasets | Ratio | 95% |', '|---|---|---|']
    L += ['| %s | %.3f | %.3f to %.3f |' % (x, v['ratio'], v['ci95'][0], v['ci95'][1]) for x, v in res['error_ratio'].items()]
    a.md.write_text('\n'.join(L) + '\n')
    print('%s family %s %s k %d: missing %d, unread %d, counting %d of %d, full-data check %.1e, without an answer %s'
          % (a.setting, a.family, a.kind, a.k, len(missing), len(unread), len(count), len(codes), off, dict(nan)))


if __name__ == '__main__':
    main()
