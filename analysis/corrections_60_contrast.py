"""Paired comparison of 60- and 15-cell lists for the other corrections."""
import argparse
import json
import math

import numpy as np
from main_study_analysis import FAMILIES
from scipy.stats import t as tdist

METHODS = ('GA-w', 'cmn', 'db0.25', 'db0.5', 'db0.75', 'db1', 'dm1', 'dup', 'smote', 'down')


def paired(d):
    v = np.asarray(d, dtype=float)
    k = len(v)
    if k < 2:
        return dict(k=k, mean=float(v.mean()) if k else None, ci95=None, lower_with_60=int((v < 0).sum()))
    m = float(v.mean())
    h = float(tdist.ppf(0.975, k - 1)) * float(v.std(ddof=1)) / math.sqrt(k)
    return dict(k=k, mean=m, sd=float(v.std(ddof=1)), ci95=[m - h, m + h], lower_with_60=int((v < 0).sum()),
                reading='lower with 60' if m + h < 0 else ('higher with 60' if m - h > 0 else 'no difference shown'))


def main():
    ap = argparse.ArgumentParser()
    for k in ('--k15', '--k60', '--json', '--md'):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    s15, s60 = json.load(open(a.k15)), json.load(open(a.k60))
    res = dict(inputs=dict(k15=a.k15, k60=a.k60), cells={})
    L = ['# corrections_60 against corrections: paired by cohort (60- against 15-cell lists, the same draws)', '',
         'Over the cohorts whose guard holds in both runs. Difference = e_S(60) - e_S(15).', '']
    for f in ('0.2', '0.05'):
        for fam in ('F', 'A'):
            key = '%s/%s' % (fam, f)
            c15, c60 = s15['cohorts'][f], s60['cohorts'][f]
            both = sorted(c for c in c15 if c in FAMILIES[fam] and c in c60
                          and c15[c]['GA-w']['guard']['holds'] and c60[c]['GA-w']['guard']['holds'])
            cell = dict(cohorts=both)
            L += ['## %s at f = %s (%d cohorts)' % (fam, f, len(both)), '',
                  '| Method | S at 15 (mean, upper) | S at 60 (mean, upper) | mean difference [95%] | lower with 60 | '
                  'median ratio |', '|---|---|---|---|---|---|']
            for m in METHODS:
                d = [c60[c][m]['e_S']['value'] - c15[c][m]['e_S']['value'] for c in both]
                r = [c60[c][m]['e_S']['value'] / c15[c][m]['e_S']['value'] for c in both
                     if c15[c][m]['e_S']['value'] > 0]
                p = paired(d)
                S15, S60 = s15['families'][f][fam][m]['S'], s60['families'][f][fam][m]['S']
                cell[m] = dict(paired=p, median_ratio=float(np.median(r)) if r else None, n_ratio=len(r),
                               S15=dict(mean=S15['mean'], upper=S15['upper'], outcome=S15['outcome']),
                               S60=dict(mean=S60['mean'], upper=S60['upper'], outcome=S60['outcome']))
                ci = '[%.3f, %.3f]' % tuple(p['ci95']) if p.get('ci95') else '[-, -]'
                mr = '%.3f' % cell[m]['median_ratio'] if r else '-'
                L.append('| %s | %.3f, %.3f (%s) | %.3f, %.3f (%s) | %.3f %s | %d of %d | %s |' % (
                    m, S15['mean'], S15['upper'], S15['outcome'], S60['mean'], S60['upper'], S60['outcome'],
                    p['mean'], ci, p['lower_with_60'], p['k'], mr))
            L.append('')
            res['cells'][key] = cell
    with open(a.json, 'w') as fh:
        json.dump(res, fh, indent=1)
    with open(a.md, 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print('wrote', a.json, a.md)


if __name__ == '__main__':
    main()
