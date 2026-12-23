"""Residual shift of the other corrections and their differences from fateweight."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_study_analysis as MAIN_A  # noqa: E402

CORR_F = ('0.2', '0.05')
METHODS = ('GA-w', 'cmn', 'db0.25', 'db0.5', 'db0.75', 'db1', 'dm1', 'dup', 'smote', 'down')


def t975(k):
    from scipy.stats import t as tdist
    return float(tdist.ppf(0.975, k - 1))


def paired(diffs):
    v = np.asarray(diffs, dtype=float)
    k = len(v)
    if k < 2:
        return dict(k=k, mean=float(v.mean()) if k else None, ci95=None)
    m = float(v.mean())
    h = t975(k) * float(v.std(ddof=1)) / math.sqrt(k)
    return dict(k=k, mean=m, ci95=[m - h, m + h],
                reading='GA-w lower' if m - h > 0 else ('method lower' if m + h < 0 else 'no difference shown'))


def group_terms_all(full, main_draws, corr_draws):
    mats = {'twin': np.stack([d['H_twin'] for d in main_draws]), 'GA': np.stack([d['H_ga'] for d in main_draws]),
            'GA-w': np.stack([d['H_gaw'] for d in main_draws])}
    for m in METHODS[1:]:
        mats[m] = np.stack([d['H_' + m] for d in corr_draws])
    ok = np.isfinite(full).all(1)
    for M in mats.values():
        ok &= np.isfinite(M).all(axis=(0, 2))
    terms = {}
    for a, M in mats.items():
        c, n = MAIN_A.cell_terms(M, full, ok)
        Cj, Nj, _, _ = MAIN_A.jack_pairs(M, full, ok)
        terms[a] = dict(c=c, n=n, Cj=Cj, Nj=Nj)
    ga_check = max(float(np.nanmax(np.abs(d1['H_ga_check'] - d8['H_ga']))) for d1, d8 in zip(corr_draws, main_draws))
    return terms, ok, ga_check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tasks', type=Path, required=True)
    ap.add_argument('--json', type=Path, required=True)
    ap.add_argument('--md', type=Path, required=True)
    a = ap.parse_args()
    by = defaultdict(list)
    for r in MAIN_A.read_tasks(a.tasks):
        if r['f'] in CORR_F:
            by[(r['cohort'], int(r['pop']), r['f'])].append(r)
    fulls, per_f, missing, ga_check = {}, defaultdict(dict), [], 0.0
    for (cohort, pop, f), rows in sorted(by.items()):
        fp = a.out / 'full' / ('%s.npz' % cohort)
        if not fp.exists():
            missing.append('full/' + cohort)
            continue
        if cohort not in fulls:
            fulls[cohort] = MAIN_A.load_npz(fp)['H_full']
        rows = sorted(rows, key=lambda r: int(r['draw']))
        p8 = [a.out / 'draws' / cohort / ('%s.npz' % r['task']) for r in rows]
        p1 = [a.out / 'corrections' / cohort / ('%s.npz' % r['task']) for r in rows]
        absent = [p.name for p in p8 + p1 if not p.exists()]
        if absent:
            missing += absent
            continue
        terms, ok, gc = group_terms_all(fulls[cohort], [MAIN_A.load_npz(p) for p in p8], [MAIN_A.load_npz(p) for p in p1])
        ga_check = max(ga_check, gc)
        per_f[(cohort, f)][pop] = dict(terms=terms, ok=int(ok.sum()))
    res = dict(study='corrections', missing=missing[:50], n_missing=len(missing), ga_check_max_abs=ga_check,
               cohorts={}, families={})
    for (cohort, f), per in sorted(per_f.items()):
        groups = sorted(per)
        res['cohorts'].setdefault(f, {})[cohort] = {m: MAIN_A.cohort_reading(groups, per, m) for m in METHODS}
        for m in METHODS:
            rd = res['cohorts'][f][cohort][m]
            rd['error'] = float(np.mean([per[g]['terms'][m]['c'].mean() + per[g]['terms'][m]['n'].mean()
                                         for g in groups]))
    for f, rows in res['cohorts'].items():
        res['families'][f] = {}
        for fam, cs in MAIN_A.FAMILIES.items():
            fr = {}
            for m in METHODS:
                fr[m] = MAIN_A.family_reading({c: rows[c][m] for c in rows}, cs)
                counting = fr[m]['counting']
                if m != 'GA-w':
                    fr[m]['vs_GA-w'] = paired([rows[c][m]['e_S']['value'] - rows[c]['GA-w']['e_S']['value']
                                               for c in counting])
                    fr[m]['error_ratio'] = MAIN_A.across([rows[c][m]['error'] / rows[c]['GA-w']['error']
                                                      for c in counting])
            res['families'][f][fam] = fr
    fF = res['families'].get('0.2', {}).get('F', {})
    g_best = min((m for m in METHODS if m.startswith('db')),
                 key=lambda m: fF.get(m, {}).get('S', {}).get('mean', float('inf')) or float('inf'))
    res['damped_bayes_g_chosen_on_F'] = g_best
    with open(a.json, 'w') as fh:
        json.dump(res, fh, indent=1, default=float)
    L = ['# corrections under main and corrections: summary', '', 'Damped Bayes g chosen on F at f = 0.2: %s.' % g_best, '']
    for f in CORR_F:
        for fam in ('A', 'F'):
            fr = res['families'].get(f, {}).get(fam)
            if not fr:
                continue
            L += ['## f = %s, %s' % (f, fam), '', '| Method | S mean | S upper | S | P upper | e_S minus GA-w [95%] | reading |',
                  '|---|---|---|---|---|---|---|']
            for m in METHODS:
                r = fr[m]
                s, p, v = r.get('S', {}), r.get('P', {}), r.get('vs_GA-w', {})
                ci = v.get('ci95') or [None, None]
                L.append('| %s | %s | %s | %s | %s | %s [%s, %s] | %s |' % (
                    m, MAIN_A.fmt(s.get('mean')), MAIN_A.fmt(s.get('upper')), s.get('outcome', '—'), MAIN_A.fmt(p.get('upper')),
                    MAIN_A.fmt(v.get('mean')), MAIN_A.fmt(ci[0]), MAIN_A.fmt(ci[1]), v.get('reading', '—')))
            L.append('')
    a.md.write_text('\n'.join(L) + '\n')
    print('missing %d; GA check %.2e' % (len(missing), ga_check))


if __name__ == '__main__':
    main()
