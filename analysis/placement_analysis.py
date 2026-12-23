"""Residual shift of every placement and the effects of the components and of the lists."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import corrections_analysis as CORR_A  # noqa: E402  (its paired-difference reading only)
import main_study_analysis as MAIN_A  # noqa: E402

FS = ('0.5', '0.2', '0.1', '0.05')
METHODS = ('GA-w', 'P', 'L', 'W', 'PL', 'PW', 'LW')
EFFECTS = dict(walk=(('W', 'none'), ('PW', 'P'), ('LW', 'L'), ('GA-w', 'PL')),
               components_given_walk=(('PW', 'W'), ('GA-w', 'LW')),
               lists_given_walk=(('LW', 'W'), ('GA-w', 'PW')))


def group_terms_all(full, main_draws, m_draws):
    mats = {'twin': np.stack([d['H_twin'] for d in main_draws]), 'GA': np.stack([d['H_ga'] for d in main_draws]),
            'GA-w': np.stack([d['H_gaw'] for d in main_draws])}
    for m in METHODS[1:]:
        mats[m] = np.stack([d['H_' + m] for d in m_draws])
    ok = np.isfinite(full).all(1)
    for M in mats.values():
        ok &= np.isfinite(M).all(axis=(0, 2))
    terms = {}
    for a, M in mats.items():
        c, n = MAIN_A.cell_terms(M, full, ok)
        Cj, Nj, _, _ = MAIN_A.jack_pairs(M, full, ok)
        terms[a] = dict(c=c, n=n, Cj=Cj, Nj=Nj)
    checks = dict(
        none_vs_GA=max(float(np.nanmax(np.abs(dm['H_none'] - d8['H_ga']))) for dm, d8 in zip(m_draws, main_draws)),
        PLW_vs_GAw=max(float(np.nanmax(np.abs(dm['H_PLW'] - d8['H_gaw']))) for dm, d8 in zip(m_draws, main_draws)))
    return terms, ok, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tasks', type=Path, required=True)
    ap.add_argument('--json', type=Path, required=True)
    ap.add_argument('--md', type=Path, required=True)
    a = ap.parse_args()
    by = defaultdict(list)
    for r in MAIN_A.read_tasks(a.tasks):
        by[(r['cohort'], int(r['pop']), r['f'])].append(r)
    fulls, per_f, missing = {}, defaultdict(dict), []
    checks = dict(none_vs_GA=0.0, PLW_vs_GAw=0.0)
    for (cohort, pop, f), rows in sorted(by.items()):
        fp = a.out / 'full' / ('%s.npz' % cohort)
        if not fp.exists():
            missing.append('full/' + cohort)
            continue
        rows = sorted(rows, key=lambda r: int(r['draw']))
        p8 = [a.out / 'draws' / cohort / ('%s.npz' % r['task']) for r in rows]
        pm = [a.out / 'placement' / cohort / ('%s.npz' % r['task']) for r in rows]
        absent = [p.name for p in p8 + pm if not p.exists()]
        if absent:
            missing += absent
            continue
        if cohort not in fulls:
            fulls[cohort] = MAIN_A.load_npz(fp)['H_full']
        terms, ok, ck = group_terms_all(fulls[cohort], [MAIN_A.load_npz(p) for p in p8], [MAIN_A.load_npz(p) for p in pm])
        for k in checks:
            checks[k] = max(checks[k], ck[k])
        per_f[(cohort, f)][pop] = dict(terms=terms, ok=int(ok.sum()))
    res = dict(study='placement', missing=missing[:50], n_missing=len(missing), checks=checks, cohorts={},
               families={})
    for (cohort, f), per in sorted(per_f.items()):
        groups = sorted(per)
        rd = {m: MAIN_A.cohort_reading(groups, per, m) for m in METHODS}
        for m in METHODS:
            rd[m]['error'] = float(np.mean([per[g]['terms'][m]['c'].mean() + per[g]['terms'][m]['n'].mean()
                                            for g in groups]))
        res['cohorts'].setdefault(f, {})[cohort] = rd
    for f, rows in res['cohorts'].items():
        res['families'][f] = {}
        for fam, cs in MAIN_A.FAMILIES.items():
            fr = {}
            for m in METHODS:
                fr[m] = MAIN_A.family_reading({c: rows[c][m] for c in rows}, cs)
            counting = fr['GA-w']['counting']
            for m in METHODS[1:]:
                fr[m]['vs_GA-w'] = CORR_A.paired([rows[c][m]['e_S']['value'] - rows[c]['GA-w']['e_S']['value']
                                              for c in counting])
                fr[m]['error_ratio'] = MAIN_A.across([rows[c][m]['error'] / rows[c]['GA-w']['error'] for c in counting])

            def e(c, m):
                return 1.0 if m == 'none' else rows[c][m]['e_S']['value']
            fr['effects'] = {name: CORR_A.paired([float(np.mean([e(c, x) - e(c, y) for x, y in pairs]))
                                              for c in counting])
                             for name, pairs in EFFECTS.items()}
            res['families'][f][fam] = fr
    with open(a.json, 'w') as fh:
        json.dump(res, fh, indent=1, default=float)
    L = ['# placement under main and placement: summary', '',
         'Checks: none against GA %.2e; PLW against GA-w %.2e.' % (checks['none_vs_GA'], checks['PLW_vs_GAw']), '']
    for f in FS:
        for fam in ('F', 'A'):
            fr = res['families'].get(f, {}).get(fam)
            if not fr:
                continue
            L += ['## f = %s, %s (%d of %d cohorts count)' % (f, fam, len(fr['GA-w']['counting']),
                                                               len(fr['GA-w']['cohorts'])), '',
                  '| Weights in | S mean | S upper | S | P upper | e_S minus GA-w [95%] | reading |',
                  '|---|---|---|---|---|---|---|']
            for m in METHODS:
                r = fr[m]
                s, p, v = r.get('S', {}), r.get('P', {}), r.get('vs_GA-w', {})
                ci = v.get('ci95') or [None, None]
                L.append('| %s | %s | %s | %s | %s | %s [%s, %s] | %s |' % (
                    'P, L, W (GA-w)' if m == 'GA-w' else ', '.join(m), MAIN_A.fmt(s.get('mean')), MAIN_A.fmt(s.get('upper')),
                    s.get('outcome', '—'), MAIN_A.fmt(p.get('upper')), MAIN_A.fmt(v.get('mean')), MAIN_A.fmt(ci[0]),
                    MAIN_A.fmt(ci[1]), v.get('reading', '—')))
            L += ['', '| Effect | mean [95%] |', '|---|---|']
            for name, v in fr['effects'].items():
                ci = v.get('ci95') or [None, None]
                L.append('| %s | %s [%s, %s] |' % (name.replace('_', ' '), MAIN_A.fmt(v.get('mean')), MAIN_A.fmt(ci[0]),
                                                   MAIN_A.fmt(ci[1])))
            L.append('')
    a.md.write_text('\n'.join(L) + '\n')
    print('missing %d; checks %s' % (len(missing), json.dumps(checks)))


if __name__ == '__main__':
    main()
