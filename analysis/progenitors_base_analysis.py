"""Readings of the development run on thinned progenitors."""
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
import progenitors_base as POOL  # noqa: E402

ALL_NODE = ('PLW', 'LW', 'W')
KEYS = dict(twin='H_twin', GA='H_none', PLW='H_PLW', LW='H_LW', W='H_W', T='H_T')
COHORTS = POOL.COHORTS
MIN_COUNT = 4
TIE = 0.01


def arms_for(regime):
    return ('PLW', 'LW', 'W', 'T') if regime == 'IT' else ('PLW', 'LW', 'W')


def group_terms(full, draws, arms):
    mats = {a: np.stack([d[KEYS[a]] for d in draws]) for a in ('twin', 'GA') + arms}
    ok = np.isfinite(full).all(1)
    for M in mats.values():
        ok &= np.isfinite(M).all(axis=(0, 2))
    terms = {}
    for a, M in mats.items():
        c, n = MAIN_A.cell_terms(M, full, ok)
        Cj, Nj, _, _ = MAIN_A.jack_pairs(M, full, ok)
        terms[a] = dict(c=c, n=n, Cj=Cj, Nj=Nj)
    return terms, ok


def decisions(fam):
    d1 = {}
    for arm in ALL_NODE:
        means = [fam[key]['0.2'][arm]['S'].get('mean') for key in sorted(fam)
                 if '0.2' in fam[key] and fam[key]['0.2'][arm].get('counting')]
        d1[arm] = float(np.mean(means)) if means else None
    cands = {a: v for a, v in d1.items() if v is not None}
    chosen = None
    if cands:
        best = min(cands, key=lambda a: cands[a])
        chosen = 'PLW' if ('PLW' in cands and cands[best] > cands['PLW'] - TIE) else best
    d2 = {'%s|%s' % (key, f): bool(len(fam[key][f]['PLW'].get('counting', [])) >= MIN_COUNT)
          for key in sorted(fam) for f in sorted(fam[key])}
    return dict(D1_mean_e_S_at_0_2=d1, D1_arm=chosen, D2_cells=d2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tasks', type=Path, required=True)
    ap.add_argument('--json', type=Path, required=True)
    ap.add_argument('--md', type=Path, required=True)
    a = ap.parse_args()
    by = defaultdict(list)
    for r in POOL.read_tasks(a.tasks):
        by[(r['cohort'], '%s|%s' % (r['defn'], r['regime']), POOL.MAIN.ftag(r['f']), r['end'])].append(r)
    fulls, per, missing = {}, defaultdict(dict), []
    for (cohort, key, f, end), rows in sorted(by.items()):
        regime = key.split('|')[1]
        fp = a.out / 'full' / ('%s.npz' % cohort)
        paths = [a.out / 'draws' / cohort / ('%s.npz' % r['task']) for r in sorted(rows, key=lambda r: r['draw'])]
        absent = [p.name for p in paths if not p.exists()] + ([] if fp.exists() else ['full/' + cohort])
        if absent:
            missing += absent
            continue
        if cohort not in fulls:
            fulls[cohort] = MAIN_A.load_npz(fp)['H_full']
        terms, ok = group_terms(fulls[cohort], [MAIN_A.load_npz(p) for p in paths], arms_for(regime))
        per[(cohort, key, f)][end] = dict(terms=terms, ok=int(ok.sum()))
    res = dict(study='progenitors_dev', n_missing=len(missing), missing=missing[:50], cohorts={}, families={})
    for (cohort, key, f), pe in sorted(per.items()):
        regime = key.split('|')[1]
        groups = sorted(pe)
        rd = {m: MAIN_A.cohort_reading(groups, pe, m) for m in arms_for(regime)}
        for m in arms_for(regime):
            rd[m]['error'] = float(np.mean([pe[g]['terms'][m]['c'].mean() + pe[g]['terms'][m]['n'].mean()
                                            for g in groups]))
        res['cohorts'].setdefault(key, {}).setdefault(f, {})[cohort] = rd
    for key, by_f in res['cohorts'].items():
        regime = key.split('|')[1]
        for f, rows in by_f.items():
            fr = {m: MAIN_A.family_reading({c: rows[c][m] for c in rows}, COHORTS) for m in arms_for(regime)}
            counting = fr['PLW']['counting']
            for m in arms_for(regime):
                if m != 'PLW':
                    fr[m]['vs_PLW'] = CORR_A.paired([rows[c][m]['e_S']['value'] - rows[c]['PLW']['e_S']['value']
                                                 for c in counting])
            res['families'].setdefault(key, {})[f] = fr
    res['decisions'] = decisions(res['families'])
    with open(a.json, 'w') as fh:
        json.dump(res, fh, indent=1, default=float)
    L = ['# progenitors_dev: summary', '', 'Missing outputs: %d.' % len(missing), '',
         'D1 (all-node arm for the test): %s; mean e_S at f = 0.2: %s.' % (
             res['decisions']['D1_arm'], {k: MAIN_A.fmt(v) for k, v in res['decisions']['D1_mean_e_S_at_0_2'].items()}),
         'D2 (cells for the test): %s.' % ', '.join(k for k, v in sorted(res['decisions']['D2_cells'].items()) if v),
         '']
    for key in ['%s|%s' % (d, rg) for d in POOL.DEFS for rg in POOL.REGIMES]:
        regime = key.split('|')[1]
        for f in ('0.5', '0.2', '0.05'):
            fr = res['families'].get(key, {}).get(f)
            if not fr:
                continue
            L += ['## %s, regime %s, f = %s (%d of %d cohorts count)' % (key.split('|')[0], regime, f,
                                                                          len(fr['PLW']['counting']), len(COHORTS)), '',
                  '| Arm | S mean | S upper | S | P upper | e_S minus PLW [95%] | reading |', '|---|---|---|---|---|---|---|']
            for m in arms_for(regime):
                r = fr[m]
                s, p, v = r.get('S', {}), r.get('P', {}), r.get('vs_PLW', {})
                ci = v.get('ci95') or [None, None]
                L.append('| %s | %s | %s | %s | %s | %s [%s, %s] | %s |' % (
                    m, MAIN_A.fmt(s.get('mean')), MAIN_A.fmt(s.get('upper')), s.get('outcome', '—'), MAIN_A.fmt(p.get('upper')),
                    MAIN_A.fmt(v.get('mean')), MAIN_A.fmt(ci[0]), MAIN_A.fmt(ci[1]), v.get('reading', '—')))
            L += ['', '| Cohort | guard | ' + ' | '.join('e_S %s' % m for m in arms_for(regime)) + ' |',
                  '|---|---|' + '---|' * len(arms_for(regime))]
            for c, rd in sorted(res['cohorts'][key][f].items()):
                L.append('| %s | %s | ' % (c, 'holds' if rd['PLW']['guard']['holds'] else 'fails')
                         + ' | '.join(MAIN_A.fmt(rd[m]['e_S']['value'], 3) for m in arms_for(regime)) + ' |')
            L.append('')
    a.md.write_text('\n'.join(L) + '\n')
    print('missing', len(missing), 'decisions', json.dumps(res['decisions']))


if __name__ == '__main__':
    main()
