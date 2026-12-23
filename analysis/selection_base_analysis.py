"""Readings of the development run on selection inside a gate."""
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
import selection_base as SEL  # noqa: E402

ARMS = ('gate', 'sg2x', 'sg3x', 'sg5x', 'sg2n', 'sg3n', 'sg5n', 'pl200', 'pg200', 'pl500', 'pg500', 'oracle')
TARGET = ('orth_1.5', 'orth_3.0', 'mat_+0.5', 'mat_+1.0', 'mat_+1.5', 'mat_+2.0', 'mat_+3.0', 'mat_-1.5', 'mat_-3.0')
RANDOM = ('MAR_rand', 'MAR_weak')
HARD = ('orth_hard', 'mat_hard_core')
D1_ORDER = ('sg2x', 'sg3x', 'sg5x')
D2_ORDER = ('pl200', 'pl500', 'pg200', 'pg500')
TIE = 0.01


def arms_for(regime):
    return ARMS if SEL.oracle_defined(regime) else tuple(a for a in ARMS if a != 'oracle')


def key(arm):
    return dict(twin='H_twin', GA='H_none').get(arm, 'H_' + arm)


def group_terms(full, draws, arms):
    mats = {a: np.stack([d[key(a)] for d in draws]) for a in ('twin', 'GA') + arms}
    ok = np.isfinite(full).all(1)
    for M in mats.values():
        ok &= np.isfinite(M).all(axis=(0, 2))
    terms = {}
    for a, M in mats.items():
        c, n = MAIN_A.cell_terms(M, full, ok)
        Cj, Nj, _, _ = MAIN_A.jack_pairs(M, full, ok)
        terms[a] = dict(c=c, n=n, Cj=Cj, Nj=Nj)
    return terms, ok


def rank(fam, order):
    rows = []
    for pos, arm in enumerate(order):
        rnd = all(fam.get(rg, {}).get(arm, {}).get('S', {}).get('outcome') == 'holds' for rg in RANDOM)
        holds = [rg for rg in TARGET if fam.get(rg, {}).get(arm, {}).get('S', {}).get('outcome') == 'holds']
        means = [fam[rg][arm]['S']['mean'] for rg in TARGET
                 if fam.get(rg, {}).get(arm, {}).get('S', {}).get('mean') is not None]
        med = float(np.median(means)) if means else None
        rows.append(dict(arm=arm, random_hold=rnd, n_target=len(holds), target_holds=holds, median_e_S=med,
                         order=pos))
    best = None
    for r in rows:
        if best is None:
            best = r
            continue
        a = (r['random_hold'], r['n_target'])
        b = (best['random_hold'], best['n_target'])
        if a > b:
            best = r
        elif a == b and r['median_e_S'] is not None and (
                best['median_e_S'] is None or r['median_e_S'] < best['median_e_S'] - TIE):
            best = r
    return best, rows


def decisions(fam):
    d1, r1 = rank(fam, D1_ORDER)
    d2, r2 = rank(fam, D2_ORDER)
    noisy = d1['arm'].replace('x', 'n')
    return dict(D1_arm=d1['arm'], D1_ranking=r1, D2_arm=d2['arm'], D2_ranking=r2,
                D3_subgate_claims=d1['target_holds'], D3_propensity_claims=d2['target_holds'],
                D1_noisy_counterpart=dict(arm=noisy, target_holds=[rg for rg in TARGET if fam.get(rg, {}).get(
                    noisy, {}).get('S', {}).get('outcome') == 'holds']))


def weight_diagnostics(metas, arm):
    vals = defaultdict(list)
    for m in metas:
        w = m.get('weights', {}).get(arm)
        if not w:
            continue
        nk = float(m['n_kept_gate'])
        vals['ess_share'].append(w['ess'] / nk)
        vals['max_ratio'].append(w['max_ratio'])
        vals['capped_share'].append(w['n_capped'] / nk)
        if 'empty_bins' in w:
            vals['empty_bins'].append(w['empty_bins'])
        if 'auc' in w:
            vals['auc'].append(w['auc'])
    return {k: float(np.median(v)) for k, v in vals.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tasks', type=Path, required=True)
    ap.add_argument('--json', type=Path, required=True)
    ap.add_argument('--md', type=Path, required=True)
    a = ap.parse_args()
    by = defaultdict(lambda: defaultdict(list))
    for r in SEL.read_tasks(a.tasks):
        by[(r['cohort'], r['regime'])][r['draw']].append(r)
    fulls, per, missing, metas = {}, {}, [], defaultdict(list)
    for (cohort, regime), draws in sorted(by.items()):
        fp = a.out / 'full' / ('%s.npz' % cohort)
        paths = {d: [a.out / 'draws' / cohort / ('%s.npz' % r['task']) for r in sorted(rows, key=lambda r: r['part'])]
                 for d, rows in draws.items()}
        absent = [p.name for d in sorted(paths) for p in paths[d] if not p.exists()]
        absent += [] if fp.exists() else ['full/' + cohort]
        if absent:
            missing += absent
            continue
        if cohort not in fulls:
            fulls[cohort] = MAIN_A.load_npz(fp)['H_full']
        merged = []
        for d in sorted(paths):
            m = {}
            for p in paths[d]:
                z = MAIN_A.load_npz(p)
                metas[(regime, z['meta']['part'])].append(z['meta'])
                m.update({k: v for k, v in z.items() if k.startswith('H_')})
            merged.append(m)
        gate = draws[sorted(draws)[0]][0]['gate']
        terms, ok = group_terms(fulls[cohort], merged, arms_for(regime))
        per[(cohort, regime)] = {gate: dict(terms=terms, ok=int(ok.sum()))}
    res = dict(study='selection_dev', n_missing=len(missing), missing=missing[:50], cohorts={}, families={},
               weights={})
    for (cohort, regime), pe in sorted(per.items()):
        groups = sorted(pe)
        rd = {m: MAIN_A.cohort_reading(groups, pe, m) for m in arms_for(regime)}
        for m in arms_for(regime):
            rd[m]['error'] = float(np.mean([pe[g]['terms'][m]['c'].mean() + pe[g]['terms'][m]['n'].mean()
                                            for g in groups]))
        res['cohorts'].setdefault(regime, {})[cohort] = rd
    for regime, rows in res['cohorts'].items():
        fr = {m: MAIN_A.family_reading({c: rows[c][m] for c in rows}, SEL.COHORTS) for m in arms_for(regime)}
        counting = fr['gate']['counting']
        for m in arms_for(regime):
            if m != 'gate':
                fr[m]['vs_gate'] = CORR_A.paired([rows[c][m]['e_S']['value'] - rows[c]['gate']['e_S']['value']
                                              for c in counting])
        res['families'][regime] = fr
        part_of = dict(gate='A', oracle='A', sg2x='B', sg3x='B', sg5x='B', sg2n='C', sg3n='C', sg5n='C')
        res['weights'][regime] = {m: weight_diagnostics(metas[(regime, part_of.get(m, 'D'))], m)
                                  for m in arms_for(regime)}
    res['decisions'] = decisions(res['families'])
    with open(a.json, 'w') as fh:
        json.dump(res, fh, indent=1, default=float)
    dc = res['decisions']
    L = ['# selection_dev: summary', '', 'Missing outputs: %d.' % len(missing), '',
         '- D1 (sub-gate arm): %s; holds S in target regimes %s.' % (dc['D1_arm'], ', '.join(dc['D3_subgate_claims'])
                                                                     or 'none'),
         '- D2 (propensity arm): %s; holds S in target regimes %s.' % (
             dc['D2_arm'], ', '.join(dc['D3_propensity_claims']) or 'none'),
         '- With the noisy covariate, %s holds S in %s.' % (dc['D1_noisy_counterpart']['arm'],
                                                            ', '.join(dc['D1_noisy_counterpart']['target_holds'])
                                                            or 'none'),
         '']
    for regime in SEL.REGIMES:
        fr = res['families'].get(regime)
        if not fr:
            continue
        L += ['## %s (%d of %d cohorts count)' % (regime, len(fr['gate']['counting']), len(SEL.COHORTS)), '',
              '| Arm | S mean | S upper | S | P upper | e_S minus gate [95%] | reading | ESS share | max w / gate w |'
              ' AUC |', '|---|---|---|---|---|---|---|---|---|---|']
        for m in arms_for(regime):
            r = fr[m]
            s, p, v = r.get('S', {}), r.get('P', {}), r.get('vs_gate', {})
            ci = v.get('ci95') or [None, None]
            w = res['weights'][regime].get(m, {})
            L.append('| %s | %s | %s | %s | %s | %s [%s, %s] | %s | %s | %s | %s |' % (
                m, MAIN_A.fmt(s.get('mean')), MAIN_A.fmt(s.get('upper')), s.get('outcome', '—'), MAIN_A.fmt(p.get('upper')),
                MAIN_A.fmt(v.get('mean')), MAIN_A.fmt(ci[0]), MAIN_A.fmt(ci[1]), v.get('reading', '—'),
                MAIN_A.fmt(w.get('ess_share'), 3), MAIN_A.fmt(w.get('max_ratio'), 2), MAIN_A.fmt(w.get('auc'), 3)))
        L += ['', '| Cohort | guard | ' + ' | '.join('e_S %s' % m for m in arms_for(regime)) + ' |',
              '|---|---|' + '---|' * len(arms_for(regime))]
        for c, rd in sorted(res['cohorts'][regime].items()):
            L.append('| %s | %s | ' % (c, 'holds' if rd['gate']['guard']['holds'] else 'fails')
                     + ' | '.join(MAIN_A.fmt(rd[m]['e_S']['value'], 3) for m in arms_for(regime)) + ' |')
        L.append('')
    a.md.write_text('\n'.join(L) + '\n')
    print('missing', len(missing), 'D1', dc['D1_arm'], 'D2', dc['D2_arm'])


if __name__ == '__main__':
    main()
