"""Residual shift on each representation and the change caused by exchanging one for another."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import main_study_analysis as MAIN_A  # noqa: E402

REPS = ('P', 'S', 'U')
FULL_KEY = dict(P='H_P', S='H_S', U='H_U')
MAIN = dict(P='PLW', S='PLW', U='LW')
NAMES = dict(P='PCA (50 weighted components)', S='scVI (10 latent dimensions)', U='UCE (frozen, 1,280 dimensions)')


def arms_of(r):
    a = (('twin', 'H_%s_twin' % r), ('GA', 'H_%s_ga' % r), ('LW', 'H_%s_lw' % r))
    return a + ((('PLW', 'H_%s_plw' % r),) if r != 'U' else ())


def t975(k):
    from scipy import stats
    return float(stats.t.ppf(0.975, k - 1))


def two_sided(values):
    v = np.asarray(values, dtype=float)
    k = len(v)
    if k < 2:
        return dict(k=k, mean=float(v.mean()) if k else None, ci95=None)
    m, sd = float(v.mean()), float(v.std(ddof=1))
    h = t975(k) * sd / math.sqrt(k)
    return dict(k=k, mean=m, sd=sd, ci95=[m - h, m + h])


def cell_sq(a, b, ok):
    """Mean over the scored cells kept by `ok` of the squared distance between two answers (summed over ends)."""
    d = a[ok] - b[ok]
    return float(np.mean(np.sum(d * d, axis=1)))


def merged(outs, name):
    """One record from every output folder that has it (P and S in one, U in another); None if none has it."""
    rec = None
    for out in outs:
        p = out / name
        if p.exists():
            z = MAIN_A.load_npz(p)
            if rec is None:
                rec = z
            else:
                rec.update({k: v for k, v in z.items() if k != 'meta'})
    return rec


def read_cohort(outs, cohort, rows):
    full = merged(outs, 'full_%s.npz' % cohort)
    if full is None:
        return None, ['full_%s' % cohort]
    names = ['%s.npz' % r['task'] for r in sorted(rows, key=lambda r: int(r['draw']))]
    draws = [merged(outs, n) for n in names]
    absent = [n for n, d in zip(names, draws) if d is None]
    if absent:
        return None, absent
    pop = int(rows[0]['pop'])
    res = dict(pop=pop, n_orig=draws[0]['meta']['n_orig'], n_keep=draws[0]['meta']['n_keep'], reps={})
    for r in REPS:
        keys = [k for _, k in arms_of(r)]
        if FULL_KEY[r] not in full or not all(k in d for d in draws for k in keys):
            continue
        MAIN_A.ARMS = arms_of(r)
        terms, ok = MAIN_A.group_terms(full[FULL_KEY[r]], draws)
        per = {pop: dict(terms=terms, ok=int(ok.sum()), n_scored=int(len(ok)))}
        rd = MAIN_A.cohort_reading([pop], per, MAIN[r])
        rd['ok'] = int(ok.sum())
        rd['n_scored'] = int(len(ok))
        rd['C'] = {a: float(terms[a]['c'].mean()) for a in terms}
        rd['N'] = {a: float(terms[a]['n'].mean()) for a in terms}
        if r != 'U':
            lw = MAIN_A.cohort_reading([pop], per, 'LW')
            rd['LW'] = dict(e_S=lw['e_S'], q=lw['q'])
            Clw, Cplw = MAIN_A.getter('LW', 'C'), MAIN_A.getter('PLW', 'C')
            Cga, Ctw = MAIN_A.getter('GA', 'C'), MAIN_A.getter('twin', 'C')
            rd['diff_LW_minus_PLW'] = MAIN_A.interval(*MAIN_A.ratio_stats(
                [pop], per, lambda t, m: Clw(t, m) - Cplw(t, m), lambda t, m: Cga(t, m) - Ctw(t, m)))
        if r == 'S' and 'H_S_fits' in full:
            fits = full['H_S_fits']
            v = np.var(fits[:, ok], axis=0, ddof=1).sum(axis=1)
            rd['full_fit_spread'] = dict(per_fit=float(v.mean()), of_the_mean=float(v.mean()) / fits.shape[0])
        res['reps'][r] = rd
    present = [r for r in REPS if FULL_KEY[r] in full]
    okall = np.ones(full[FULL_KEY[present[0]]].shape[0], dtype=bool) if present else np.zeros(0, dtype=bool)
    for r in present:
        okall &= np.isfinite(full[FULL_KEY[r]]).all(1)
    res['unthinned_disagreement'] = {'%s-%s' % (a, b): cell_sq(full[FULL_KEY[a]], full[FULL_KEY[b]], okall)
                                     for i, a in enumerate(present) for b in present[i + 1:]}
    return res, []


def cmd_summarise(a):
    outs = [Path(p) for p in a.out]
    tasks = MAIN_A.read_tasks(a.tasks)
    by = defaultdict(list)
    for r in tasks:
        by[r['cohort']].append(r)
    cohorts = sorted(by)
    result = dict(study='representations', cohorts_planned=cohorts, cohorts={}, families={}, main_contrast={},
                  missing=[])
    for c in cohorts:
        res, miss = read_cohort(outs, c, by[c])
        result['missing'] += miss
        if res is not None:
            result['cohorts'][c] = res
    for r in REPS:
        rows = {c: v['reps'][r] for c, v in result['cohorts'].items() if r in v['reps']}
        if not rows:
            continue
        result['families'][r] = MAIN_A.family_reading(rows, cohorts)
        if r != 'U':
            counting = result['families'][r]['counting']
            result['main_contrast'][r] = dict(
                cohorts=counting,
                diff_LW_minus_PLW=two_sided([rows[c]['diff_LW_minus_PLW']['value'] for c in counting]),
                LW_rules=MAIN_A.family_reading({c: dict(rows[c], e_S=rows[c]['LW']['e_S'], q=rows[c]['LW']['q'])
                                            for c in rows}, cohorts))
    result['n_missing'] = len(result['missing'])
    result['missing'] = result['missing'][:50]
    with open(a.json, 'w') as fh:
        json.dump(result, fh, indent=1, default=float)
    write_md(result, a.md)
    print('missing %d; cohorts read %d' % (result['n_missing'], len(result['cohorts'])))


def fmt(x, d=4):
    return '—' if x is None else ('%.*f' % (d, x))


def ci(iv, d=3):
    return '%s [%s, %s]' % (fmt(iv['value'], d), fmt(iv['ci95'][0], d), fmt(iv['ci95'][1], d))


def write_md(result, path):
    L = ['# representations under representations: summary', '',
         'f = 0.2, draws 0–5 of main, one terminal population per cohort. Each representation is read against its own '
         'unthinned answer. Numbers from the records.', '']
    L += ['## Rules per representation (fully weighted arm)', '',
          '| Representation | arm | counting / planned | S: mean e_S | S: upper | S | P: mean q | P: upper | P |',
          '|---|---|---|---|---|---|---|---|---|']
    for r, fam in result['families'].items():
        s, p = fam.get('S', {}), fam.get('P', {})
        L.append('| %s | %s | %d / %d | %s | %s | %s | %s | %s | %s |' % (
            NAMES[r], MAIN[r], len(fam['counting']), len(fam['cohorts']), fmt(s.get('mean')), fmt(s.get('upper')),
            s.get('outcome', '—'), fmt(p.get('mean')), fmt(p.get('upper')), p.get('outcome', '—')))
    L += ['', '## Weighting the representation (main contrast)', '',
          '| Representation | cohorts | mean e_S(LW) − e_S(PLW) | 95% t interval | LW alone: S |',
          '|---|---|---|---|---|']
    for r, mc in result['main_contrast'].items():
        d = mc['diff_LW_minus_PLW']
        iv = '—' if d.get('ci95') is None else '[%s, %s]' % (fmt(d['ci95'][0]), fmt(d['ci95'][1]))
        L.append('| %s | %d | %s | %s | %s |' % (NAMES[r], d['k'], fmt(d.get('mean')), iv,
                                               mc['LW_rules'].get('S', {}).get('outcome', '—')))
    for r in REPS:
        rows = [(c, v['reps'][r]) for c, v in sorted(result['cohorts'].items()) if r in v['reps']]
        if not rows:
            continue
        L += ['', '## %s' % NAMES[r], '']
        if r == 'U':
            L += ['| Cohort | guard | C(GA) | C(twin) | e_S LW [95%] | q LW [95%] |', '|---|---|---|---|---|---|']
            for c, d in rows:
                L.append('| %s | %s | %s | %s | %s | %s |' % (
                    c, 'holds' if d['guard']['holds'] else 'fails', fmt(d['guard']['C_GA']),
                    fmt(d['guard']['C_twin']), ci(d['e_S']), ci(d['q'])))
        else:
            L += ['| Cohort | guard | C(GA) | C(twin) | e_S PLW [95%] | e_S LW [95%] | LW − PLW [95%] | q PLW [95%] |',
                  '|---|---|---|---|---|---|---|---|']
            for c, d in rows:
                L.append('| %s | %s | %s | %s | %s | %s | %s | %s |' % (
                    c, 'holds' if d['guard']['holds'] else 'fails', fmt(d['guard']['C_GA']),
                    fmt(d['guard']['C_twin']), ci(d['e_S']), ci(d['LW']['e_S']), ci(d['diff_LW_minus_PLW']),
                    ci(d['q'])))
        if r == 'S':
            L += ['', 'Spread of the three scVI full fits (variance of their mean, summed over ends, per scored cell):',
                  '', '| Cohort | of the mean | C(twin) | C(GA) |', '|---|---|---|---|']
            for c, d in rows:
                fs = d.get('full_fit_spread', {})
                L.append('| %s | %s | %s | %s |' % (c, fmt(fs.get('of_the_mean'), 5), fmt(d['guard']['C_twin'], 5),
                                                    fmt(d['guard']['C_GA'], 5)))
    L += ['', '## Unthinned answers: disagreement between representations', '',
          '| Cohort | pair | mean squared distance per scored cell |', '|---|---|---|']
    for c, v in sorted(result['cohorts'].items()):
        for pr, x in v['unthinned_disagreement'].items():
            L.append('| %s | %s | %s |' % (c, pr, fmt(x, 5)))
    L += ['', 'Missing outputs: %d.' % result['n_missing'], '']
    Path(path).write_text('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('summarise')
    s.add_argument('--out', required=True, nargs='+', help='output folders (P and S; U), merged per record')
    s.add_argument('--tasks', required=True)
    s.add_argument('--json', required=True)
    s.add_argument('--md', required=True)
    a = ap.parse_args()
    return dict(summarise=cmd_summarise)[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
