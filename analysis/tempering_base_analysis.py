"""Readings of the development run on tempered weights."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_study_analysis as MAIN_A  # noqa: E402
import tempering_base as TEMP  # noqa: E402

LAM_ARMS = ('l0', 'l25', 'l50', 'l75', 'l100')
RULES = ('rule_c', 'rule_p')
ARMS = LAM_ARMS + RULES
SHARE = 2.0 / 3.0


def msq(X):
    return float((X ** 2).sum(axis=-1).mean())


def pick(values):
    """Index of the least value; ties go to the larger index (larger lambda)."""
    best = None
    for k in range(len(values) - 1, -1, -1):
        if best is None or values[k] < values[best]:
            best = k
    return best


def rule_draw(obs, rep, full, f):
    """Both rules' lambda and the interval coverage at the corrected lambda and at lambda = 1, for one draw."""
    rep = rep.astype(np.float64)
    fpc = 1.0 - f
    one = len(TEMP.LAMBDAS) - 1
    V = [fpc * float(rep[:, k].var(axis=0, ddof=1).sum(axis=-1).mean()) for k in range(len(TEMP.LAMBDAS))]
    Vd = [fpc * float((rep[:, k] - rep[:, one]).var(axis=0, ddof=1).sum(axis=-1).mean())
          for k in range(len(TEMP.LAMBDAS))]
    Dd = [msq(obs[k] - obs[one]) for k in range(len(TEMP.LAMBDAS))]
    mse_p = [Dd[k] + V[k] for k in range(len(TEMP.LAMBDAS))]
    mse_c = [max(0.0, Dd[k] - Vd[k]) + V[k] for k in range(len(TEMP.LAMBDAS))]
    kp, kc = pick(mse_p), pick(mse_c)
    cov = {}
    for name, k in (('rule_c', kc), ('l100', one)):
        dev = rep[:, k] - rep[:, k].mean(axis=0)
        s = np.sqrt(fpc)
        lo = obs[k] - s * np.quantile(dev, 0.95, axis=0)
        hi = obs[k] - s * np.quantile(dev, 0.05, axis=0)
        inside = (full >= lo) & (full <= hi)
        cov[name] = dict(coverage=float(inside.mean()), mean_width=float((hi - lo).mean()))
    return dict(k_p=kp, k_c=kc, V=V, Vd=Vd, D=Dd, mse_p=mse_p, mse_c=mse_c, coverage=cov)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tasks', type=Path, required=True)
    ap.add_argument('--json', type=Path, required=True)
    ap.add_argument('--md', type=Path, required=True)
    a = ap.parse_args()
    by = defaultdict(lambda: defaultdict(list))
    for r in TEMP.read_tasks(a.tasks):
        by[(r['cohort'], MAIN_A.ftag(r['f']), r['end'])][r['draw']].append(r)
    fulls, per, units, missing = {}, defaultdict(dict), {}, []
    for (cohort, f, end), draws in sorted(by.items()):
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
        full = fulls[cohort]
        merged = []
        for d in sorted(paths):
            parts = [MAIN_A.load_npz(p) for p in paths[d]]
            A = next(z for z in parts if z['meta']['part'] == 'A')
            order = sorted(parts, key=lambda z: int(z['b'][0]))
            rep = np.concatenate([z['H_rep'] for z in order], axis=0)
            bs = np.concatenate([z['b'] for z in order])
            if not np.array_equal(bs, np.arange(TEMP.B)):
                raise SystemExit('replicates out of order in %s draw %d' % (cohort, d))
            merged.append(dict(twin=A['H_twin'], obs=A['H_obs'], rep=rep))
        ok = np.isfinite(full).all(1)
        for m in merged:
            ok &= np.isfinite(m['twin']).all(1) & np.isfinite(m['obs']).all(axis=(0, 2))
            ok &= np.isfinite(m['rep']).all(axis=(0, 1, 3))
        fv = float(f)
        rules = [rule_draw(m['obs'][:, ok], m['rep'][:, :, ok], full[ok], fv) for m in merged]
        arms = {'twin': np.stack([m['twin'] for m in merged]), 'GA': np.stack([m['obs'][0] for m in merged])}
        for k, name in enumerate(LAM_ARMS):
            arms[name] = np.stack([m['obs'][k] for m in merged])
        arms['rule_c'] = np.stack([m['obs'][rd['k_c']] for m, rd in zip(merged, rules)])
        arms['rule_p'] = np.stack([m['obs'][rd['k_p']] for m, rd in zip(merged, rules)])
        terms = {}
        for name, M in arms.items():
            c, n = MAIN_A.cell_terms(M, full, ok)
            Cj, Nj, _, _ = MAIN_A.jack_pairs(M, full, ok)
            terms[name] = dict(c=c, n=n, Cj=Cj, Nj=Nj)
        per[(cohort, f)][end] = dict(terms=terms, ok=int(ok.sum()))
        err = {name: float(np.mean([msq(arms[name][r][ok] - full[ok]) for r in range(len(merged))])) for name in ARMS}
        units['%s|%s|%d' % (cohort, f, end)] = dict(
            cohort=cohort, f=f, end=end, N_e=draws[sorted(draws)[0]][0]['n_e'], error=err,
            meets={rl: bool(err[rl] <= err['l0'] and err[rl] <= err['l100']) for rl in RULES},
            lambda_c=[TEMP.LAMBDAS[rd['k_c']] for rd in rules], lambda_p=[TEMP.LAMBDAS[rd['k_p']] for rd in rules],
            coverage={nm: float(np.mean([rd['coverage'][nm]['coverage'] for rd in rules])) for nm in ('rule_c', 'l100')},
            width={nm: float(np.mean([rd['coverage'][nm]['mean_width'] for rd in rules])) for nm in ('rule_c', 'l100')})
    res = dict(study='tempering_dev', n_missing=len(missing), missing=missing[:50], units=units, cohorts={},
               families={})
    for (cohort, f), pe in sorted(per.items()):
        groups = sorted(pe)
        rd = {m: MAIN_A.cohort_reading(groups, pe, m) for m in ARMS}
        res['cohorts'].setdefault(f, {})[cohort] = rd
    for f, rows in res['cohorts'].items():
        res['families'][f] = {m: MAIN_A.family_reading({c: rows[c][m] for c in rows}, TEMP.COHORTS) for m in ARMS}
    by_f = defaultdict(list)
    for u in units.values():
        by_f[u['f']].append(u)
    meets = {rl: sum(u['meets'][rl] for u in units.values()) for rl in RULES}
    d1 = 'rule_c' if meets['rule_c'] >= meets['rule_p'] else 'rule_p'
    d2 = {}
    for f, us in sorted(by_f.items()):
        k = sum(u['meets'][d1] for u in us)
        d2[f] = dict(units=len(us), meet=k, share=k / float(len(us)), criterion_met=bool(k >= SHARE * len(us) - 1e-12),
                     lambda_counts={str(l): sum((u['lambda_c'] if d1 == 'rule_c' else u['lambda_p']).count(l)
                                                for u in us) for l in TEMP.LAMBDAS},
                     coverage_rule=float(np.mean([u['coverage']['rule_c'] for u in us])),
                     coverage_l100=float(np.mean([u['coverage']['l100'] for u in us])))
    res['decisions'] = dict(D1_rule=d1, D1_units_meeting=meets, D2=d2)
    with open(a.json, 'w') as fh:
        json.dump(res, fh, indent=1, default=float)
    L = ['# tempering_dev: summary', '', 'Missing outputs: %d.' % len(missing), '',
         '- D1 (estimator carried): %s; units meeting the criterion: corrected %d, plug-in %d.' % (
             d1, meets['rule_c'], meets['rule_p'])]
    for f, d in sorted(d2.items()):
        L.append('- D2 at f = %s: %d of %d units (%.2f); criterion %s; lambda chosen %s; 90%% coverage %s (rule), '
                 '%s (lambda = 1).' % (f, d['meet'], d['units'], d['share'], 'met' if d['criterion_met'] else 'not met',
                                      d['lambda_counts'], MAIN_A.fmt(d['coverage_rule'], 3), MAIN_A.fmt(d['coverage_l100'], 3)))
    L.append('')
    for f in sorted(res['families']):
        fam = res['families'][f]
        L += ['## f = %s (%d of %d cohorts count)' % (f, len(fam['l100']['counting']), len(TEMP.COHORTS)), '',
              '| Arm | S mean | S upper | S | P upper |', '|---|---|---|---|---|']
        for m in ARMS:
            s, p = fam[m].get('S', {}), fam[m].get('P', {})
            L.append('| %s | %s | %s | %s | %s |' % (m, MAIN_A.fmt(s.get('mean')), MAIN_A.fmt(s.get('upper')),
                                                    s.get('outcome', '—'), MAIN_A.fmt(p.get('upper'))))
        L += ['', '| Unit | N_e | ' + ' | '.join('error %s' % m for m in ARMS) + ' | meets (c, p) | lambda (c) |'
              ' coverage (c, 1) |', '|---|---|' + '---|' * len(ARMS) + '---|---|---|']
        for key, u in sorted(units.items()):
            if u['f'] != f:
                continue
            L.append('| %s | %d | ' % (key, u['N_e']) + ' | '.join(MAIN_A.fmt(u['error'][m], 5) for m in ARMS)
                     + ' | %s, %s | %s | %s, %s |' % (u['meets']['rule_c'], u['meets']['rule_p'], u['lambda_c'],
                                                      MAIN_A.fmt(u['coverage']['rule_c'], 3),
                                                      MAIN_A.fmt(u['coverage']['l100'], 3)))
        L.append('')
    a.md.write_text('\n'.join(L) + '\n')
    print('missing', len(missing), 'D1', d1, 'D2', json.dumps({f: d['criterion_met'] for f, d in d2.items()}))


if __name__ == '__main__':
    main()
