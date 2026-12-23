"""Shift, noise, residual shift, noise cost, intervals and criteria of the main study. The other analyses import it."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

Z = 1.959963984540054
GUARD_FLOOR = 0.25
RULE_S = (0.25, 0.5)
RULE_P_UPPER = 1.0
COUNT_SHARE = 2.0 / 3.0
READ_F = 0.2
STRICT_BARS = dict(e_S_upper=0.10, q_upper=0.50)
FAMILIES = dict(F=('blood_transplanted', 'blood_cytokine_culture', 'blood_lsk_culture', 'reprogramming', 'ventral_midbrain', 'cord_blood',), A=('blood_in_vitro', 'reprogramming_2', 'human_lung', 'mouse_marrow_2', 'cancer_persisters', 'zebrafish_brain', 'postnatal_forebrain', 'brain_organoid', 'lung_tumour', 'mouse_marrow_1', 'human_marrow', 'pancreas', 'lung_regeneration', 'hippocampus', 'muscle', 't_cells',))
SOURCE = {'blood_transplanted': 'LARRY', 'blood_cytokine_culture': 'LARRY', 'blood_in_vitro': 'LARRY'}   # shared source (the shared rules); others are their own
ARMS = (('twin', 'H_twin'), ('GA', 'H_ga'), ('GA-w', 'H_gaw'), ('GA-wn', 'H_gawn'))


# ---------------------------------------------------------------- shared rules
def cell_terms(A, full, ok):
    R = A.shape[0]
    dev = A[:, ok] - full[None, ok]
    pairs = list(itertools.combinations(range(R), 2))
    c = np.mean([(dev[i] * dev[j]).sum(1) for i, j in pairs], axis=0)
    nz = np.mean([0.5 * ((A[i, ok] - A[j, ok]) ** 2).sum(1) for i, j in pairs], axis=0)
    return c, nz


def jack_pairs(A, full, ok):
    R = A.shape[0]
    dev = A[:, ok] - full[None, ok]
    pc = {(i, j): float((dev[i] * dev[j]).sum(1).mean()) for i, j in itertools.combinations(range(R), 2)}
    pn = {(i, j): float(0.5 * ((A[i, ok] - A[j, ok]) ** 2).sum(1).mean()) for i, j in itertools.combinations(range(R), 2)}
    C = [np.mean([v for (i, j), v in pc.items() if s not in (i, j)]) for s in range(R)]
    N = [np.mean([v for (i, j), v in pn.items() if s not in (i, j)]) for s in range(R)]
    return np.array(C), np.array(N), pc, pn


def ratio_stats(groups, per, num, den, has_boot=False):
    A = np.array([num(per[g]['terms'], 'point') for g in groups])
    Bv = np.array([den(per[g]['terms'], 'point') for g in groups])
    r = A.sum() / Bv.sum()
    var_d = 0.0
    for g in groups:
        t = per[g]['terms']
        R = len(t['GA']['Cj'])
        z = np.array([num(t, ('jack', s)) - r * den(t, ('jack', s)) for s in range(R)])
        var_d += (R - 1) / R * ((z - z.mean()) ** 2).sum()
    var_d /= Bv.sum() ** 2
    return float(r), 0.0, float(var_d)


def linear_stats(groups, per, fn, has_boot=False):
    pt = float(np.mean([fn(per[g]['terms'], 'point') for g in groups]))
    var_d = 0.0
    for g in groups:
        t = per[g]['terms']
        R = len(t['GA']['Cj'])
        z = np.array([fn(t, ('jack', s)) for s in range(R)])
        var_d += (R - 1) / R * ((z - z.mean()) ** 2).sum()
    var_d /= len(groups) ** 2
    return pt, 0.0, float(var_d)


def getter(est, what):
    def f(t, mode):
        x = t[est]
        if mode == 'point':
            return float(x['c'].mean() if what == 'C' else x['n'].mean())
        return float(x['Cj'][mode[1]] if what == 'C' else x['Nj'][mode[1]])
    return f


def interval(pt, var_c, var_d):
    se = float(np.sqrt(var_c + var_d))
    return dict(value=pt, se=se, se_draws=float(np.sqrt(var_d)), ci95=[pt - Z * se, pt + Z * se])
# ---------------------------------------------------------------- end of the shared rules


def t95(k):
    """One-sided 95% t quantile, k - 1 degrees of freedom."""
    from scipy.stats import t as tdist
    return float(tdist.ppf(0.95, k - 1))


def across(values):
    """Mean over cohorts and the one-sided 95% t upper limit (k - 1 degrees of freedom)."""
    v = np.asarray(values, dtype=float)
    k = len(v)
    if k < 2:
        return dict(k=k, mean=float(v.mean()) if k else None, upper=None)
    m = float(v.mean())
    return dict(k=k, mean=m, upper=m + t95(k) * float(v.std(ddof=1)) / math.sqrt(k), sd=float(v.std(ddof=1)))


def read_tasks(path):
    rows = []
    with open(path) as fh:
        head = fh.readline().rstrip('\n').split('\t')
        for line in fh:
            v = dict(zip(head, line.rstrip('\n').split('\t')))
            rows.append(v)
    return rows


def group_terms(full, draws):
    """draws: list of R npz dicts (sorted by draw). Returns terms per arm (c, n per cell; Cj, Nj) and the ok mask."""
    arms = [(a, k) for a, k in ARMS if all(k in d for d in draws)]
    mats = {a: np.stack([d[k] for d in draws]) for a, k in arms}
    ok = np.isfinite(full).all(1)
    for a in mats:
        ok &= np.isfinite(mats[a]).all(axis=(0, 2))
    terms = {}
    for a, M in mats.items():
        c, n = cell_terms(M, full, ok)
        Cj, Nj, _, _ = jack_pairs(M, full, ok)
        terms[a] = dict(c=c, n=n, Cj=Cj, Nj=Nj)
    return terms, ok


def cohort_reading(groups, per, arm='GA-w'):
    Cga, Ctw, Ce = getter('GA', 'C'), getter('twin', 'C'), getter(arm, 'C')
    Nga, Ne = getter('GA', 'N'), getter(arm, 'N')
    gap = interval(*linear_stats(groups, per, lambda t, m: Cga(t, m) - Ctw(t, m)))
    c_ga = float(np.mean([Cga(per[g]['terms'], 'point') for g in groups]))
    c_tw = float(np.mean([Ctw(per[g]['terms'], 'point') for g in groups]))
    c_e = float(np.mean([Ce(per[g]['terms'], 'point') for g in groups]))
    guard = dict(C_GA=c_ga, C_twin=c_tw, above_floor=gap, part1=bool(gap['ci95'][0] > 0),
                 part2=bool(c_tw <= GUARD_FLOOR * c_ga))
    guard['holds'] = guard['part1'] and guard['part2']
    eS = interval(*ratio_stats(groups, per, lambda t, m: Ce(t, m) - Ctw(t, m), lambda t, m: Cga(t, m) - Ctw(t, m)))
    q = interval(*ratio_stats(groups, per, lambda t, m: Ne(t, m) - Nga(t, m), lambda t, m: Cga(t, m) - Ce(t, m)))
    vs_unthinned = c_e / c_ga if c_ga > 0 else None
    return dict(guard=guard, e_S=eS, q=q, C_arm=c_e, C_arm_over_C_GA=vs_unthinned,
                N_GA=float(np.mean([Nga(per[g]['terms'], 'point') for g in groups])),
                N_arm=float(np.mean([Ne(per[g]['terms'], 'point') for g in groups])))


def family_reading(cohort_rows, cohorts):
    rows = {c: cohort_rows[c] for c in cohorts if c in cohort_rows}
    counting = [c for c in cohorts if c in rows and rows[c]['guard']['holds']]
    n_all = len(cohorts)
    share = len(counting) / float(n_all) if n_all else 0.0
    out = dict(cohorts=list(cohorts), present=sorted(rows), counting=counting, count_share=share,
               enough=bool(share >= COUNT_SHARE - 1e-12))
    if not counting:
        out.update(S=dict(outcome='no decision'), P=dict(outcome='not read'))
        return out
    s = across([rows[c]['e_S']['value'] for c in counting])
    s['holds'] = bool(out['enough'] and s['upper'] is not None and s['mean'] <= RULE_S[0] and s['upper'] < RULE_S[1])
    s['outcome'] = 'holds' if s['holds'] else ('no decision' if not out['enough'] or s['upper'] is None else 'fails')
    s['strict_bar_met'] = bool(s['upper'] is not None and s['upper'] < STRICT_BARS['e_S_upper'])
    p = across([rows[c]['q']['value'] for c in counting])
    if s['holds']:
        p['holds'] = bool(p['upper'] is not None and p['upper'] < RULE_P_UPPER)
        p['outcome'] = 'holds' if p['holds'] else 'fails'
    else:
        p['holds'] = False
        p['outcome'] = 'not read (S does not hold)'
    p['strict_bar_met'] = bool(p['upper'] is not None and p['upper'] < STRICT_BARS['q_upper'])
    out.update(S=s, P=p)
    loo = {}
    for src in sorted(set(SOURCE.get(c, c) for c in counting)):
        keep = [c for c in counting if SOURCE.get(c, c) != src]
        if len(keep) >= 2:
            loo[src] = dict(e_S=across([rows[c]['e_S']['value'] for c in keep]),
                            q=across([rows[c]['q']['value'] for c in keep]))
    out['leave_one_source_out'] = loo
    return out


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: np.asarray(z[k]) for k in z.files if k != 'meta'}
        d['meta'] = json.loads(str(z['meta']))
    return d


def cmd_summarise(a):
    out = Path(a.out)
    tasks = read_tasks(a.tasks)
    by = defaultdict(list)
    for r in tasks:
        by[(r['cohort'], int(r['pop']), float(r['f']))].append(r)
    fulls, per_f, missing = {}, defaultdict(dict), []
    for (cohort, pop, f), rows in sorted(by.items()):
        fp = out / 'full' / ('%s.npz' % cohort)
        if not fp.exists():
            missing.append('full/' + cohort)
            continue
        if cohort not in fulls:
            fulls[cohort] = load_npz(fp)['H_full']
        paths = [out / 'draws' / cohort / ('%s.npz' % r['task']) for r in sorted(rows, key=lambda r: int(r['draw']))]
        absent = [p.name for p in paths if not p.exists()]
        if absent:
            missing += absent
            continue
        draws = [load_npz(p) for p in paths]
        terms, ok = group_terms(fulls[cohort], draws)
        per_f[(cohort, f)][pop] = dict(terms=terms, ok=int(ok.sum()), n_scored=int(len(ok)),
                                       n_orig=draws[0]['meta']['n_orig'], n_keep=draws[0]['meta']['n_keep'])
    result = dict(study='main', missing=missing[:50], n_missing=len(missing), cohorts={}, families={})
    for (cohort, f), per in sorted(per_f.items()):
        groups = sorted(per)
        rd = cohort_reading(groups, per, 'GA-w')
        if all('GA-wn' in per[g]['terms'] for g in groups):
            rn = cohort_reading(groups, per, 'GA-wn')
            rd['nominal_beside'] = dict(e_S=rn['e_S'], q=rn['q'])
        rd['populations'] = {str(g): dict(n_orig=per[g]['n_orig'], n_keep=per[g]['n_keep'], ok=per[g]['ok'],
                                          C={a: float(per[g]['terms'][a]['c'].mean()) for a in per[g]['terms']},
                                          N={a: float(per[g]['terms'][a]['n'].mean()) for a in per[g]['terms']})
                             for g in groups}
        result['cohorts'].setdefault(ftag(f), {})[cohort] = rd
    for fk, rows in result['cohorts'].items():
        result['families'][fk] = {fam: family_reading(rows, cs) for fam, cs in FAMILIES.items()}
    with open(a.json, 'w') as fh:
        json.dump(result, fh, indent=1, default=float)
    write_md(result, a.md)
    print('missing %d; cohort readings %d' % (len(missing), sum(len(v) for v in result['cohorts'].values())))


def ftag(f):
    return '%g' % f


def fmt(x, d=4):
    return '—' if x is None else ('%.*f' % (d, x))


def write_md(result, path):
    L = ['# main (breadth) under main: summary', '',
         'Rules read at f = 0.2 (A, atlas; F, lineage tracing). Other f reported. Numbers from the records.', '']
    for fk in sorted(result['families'], key=float, reverse=True):
        L.append('## f = %s' % fk)
        L.append('')
        L.append('| Family | counting / all | S: mean e_S | S: upper | S | P: mean q | P: upper | P |')
        L.append('|---|---|---|---|---|---|---|---|')
        for fam, r in result['families'][fk].items():
            s, p = r.get('S', {}), r.get('P', {})
            L.append('| %s | %d / %d | %s | %s | %s | %s | %s | %s |' % (
                fam, len(r['counting']), len(r['cohorts']), fmt(s.get('mean')), fmt(s.get('upper')),
                s.get('outcome', '—'), fmt(p.get('mean')), fmt(p.get('upper')), p.get('outcome', '—')))
        L.append('')
        L.append('| Cohort | guard | C(GA) | C(twin) | e_S [95%] | q [95%] |')
        L.append('|---|---|---|---|---|---|')
        for c, rd in sorted(result['cohorts'][fk].items()):
            g = rd['guard']
            L.append('| %s | %s | %.3g | %.3g | %s [%s, %s] | %s [%s, %s] |' % (
                c, 'holds' if g['holds'] else 'fails', g['C_GA'], g['C_twin'], fmt(rd['e_S']['value']),
                fmt(rd['e_S']['ci95'][0]), fmt(rd['e_S']['ci95'][1]), fmt(rd['q']['value']),
                fmt(rd['q']['ci95'][0]), fmt(rd['q']['ci95'][1])))
        L.append('')
    with open(path, 'w') as fh:
        fh.write('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('summarise')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--tasks', type=Path, required=True)
    p.add_argument('--json', type=Path, required=True)
    p.add_argument('--md', type=Path, required=True)
    a = ap.parse_args()
    cmd_summarise(a)


if __name__ == '__main__':
    main()
