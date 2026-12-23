"""Residual shift, noise cost and criteria for every wrong rate, and the factor that each group tolerates."""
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
import rate_errors as RATE  # noqa: E402

TAGS = [t for t, _ in RATE.FACTORS]
VAL = dict(RATE.FACTORS)
MAIN_A.ARMS = (('twin', 'H_twin'), ('GA', 'H_ga'), ('GA-w', 'H_gaw')) + tuple(('c' + t, 'H_c' + t) for t in TAGS)
FAM = dict(MAIN_A.FAMILIES, new=('circulating_cd34_pos', 'retinal_organoid', 'mammary_gland', 'ileum', 'thymic_organoid', 'fetal_lung', 'fetal_kidney', 'zebrafish_blood', 'airway_culture', 'cerebellum', 'cortex_slices',))
STEPS = (('1.25', '0.8'), ('1.5', '0.667'), ('2', '0.5'), ('3', '0.333'))


def tolerated(fam_rows):
    """The largest factor for which rule S holds in both directions, and at every smaller factor too."""
    best = 1.0
    for up, dn in STEPS:
        if not all(fam_rows.get(t, {}).get('S', {}).get('outcome') == 'holds' for t in (up, dn)):
            break
        best = VAL[up]
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, choices=(15, 60), required=True)
    for x in ('rates', 'base', 'tasks', 'json', 'md'):
        ap.add_argument('--' + x, type=Path, required=True)
    ap.add_argument('--families', required=True)
    ap.add_argument('--codes', help='comma list: the new datasets')
    a = ap.parse_args()
    fams = a.families.split(',')
    if a.codes:
        FAM['new'] = tuple(a.codes.split(','))
    by = defaultdict(list)
    for r in MAIN_A.read_tasks(a.tasks):
        if RATE.group(r['cohort']) in fams and float(r['f']) in RATE.F_USED[RATE.group(r['cohort'])]:
            by[(r['cohort'], int(r['pop']), float(r['f']))].append(r)
    fulls, per_f, missing, check = {}, defaultdict(dict), [], []
    for (c, pop, f), rows in sorted(by.items()):
        rows.sort(key=lambda r: int(r['draw']))
        pa = [a.base / 'draws' / c / (r['task'] + '.npz') for r in rows]
        pb = [a.rates / ('k%d' % a.k) / 'draws' / c / (r['task'] + '.npz') for r in rows]
        lost = [p.name for p in pa + pb if not p.exists()]
        if lost:
            missing += lost
            continue
        if c not in fulls:
            fulls[c] = MAIN_A.load_npz(a.base / 'full' / (c + '.npz'))['H_full']
        draws = []
        for x, y in zip(pa, pb):
            u, v = MAIN_A.load_npz(x), MAIN_A.load_npz(y)
            assert u['meta']['n_keep'] == v['meta']['n_keep'] and u['meta']['w_exact'] == v['meta']['w_exact'], x
            if 'H_c1' in v:
                same_nan = np.array_equal(np.isnan(v['H_c1']), np.isnan(u['H_gaw']))
                check.append((float(np.nanmax(np.abs(v['H_c1'] - u['H_gaw']))) if same_nan else math.inf, x.stem))
            draws.append({**u, **{h: z.astype(np.float64) for h, z in v.items() if h != 'meta'}, 'meta': u['meta']})
        terms, ok = MAIN_A.group_terms(fulls[c], draws)
        per_f[(c, f)][pop] = dict(terms=terms, ok=int(ok.sum()))
    res = dict(study='rate_errors', k=a.k, n_missing=len(missing), missing=missing[:20], check_max=max(check)[0] if check else None,
               check_above_1e6=[t for d, t in check if d > 1e-6], n_checked=len(check), readings={}, tolerated={})
    arms = ['GA-w'] + ['c' + t for t in TAGS]
    for f in sorted({x[1] for x in per_f}, reverse=True):
        for fam in fams:
            fr = {}
            for arm in arms:
                rows = {}
                for (c, g), per in per_f.items():
                    if g == f and RATE.group(c) == fam and all(arm in per[p]['terms'] for p in per):
                        rows[c] = MAIN_A.cohort_reading(sorted(per), per, arm)
                if rows:
                    fr[arm[1:] if arm[0] == 'c' else '1'] = dict(MAIN_A.family_reading(rows, FAM[fam]),
                                                                 cohorts_eS={c: rows[c]['e_S']['value'] for c in rows},
                                                                 cohorts_q={c: rows[c]['q']['value'] for c in rows})
            if not fr:
                continue
            key = '%s|%g' % (fam, f)
            res['readings'][key] = fr
            res['tolerated'][key] = tolerated(fr)
    a.json.write_text(json.dumps(res, indent=1, default=float) + '\n')
    fm = MAIN_A.fmt
    L = ['# rate_errors with %d-cell lists' % a.k, '', 'Missing files: %d. Exact weight recomputed on %d draws: largest difference %s; above 1e-6: %s.'
         % (len(missing), len(check), res['check_max'], res['check_above_1e6'] or 'none'), '']
    for key, fr in res['readings'].items():
        fam, f = key.split('|')
        L += ['## Family %s, f = %s: tolerated factor %g' % (fam, f, res['tolerated'][key]), '',
              '| Recorded rate / true rate | Counting | Mean e_S | Upper | S | Mean q | Upper | P |', '|---|---|---|---|---|---|---|---|']
        for t in sorted(fr, key=lambda t: 1.0 if t == '1' else VAL[t]):
            s, p = fr[t].get('S', {}), fr[t].get('P', {})
            L.append('| %s | %d / %d | %s | %s | %s | %s | %s | %s |' % (
                t, len(fr[t]['counting']), len(fr[t]['cohorts']), fm(s.get('mean'), 3), fm(s.get('upper'), 3), s.get('outcome'),
                fm(p.get('mean'), 3), fm(p.get('upper'), 3), p.get('outcome')))
        L.append('')
    a.md.write_text('\n'.join(L) + '\n')
    print('missing %d; checked %d, largest %s' % (len(missing), len(check), res['check_max']))


if __name__ == '__main__':
    main()
