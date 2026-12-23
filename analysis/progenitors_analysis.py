"""Residual shift and criteria for thinned progenitors."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import corrections_analysis as CORR_A  # noqa: E402
import main_study_analysis as MAIN_A  # noqa: E402
import progenitors as POOLS  # noqa: E402
import progenitors_base as POOL  # noqa: E402
import progenitors_base_analysis as POOL_A  # noqa: E402

FAMILY = MAIN_A.FAMILIES['A']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tasks', type=Path, required=True)
    ap.add_argument('--decisions', type=Path, required=True)
    ap.add_argument('--json', type=Path, required=True)
    ap.add_argument('--md', type=Path, required=True)
    a = ap.parse_args()
    cells, arm = POOLS.carried(a.decisions)
    by = defaultdict(list)
    for r in POOL.read_tasks(a.tasks):
        by[(r['cohort'], '%s|%s|%s' % (r['defn'], r['regime'], POOL.MAIN.ftag(r['f'])), r['end'])].append(r)
    fulls, per, missing = {}, defaultdict(dict), []
    for (cohort, cell, end), rows in sorted(by.items()):
        regime = cell.split('|')[1]
        arms = (arm, 'T') if regime == 'IT' else (arm,)
        fp = a.out / 'full' / ('%s.npz' % cohort)
        paths = [a.out / 'draws' / cohort / ('%s.npz' % r['task']) for r in sorted(rows, key=lambda r: r['draw'])]
        absent = [p.name for p in paths if not p.exists()] + ([] if fp.exists() else ['full/' + cohort])
        if absent:
            missing += absent
            continue
        if cohort not in fulls:
            fulls[cohort] = MAIN_A.load_npz(fp)['H_full']
        terms, ok = POOL_A.group_terms(fulls[cohort], [MAIN_A.load_npz(p) for p in paths], arms)
        per[(cohort, cell)][end] = dict(terms=terms, ok=int(ok.sum()))
    res = dict(study='progenitors', D1_arm=arm, D2_cells=cells, n_missing=len(missing), missing=missing[:50],
               cohorts={}, cells={})
    for (cohort, cell), pe in sorted(per.items()):
        regime = cell.split('|')[1]
        arms = (arm, 'T') if regime == 'IT' else (arm,)
        groups = sorted(pe)
        rd = {m: MAIN_A.cohort_reading(groups, pe, m) for m in arms}
        for m in arms:
            rd[m]['error'] = float(np.mean([pe[g]['terms'][m]['c'].mean() + pe[g]['terms'][m]['n'].mean()
                                            for g in groups]))
        res['cohorts'].setdefault(cell, {})[cohort] = rd
    for cell in cells:
        rows = res['cohorts'].get(cell, {})
        regime = cell.split('|')[1]
        arms = (arm, 'T') if regime == 'IT' else (arm,)
        fr = {m: MAIN_A.family_reading({c: rows[c][m] for c in rows}, FAMILY) for m in arms}
        counting = fr[arm]['counting']
        fr['eligible'] = sorted(rows)
        fr['count_share_of_eligible'] = len(counting) / float(len(rows)) if rows else None
        if regime == 'IT':
            fr['T_minus_arm'] = CORR_A.paired([rows[c]['T']['e_S']['value'] - rows[c][arm]['e_S']['value']
                                           for c in counting])
        res['cells'][cell] = fr
    with open(a.json, 'w') as fh:
        json.dump(res, fh, indent=1, default=float)
    L = ['# progenitors: summary', '', 'Missing outputs: %d. Arm: %s.' % (len(missing), arm), '',
         '| Cell | counting (of 16; of eligible) | S mean | S upper | S | P upper | P | T: S | T minus arm [95%] |',
         '|---|---|---|---|---|---|---|---|---|']
    for cell in cells:
        fr = res['cells'][cell]
        r = fr[arm]
        s, p = r.get('S', {}), r.get('P', {})
        t = fr.get('T', {}).get('S', {}) if 'T' in fr else {}
        v = fr.get('T_minus_arm', {})
        ci = v.get('ci95') or [None, None]
        L.append('| %s | %d; %d of %d | %s | %s | %s | %s | %s | %s | %s [%s, %s] |' % (
            cell.replace('|', ', '), len(r['counting']), len(r['counting']), len(fr['eligible']), MAIN_A.fmt(s.get('mean')),
            MAIN_A.fmt(s.get('upper')), s.get('outcome', '—'), MAIN_A.fmt(p.get('upper')), p.get('outcome', '—'),
            t.get('outcome', '—') if t else '—', MAIN_A.fmt(v.get('mean')), MAIN_A.fmt(ci[0]), MAIN_A.fmt(ci[1])))
    a.md.write_text('\n'.join(L) + '\n')
    print('missing', len(missing), json.dumps({c: res['cells'][c][arm]['S'].get('outcome') for c in cells}))


if __name__ == '__main__':
    main()
