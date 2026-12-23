"""Placement with 60-cell lists: effect of tied distances between duplicate cells in one dataset."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import corrections_analysis as CORR_A

TOL = 1e-9
F_PRIMARY = '0.2'
LEFT_OUT = ('blood_transplanted',)


def census(view):
    per = {}
    for c in sorted(os.listdir(view / 'placement')):
        p = dict(draws=0, failing=0, none_max=0.0, PLW_max=0.0)
        for f in sorted((view / 'placement' / c).glob('*.npz')):
            zm = np.load(f, allow_pickle=False)
            z8 = np.load(view / 'draws' / c / f.name, allow_pickle=False)
            dn = float(np.nanmax(np.abs(zm['H_none'] - z8['H_ga'])))
            dp = float(np.nanmax(np.abs(zm['H_PLW'] - z8['H_gaw'])))
            p['draws'] += 1
            p['failing'] += int(dn > TOL or dp > TOL)
            p['none_max'] = max(p['none_max'], dn)
            p['PLW_max'] = max(p['PLW_max'], dp)
        per[c] = p
    return per


def contrasts(s, drop):
    out = {}
    for fam in ('F', 'A'):
        fr = s['families'][F_PRIMARY][fam]
        kept = [c for c in fr['GA-w']['counting'] if c not in drop]
        rows = s['cohorts'][F_PRIMARY]
        d = [rows[c]['LW']['e_S']['value'] - rows[c]['GA-w']['e_S']['value'] for c in kept]
        out[fam] = dict(counting=kept, LW_minus_GAw=CORR_A.paired(d))
    out['fires'] = bool(all(out[fam]['LW_minus_GAw']['ci95'][1] < 0 for fam in ('F', 'A')))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--view', type=Path, required=True)
    ap.add_argument('--summary', type=Path, required=True)
    ap.add_argument('--json', type=Path, required=True)
    ap.add_argument('--md', type=Path, required=True)
    a = ap.parse_args()
    s = json.load(open(a.summary))
    full = contrasts(s, ())
    for fam in ('F', 'A'):  # self-check: with nothing left out, the summary's own contrast
        mine, theirs = full[fam]['LW_minus_GAw'], s['families'][F_PRIMARY][fam]['LW']['vs_GA-w']
        assert abs(mine['mean'] - theirs['mean']) < 1e-12 and abs(mine['ci95'][1] - theirs['ci95'][1]) < 1e-12, fam
    out = contrasts(s, LEFT_OUT)
    per = census(a.view)
    res = dict(study='placement_60', tolerance=TOL, left_out=list(LEFT_OUT), census=per,
               failing_cohorts=sorted(c for c, p in per.items() if p['failing']),
               main=full, without_left_out=out,
               rule=dict(main=full['fires'], without_left_out=out['fires'],
                         reported=bool(full['fires'] and out['fires'])))
    with open(a.json, 'w') as fh:
        json.dump(res, fh, indent=1, default=float)

    def iv(v):
        return '%.3f [%.3f, %.3f]' % (v['mean'], v['ci95'][0], v['ci95'][1])
    L = ['# placement_60 study A1: checks per cohort and the decision rule without blood_transplanted', '',
         '| Cohort | draws | failing | none vs GA (largest) | PLW vs GA-w (largest) |', '|---|---|---|---|---|']
    for c, p in per.items():
        L.append('| %s | %d | %d | %.1e | %.1e |' % (c, p['draws'], p['failing'], p['none_max'], p['PLW_max']))
    L += ['', '| Reading (f = %s) | F: LW − GA-w [95%%] | A: LW − GA-w [95%%] | rule fires |' % F_PRIMARY,
          '|---|---|---|---|']
    for name, r in (('main', full), ('blood_transplanted left out of F', out)):
        L.append('| %s | %s (%d cohorts) | %s (%d cohorts) | %s |' % (
            name, iv(r['F']['LW_minus_GAw']), len(r['F']['counting']), iv(r['A']['LW_minus_GAw']),
            len(r['A']['counting']), 'yes' if r['fires'] else 'no'))
    L += ['', 'Reported: the rule fires only if it fires in both readings (%s).' % (
        'it does' if res['rule']['reported'] else 'it does not')]
    a.md.write_text('\n'.join(L) + '\n')
    print('failing cohorts %s; rule main %s, without %s' % (res['failing_cohorts'], full['fires'], out['fires']))


if __name__ == '__main__':
    main()
