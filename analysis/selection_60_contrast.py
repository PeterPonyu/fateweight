"""60- against 15-cell lists for selection inside a gate, with and without the dataset that sets the means."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_study_analysis as MAIN_A  # noqa: E402  (the shared rules' family rule)
from corrections_60_contrast import paired  # noqa: E402  (the paired reading)

COHORTS = ('blood_in_vitro', 'reprogramming_2', 'human_lung', 'mouse_marrow_2', 'cancer_persisters', 'zebrafish_brain', 'postnatal_forebrain', 'brain_organoid', 'lung_tumour', 'mouse_marrow_1', 'human_marrow', 'pancreas', 'lung_regeneration', 'hippocampus', 'muscle', 't_cells',)
LEAVE_OUT = 'human_marrow'


def fam(rows, cohorts):
    return MAIN_A.family_reading({c: rows[c] for c in rows if c in cohorts}, cohorts)


def brief(fr):
    s = fr['S']
    return dict(outcome=s['outcome'], mean=s.get('mean'), upper=s.get('upper'), counting=len(fr['counting']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k15', required=True)
    ap.add_argument('--k60', required=True)
    ap.add_argument('--json', required=True)
    ap.add_argument('--md', required=True)
    a = ap.parse_args()
    r15, r60 = json.load(open(a.k15)), json.load(open(a.k60))
    worst = 0.0
    for run in (r15, r60):
        for reg, arms in run['families'].items():
            for arm, fr in arms.items():
                rows = {c: run['cohorts'][reg][c][arm] for c in run['cohorts'][reg] if arm in run['cohorts'][reg][c]}
                re = fam(rows, COHORTS)['S']
                for key in ('mean', 'upper'):
                    x, y = fr['S'].get(key), re.get(key)
                    if (x is None) != (y is None):
                        raise SystemExit('self-check: %s %s %s missing on one side' % (reg, arm, key))
                    if x is not None:
                        worst = max(worst, abs(x - y))
    if worst > 1e-12:
        raise SystemExit('self-check failed: %.3g' % worst)
    out = dict(self_check_max_abs=worst, leave_out=LEAVE_OUT, regimes={})
    L = ['# selection_60 against selection (60- against 15-cell lists, same draws)', '',
         'Self-check: family rule recomputed from the summary rows, max difference %.2g.' % worst, '',
         '| Regime | arm | k | mean e_S(60) - e_S(15) | 95% interval | lower with 60 | median ratio | S at 15 | S at 60 '
         '| S at 15, human_marrow out | S at 60, human_marrow out |', '|---|---|---|---|---|---|---|---|---|---|---|']
    fmt = lambda b: '%s %.3f (%.3f), %d' % (b['outcome'], b['mean'], b['upper'], b['counting']) \
        if b.get('mean') is not None and b.get('upper') is not None else '%s, %d' % (b['outcome'], b['counting'])
    for reg in r60['families']:
        out['regimes'][reg] = {}
        for arm in r60['families'][reg]:
            c15, c60 = r15['cohorts'][reg], r60['cohorts'][reg]
            both = [c for c in COHORTS if c in c15 and c in c60 and arm in c15[c] and arm in c60[c]
                    and c15[c][arm]['guard']['holds'] and c60[c][arm]['guard']['holds']]
            d = [c60[c][arm]['e_S']['value'] - c15[c][arm]['e_S']['value'] for c in both]
            ratio = [c60[c][arm]['e_S']['value'] / c15[c][arm]['e_S']['value'] for c in both
                     if c15[c][arm]['e_S']['value'] > 0]
            pr = paired(d)
            pr['median_ratio'] = float(np.median(ratio)) if ratio else None
            pr['cohorts'] = both
            no11 = tuple(c for c in COHORTS if c != LEAVE_OUT)
            rows15 = {c: c15[c][arm] for c in c15 if arm in c15[c]}
            rows60 = {c: c60[c][arm] for c in c60 if arm in c60[c]}
            rec = dict(paired=pr, S15=brief(r15['families'][reg][arm]), S60=brief(r60['families'][reg][arm]),
                       S15_left_out=brief(fam(rows15, no11)), S60_left_out=brief(fam(rows60, no11)))
            out['regimes'][reg][arm] = rec
            ci = pr.get('ci95')
            L.append('| %s | %s | %d | %s | %s | %d | %s | %s | %s | %s | %s |' % (
                reg, arm, pr['k'], '%.3f' % pr['mean'] if pr.get('mean') is not None else '-',
                '%.3f to %.3f' % tuple(ci) if ci else '-', pr['lower_with_60'],
                '%.3f' % pr['median_ratio'] if pr['median_ratio'] is not None else '-',
                fmt(rec['S15']), fmt(rec['S60']), fmt(rec['S15_left_out']), fmt(rec['S60_left_out'])))
    json.dump(out, open(a.json, 'w'), indent=1, default=float)
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('self-check %.2g; %d regimes written' % (worst, len(out['regimes'])))


if __name__ == '__main__':
    main()
