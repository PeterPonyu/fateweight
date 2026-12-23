"""Paired comparison of 60- and 15-cell lists in the main study."""
import argparse
import json
import math
from pathlib import Path

FAMILIES = dict(F=('blood_transplanted', 'blood_cytokine_culture', 'blood_lsk_culture', 'reprogramming', 'ventral_midbrain', 'cord_blood',), A=('blood_in_vitro', 'reprogramming_2', 'human_lung', 'mouse_marrow_2', 'cancer_persisters', 'zebrafish_brain', 'postnatal_forebrain', 'brain_organoid', 'lung_tumour', 'mouse_marrow_1', 'human_marrow', 'pancreas', 'lung_regeneration', 'hippocampus', 'muscle', 't_cells',))
FS = ('0.5', '0.2', '0.1', '0.05')


def t_interval(xs, tdist):
    n = len(xs)
    if n < 2:
        return None
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = float(tdist.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    return dict(mean=m, sd=sd, ci95=[m - h, m + h], k=n)


def median(xs):
    v = sorted(xs)
    n = len(v)
    if not n:
        return None
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def full_distance(np, p15, p60):
    with np.load(p15, allow_pickle=False) as a, np.load(p60, allow_pickle=False) as b:
        assert np.array_equal(a['scored'], b['scored']), 'scored rows differ'
        H15, H60 = np.asarray(a['H_full']), np.asarray(b['H_full'])
    assert H15.shape == H60.shape
    ok = np.isfinite(H15).all(1) & np.isfinite(H60).all(1)
    return float(((H60[ok] - H15[ok]) ** 2).sum(1).mean()), int(ok.sum()), int((~ok).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k15', type=Path, required=True)
    ap.add_argument('--k60', type=Path, required=True)
    ap.add_argument('--full15', type=Path, required=True)
    ap.add_argument('--full60', type=Path, required=True)
    ap.add_argument('--json', type=Path, required=True)
    ap.add_argument('--md', type=Path, required=True)
    a = ap.parse_args()
    import numpy as np
    from scipy.stats import t as tdist
    s15, s60 = json.load(open(a.k15)), json.load(open(a.k60))
    out = dict(contrast={}, full_effect={})
    L = ['# main_60: 60-cell lists against 15-cell lists on the same draws (GA-w)', '',
         '| Family | f | cohorts in both | lower with 60 | mean e_S(60) - e_S(15) [95% t] | median ratio (n; below 0.25) '
         '| GA excess shift 60/15: median (within 2x) | K15: S mean (upper), S; P | K60: S mean (upper), S; P |',
         '|---|---|---|---|---|---|---|---|---|']
    for fam, cohorts in FAMILIES.items():
        for f in FS:
            c15, c60 = s15['cohorts'][f], s60['cohorts'][f]
            both = [c for c in cohorts if c in c15 and c in c60
                    and c15[c]['guard']['holds'] and c60[c]['guard']['holds']]
            d = {c: c60[c]['e_S']['value'] - c15[c]['e_S']['value'] for c in both}
            r = {c: c60[c]['e_S']['value'] / c15[c]['e_S']['value'] for c in both if c15[c]['e_S']['value'] > 0}
            g = {}
            for c in cohorts:
                if c in c15 and c in c60:
                    x15 = c15[c]['guard']['C_GA'] - c15[c]['guard']['C_twin']
                    x60 = c60[c]['guard']['C_GA'] - c60[c]['guard']['C_twin']
                    if x15 > 0:
                        g[c] = x60 / x15
            rec = dict(cohorts=both, diffs=d, ratios=r, ga_excess_ratio=g,
                       lower=sum(1 for v in d.values() if v < 0),
                       paired=t_interval(list(d.values()), tdist),
                       median_ratio=median(list(r.values())), ratio_below_quarter=sum(1 for v in r.values() if v < 0.25),
                       ga_ratio_median=median(list(g.values())),
                       ga_within_2x=sum(1 for v in g.values() if 0.5 <= v <= 2.0), ga_n=len(g))
            out['contrast']['%s|%s' % (fam, f)] = rec
            fr15, fr60 = s15['families'][f][fam], s60['families'][f][fam]

            def outcome(fr):
                S, P = fr.get('S', {}), fr.get('P', {})
                if 'mean' not in S or S.get('mean') is None:
                    return S.get('outcome', 'not decided')
                return '%.3f (%.3f), %s; %s' % (S['mean'], S['upper'], S['outcome'], P.get('outcome', '-'))
            p = rec['paired']
            L.append('| %s | %s | %d | %d | %s | %s | %s | %s | %s |' % (
                fam, f, len(both), rec['lower'],
                ('%.4f [%.4f, %.4f]' % (p['mean'], p['ci95'][0], p['ci95'][1])) if p else '-',
                ('%.3f (%d; %d)' % (rec['median_ratio'], len(r), rec['ratio_below_quarter'])) if r else '-',
                ('%.2f (%d of %d)' % (rec['ga_ratio_median'], rec['ga_within_2x'], rec['ga_n'])) if g else '-',
                outcome(fr15), outcome(fr60)))
    L += ['', '## The list length\'s own effect on the unthinned answer (beside; decides nothing)', '',
          '| Cohort | D_K | GA excess shift, K15, f = 0.2 | D_K above it | GA excess shift, K15, f = 0.05 | D_K above it |',
          '|---|---|---|---|---|---|']
    above = {'0.2': 0, '0.05': 0}
    n_comp = {'0.2': 0, '0.05': 0}
    for fam, cohorts in FAMILIES.items():
        for c in cohorts:
            p15, p60 = a.full15 / ('%s.npz' % c), a.full60 / ('%s.npz' % c)
            if not (p15.exists() and p60.exists()):
                continue
            dk, n_ok, n_bad = full_distance(np, p15, p60)
            row = dict(D_K=dk, n_cells=n_ok, n_nonfinite=n_bad)
            cells = []
            for f in ('0.2', '0.05'):
                cc = s15['cohorts'][f].get(c)
                if cc is None:
                    cells += ['-', '-']
                    continue
                x = cc['guard']['C_GA'] - cc['guard']['C_twin']
                row['excess_K15_f%s' % f] = x
                row['D_K_above_f%s' % f] = bool(dk > x)
                above[f] += int(dk > x)
                n_comp[f] += 1
                cells += ['%.5f' % x, 'yes' if dk > x else 'no']
            out['full_effect'][c] = row
            L.append('| %s | %.5f | %s |' % (c, dk, ' | '.join(cells)))
    out['full_effect_counts'] = dict(above=above, compared=n_comp)
    L += ['', 'D_K above GA\'s excess shift: %d of %d cohorts at f = 0.2, %d of %d at f = 0.05.'
          % (above['0.2'], n_comp['0.2'], above['0.05'], n_comp['0.05'])]
    a.json.write_text(json.dumps(out, indent=1))
    a.md.write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
