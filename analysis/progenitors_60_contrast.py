"""Paired comparison of 60- and 15-cell lists for thinned progenitors."""
import argparse
import json
import math
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k15', type=Path, required=True)
    ap.add_argument('--k60', type=Path, required=True)
    ap.add_argument('--json', type=Path, required=True)
    ap.add_argument('--md', type=Path, required=True)
    a = ap.parse_args()
    from scipy.stats import t as tdist
    s15, s60 = json.load(open(a.k15)), json.load(open(a.k60))
    arm = s60['D1_arm']
    assert arm == s15['D1_arm'], 'the two runs read different arms'
    out = {}
    lines = ['# progenitors_60: 60-cell lists against 15-cell lists on the same draws (arm %s)' % arm, '',
             '| Cell | cohorts in both | mean e_S(K60) - e_S(K15) | 95% t interval | K15: e_S mean (upper), S | '
             'K60: e_S mean (upper), S |', '|---|---|---|---|---|---|']
    for cell in s60['cells']:
        c15, c60 = s15['cohorts'].get(cell, {}), s60['cohorts'][cell]
        both = sorted(k for k in c60 if k in c15 and c60[k][arm]['guard']['holds'] and c15[k][arm]['guard']['holds'])
        diffs = [c60[k][arm]['e_S']['value'] - c15[k][arm]['e_S']['value'] for k in both]
        n = len(diffs)
        rec = dict(cohorts=both, k=n, diffs=dict(zip(both, diffs)))
        if n >= 2:
            m = sum(diffs) / n
            sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / (n - 1))
            h = float(tdist.ppf(0.975, n - 1)) * sd / math.sqrt(n)
            rec.update(mean=m, sd=sd, ci95=[m - h, m + h])
        out[cell] = rec
        short = s15['cells'].get(cell, {}).get(arm, {}).get('S', {})
        long = s60['cells'][cell][arm]['S']
        fmt = lambda f: ('%.3f (%.3f), %s' % (f['mean'], f['upper'], f['outcome'])) if f.get('k') else 'not decided'
        lines.append('| %s | %d | %s | %s | %s | %s |' % (
            cell.replace('|', ' / '), n, ('%.3f' % rec['mean']) if 'mean' in rec else '-',
            ('[%.3f, %.3f]' % tuple(rec['ci95'])) if 'ci95' in rec else '-', fmt(short), fmt(long)))
    a.json.write_text(json.dumps(dict(arm=arm, cells=out), indent=1))
    a.md.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
