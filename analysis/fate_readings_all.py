"""Share of fate readings changed by weighting and by list length in 16 sorted libraries."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fate_readings as READ

LIBS = ['cancer_persisters', 'marrow_lin_neg', 'marrow_cd34_pos', 'mouse_marrow_kit_pos', 'fetal_liver_4', 'fetal_liver_3', 'fetal_liver_1', 'fetal_liver_2', 'crypt_lineage', 'fetal_marrow_1', 'fetal_marrow_2', 'fetal_marrow_3', 'fetal_marrow_4', 'fetal_marrow_5', 'fetal_marrow_6', 'fetal_marrow_7']


def dominant(d, lib, L):
    U = READ.load_H(d, lib, L, 'est', 'unweighted')
    W = READ.load_H(d, lib, L, 'est', 'max1_hc')
    HT = np.stack([READ.load_H(d, lib, L, 'tgt', r) for r in range(READ.N_TARGETS)])
    _, m = READ.modal(HT.argmax(axis=2), HT, U.shape[1])
    return U.argmax(axis=1), W.argmax(axis=1), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sorted-out', required=True)
    ap.add_argument('--names', required=True)
    ap.add_argument('--json', type=Path, required=True)
    ap.add_argument('--md', type=Path, required=True)
    a = ap.parse_args()
    names = {k: v.get('name', k) for k, v in json.load(open(a.names))['libraries'].items()}
    rows = {}
    for lib in LIBS:
        u15, w15, m15 = dominant(a.sorted_out, lib, 15)
        u60, w60, m60 = dominant(a.sorted_out, lib, 60)
        f = lambda x, y: float((x != y).mean())
        g = lambda x, y: float((x == y).mean())
        rows[lib] = dict(name=names.get(lib, lib), n=int(len(u15)), w15=f(u15, w15), w60=f(u60, w60),
                         kU=f(u15, u60), kW=f(w15, w60), kT=f(m15, m60),
                         aU15=g(u15, m15), aW15=g(w15, m15), aU60=g(u60, m60), aW60=g(w60, m60))
    R = list(rows.values())
    med = lambda k: float(np.median([r[k] for r in R]))
    summ = dict(n_libraries=len(R),
                kW_gt_w15=sum(r['kW'] > r['w15'] for r in R), kW_gt_w60=sum(r['kW'] > r['w60'] for r in R),
                kT_gt_w15=sum(r['kT'] > r['w15'] for r in R),
                aW_ge_aU_15=sum(r['aW15'] >= r['aU15'] for r in R), aW_ge_aU_60=sum(r['aW60'] >= r['aU60'] for r in R),
                medians={k: med(k) for k in ('w15', 'w60', 'kU', 'kW', 'kT')})
    a.json.write_text(json.dumps(dict(study='fate_readings', libraries=rows, summary=summ), indent=1))
    md = ['# fate_readings-A1: list length against weighting, sorted\'s 16 libraries (fate_readings)', '',
          '| Library | cells | weighting changes: L15 | L60 | list-length changes: U | W | native mode | '
          'agreement with native mode, L15: U, W | L60: U, W |', '|---|---|---|---|---|---|---|---|---|']
    for lib, r in rows.items():
        md.append('| %s %s | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f, %.3f | %.3f, %.3f |' % (
            lib, r['name'], r['n'], r['w15'], r['w60'], r['kU'], r['kW'], r['kT'], r['aU15'], r['aW15'], r['aU60'], r['aW60']))
    md += ['', '- List length changes more W readings than weighting does at L15 in %d of %d libraries, and at L60 in %d.' % (
        summ['kW_gt_w15'], len(R), summ['kW_gt_w60']),
        '- The native mode itself changes with list length more than weighting changes at L15 in %d.' % summ['kT_gt_w15'],
        '- W agrees with the native mode at least as often as U in %d libraries at L15 and %d at L60.' % (
            summ['aW_ge_aU_15'], summ['aW_ge_aU_60']),
        '- Medians: %s.' % ', '.join('%s %.3f' % (k, v) for k, v in summ['medians'].items())]
    a.md.write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
