"""Thinned progenitors on the atlas datasets, 15-cell lists."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import progenitors_base as POOL

COHORTS = ('blood_in_vitro', 'reprogramming_2', 'human_lung', 'mouse_marrow_2', 'cancer_persisters', 'zebrafish_brain', 'postnatal_forebrain', 'brain_organoid', 'lung_tumour', 'mouse_marrow_1', 'human_marrow', 'pancreas', 'lung_regeneration', 'hippocampus', 'muscle', 't_cells',)
DRAWS = 12


def unit_seed(cohort, end, defn, regime, f, draw, master):
    msg = 'progenitors|%s|%d|%s|%s|%s|%d|%s' % (cohort, end, defn, regime, POOL.MAIN.ftag(f), draw, master)
    return int.from_bytes(hashlib.sha256(msg.encode('ascii')).digest()[:8], 'big')


def carried(decisions_path):
    d = json.load(open(decisions_path))
    d = d.get('decisions', d)
    cells = sorted(k for k, v in d['D2_cells'].items() if v)
    return cells, d['D1_arm']


def units(np, sets_dir, cells):
    """(cohort, end, defn, regime, f, n_cells, n_I, n_T) for every eligible unit of the carried cells."""
    want = set(cells)
    out = []
    for c in COHORTS:
        sets, meta = POOL.load_sets(np, sets_dir, c)
        for e in sets['ends'].tolist():
            n_T = meta['ends'][str(e)]['n_T']
            for defn in POOL.DEFS:
                n_I = meta['ends'][str(e)]['n_' + defn]
                for regime in POOL.REGIMES:
                    for f in POOL.FRACTIONS:
                        if '%s|%s|%s' % (defn, regime, POOL.MAIN.ftag(f)) not in want:
                            continue
                        need = POOL.MIN_CELLS_F005 if f == 0.05 else POOL.MIN_CELLS
                        if n_I < need or (regime == 'IT' and n_T < need):
                            continue
                        out.append((c, e, defn, regime, f, meta['n_cells'], n_I, n_T if regime == 'IT' else 0))
    return out


def cmd_cells(a):
    import numpy as np
    cells, arm = carried(a.decisions)
    us = units(np, a.sets, cells)
    print('D1 arm', arm)
    for cell in cells:
        cs = sorted({u[0] for u in us if '%s|%s|%s' % (u[2], u[3], POOL.MAIN.ftag(u[4])) == cell})
        print('%-14s eligible cohorts %2d of %d: %s' % (cell, len(cs), len(COHORTS), ' '.join(cs)))


def cmd_plan(a):
    import numpy as np
    cells, _ = carried(a.decisions)
    rows = []
    for (c, e, defn, regime, f, n, n_I, n_T) in units(np, a.sets, cells):
        for d in range(DRAWS):
            rows.append((POOL.task_id(c, e, defn, regime, f, d), c, e, defn, regime, POOL.MAIN.ftag(f), d, n, n_I, n_T,
                         unit_seed(c, e, defn, regime, f, d, a.master)))
    with open(a.out, 'w') as fh:
        fh.write('task\tcohort\tend\tdefn\tregime\tf\tdraw\tn_cells\tn_I\tn_T\tseed\n')
        for r in rows:
            fh.write('\t'.join(str(v) for v in r) + '\n')
    print('planned %d draws in %d units over %d cells' % (len(rows), len(rows) // DRAWS, len(cells)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--master', required=True)
    p.add_argument('--sets', required=True)
    p.add_argument('--decisions', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('cells')
    p.add_argument('--sets', required=True)
    p.add_argument('--decisions', required=True)
    a = ap.parse_args()
    dict(plan=cmd_plan, cells=cmd_cells)[a.cmd](a)


if __name__ == '__main__':
    main()
