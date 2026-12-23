"""Lists the samples of the new datasets and reads their results; the runs use the scripts of the other datasets. In its output, group A means the new datasets."""
import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_study as MAIN  # noqa: E402  (the shared rules)
import progenitors as POOLS  # noqa: E402  (the progenitor study)


def codes(path):
    return tuple(x.strip() for x in open(path) if x.strip())


def seed(msg):
    return int.from_bytes(hashlib.sha256(msg.encode('ascii')).digest()[:8], 'big')


def plan_breadth(a):
    import numpy as np
    rows = []
    for c in codes(a.codes):
        counts, n = MAIN.eligible(np, a.data_dir, c)
        for pop in sorted(counts):
            for f in MAIN.FRACTIONS:
                if f == 0.05 and counts[pop] < MAIN.MIN_CELLS_F005:
                    continue
                for d in range(a.draws):
                    rows.append((MAIN.task_id(c, pop, f, d), c, pop, MAIN.ftag(f), d, n, counts[pop],
                                 seed('main_new|%s|%d|%s|%d|%s' % (c, pop, MAIN.ftag(f), d, a.master))))
    with open(a.out, 'w') as fh:
        fh.write('task\tcohort\tpop\tf\tdraw\tn_cells\tn_pop\tseed\n')
        for r in rows:
            fh.write('\t'.join(str(v) for v in r) + '\n')
    print('breadth: %d draws in %d units on %d cohorts' % (len(rows), len(rows) // a.draws, len({r[1] for r in rows})))


def plan_progenitors(a):
    import numpy as np
    cells, _ = POOLS.carried(a.decisions)
    POOLS.COHORTS = codes(a.codes)
    POOL = POOLS.POOL
    rows = []
    for (c, e, defn, regime, f, n, n_I, n_T) in POOLS.units(np, a.sets, cells):
        for d in range(a.draws):
            rows.append((POOL.task_id(c, e, defn, regime, f, d), c, e, defn, regime, MAIN.ftag(f), d, n, n_I, n_T,
                         seed('progenitors_new|%s|%d|%s|%s|%s|%d|%s' % (c, e, defn, regime, MAIN.ftag(f), d, a.master))))
    with open(a.out, 'w') as fh:
        fh.write('task\tcohort\tend\tdefn\tregime\tf\tdraw\tn_cells\tn_I\tn_T\tseed\n')
        for r in rows:
            fh.write('\t'.join(str(v) for v in r) + '\n')
    print('progenitors: %d draws in %d units over %d cells' % (len(rows), len(rows) // a.draws, len(cells)))


def read(a):
    import main_study_analysis as MAIN_A
    H = codes(a.codes)
    if a.part == 'progenitors':
        import progenitors_analysis as A
        A.FAMILY = H
        sys.argv = [A.__file__, '--out', str(a.out), '--tasks', str(a.tasks), '--decisions', str(a.decisions), '--json', str(a.json), '--md', str(a.md)]
        A.main()
        return
    MAIN_A.FAMILIES = {'A': H}
    MAIN_A.SOURCE = {}
    if a.part == 'breadth':
        MAIN_A.cmd_summarise(a)
    else:
        import placement_analysis as A
        sys.argv = [A.__file__, '--out', str(a.out), '--tasks', str(a.tasks), '--json', str(a.json), '--md', str(a.md)]
        A.main()


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('plan-breadth')
    p.add_argument('--data-dir', type=Path, required=True)
    q = sp.add_parser('plan-progenitors')
    q.add_argument('--sets', required=True)
    q.add_argument('--decisions', required=True)
    for x in (p, q):
        x.add_argument('--master', required=True)
        x.add_argument('--codes', required=True)
        x.add_argument('--out', required=True)
        x.add_argument('--draws', type=int, default=12)
    r = sp.add_parser('read')
    r.add_argument('--part', choices=('breadth', 'weights', 'progenitors'), required=True)
    r.add_argument('--codes', required=True)
    r.add_argument('--decisions', type=Path)
    for k in ('out', 'tasks', 'json', 'md'):
        r.add_argument('--' + k, type=Path, required=True)
    a = ap.parse_args()
    {'plan-breadth': plan_breadth, 'plan-progenitors': plan_progenitors, 'read': read}[a.cmd](a)


if __name__ == '__main__':
    main()
