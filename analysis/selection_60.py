"""Selection inside a gate on the atlas datasets, 60-cell lists."""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import selection_base_60 as SEL  # noqa: E402  (selection_base.py with 60-cell lists, the selection study with 60-cell lists)

COHORTS = ('blood_in_vitro', 'reprogramming_2', 'human_lung', 'mouse_marrow_2', 'cancer_persisters', 'zebrafish_brain', 'postnatal_forebrain', 'brain_organoid', 'lung_tumour', 'mouse_marrow_1', 'human_marrow', 'pancreas', 'lung_regeneration', 'hippocampus', 'muscle', 't_cells',)
DRAW_IDS = tuple(range(6, 12))


def unit_seed(cohort, regime, draw, master):
    h = hashlib.sha256(('selection|%s|%s|%d|%s' % (cohort, regime, draw, master)).encode()).digest()
    return int.from_bytes(h[:8], 'big')


def cmd_plan(a):
    import numpy as np
    rows = []
    for c in COHORTS:
        _, meta = SEL.load_sets(np, a.sets, c)
        for reg in SEL.REGIMES:
            for dr in DRAW_IDS:
                seed = unit_seed(c, reg, dr, a.master)
                for part in SEL.PARTS:
                    rows.append((SEL.task_id(c, reg, dr, part), c, meta['gate'], reg, dr, part, meta['n_cells'],
                                 meta['n_gate'], seed))
    with open(a.out, 'w') as fh:
        fh.write('task\tcohort\tgate\tregime\tdraw\tpart\tn_cells\tn_gate\tseed\n')
        for r in rows:
            fh.write('\t'.join(str(v) for v in r) + '\n')
    print('planned %d parts of %d draws in %d units' % (len(rows), len(rows) // len(SEL.PARTS),
                                                        len(COHORTS) * len(SEL.REGIMES)))


def configure():
    SEL.COHORTS = COHORTS
    SEL.unit_seed = unit_seed
    SEL.cmd_plan = cmd_plan


if __name__ == '__main__':
    configure()
    SEL.main()
