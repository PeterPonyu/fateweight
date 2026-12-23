"""Lists the samples of the clonal study."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_study as MAIN  # noqa: E402

COHORTS = ('blood_transplanted', 'blood_cytokine_culture', 'blood_lsk_culture', 'reprogramming', 'ventral_midbrain', 'cord_blood', 'blood_in_vitro', 'reprogramming_2', 'cancer_persisters', 'stem_cell_transplant', 'mouse_marrow_2', 'zebrafish_brain', 'postnatal_forebrain', 'brain_organoid', 'neural_culture_1', 'neural_culture_2',)


def main():
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--master', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = []
    for c in COHORTS:
        counts, n = MAIN.eligible(np, a.data_dir, c)
        for pop in sorted(counts):
            for f in MAIN.FRACTIONS:
                if f == 0.05 and counts[pop] < MAIN.MIN_CELLS_F005:
                    continue
                for d in range(MAIN.DRAWS):
                    rows.append((MAIN.task_id(c, pop, f, d), c, pop, MAIN.ftag(f), d, n, counts[pop],
                                 MAIN.unit_seed(c, pop, f, d, a.master)))
    with open(a.out, 'w') as fh:
        fh.write('task\tcohort\tpop\tf\tdraw\tn_cells\tn_pop\tseed\n')
        for r in rows:
            fh.write('\t'.join(str(v) for v in r) + '\n')
    print('planned %d draws in %d units over %d cohorts' % (len(rows), len(rows) // MAIN.DRAWS,
                                                           len(set(r[1] for r in rows))))


if __name__ == '__main__':
    main()
