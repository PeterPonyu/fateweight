"""Tempered weights on the atlas datasets."""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tempering_base as TEMP

COHORTS = ('blood_in_vitro', 'reprogramming_2', 'human_lung', 'mouse_marrow_2', 'cancer_persisters', 'zebrafish_brain', 'postnatal_forebrain', 'brain_organoid', 'lung_tumour', 'mouse_marrow_1', 'human_marrow', 'pancreas', 'lung_regeneration', 'hippocampus', 'muscle', 't_cells',)
B = 200
FRACTIONS = (0.05,)
PARTS = {p: range(20 * k, 20 * k + 20) for k, p in enumerate('ABCDEFGHIJ')}


def unit_seed(cohort, end, f, draw, master):
    h = hashlib.sha256(('tempering|%s|%d|%s|%d|%s' % (cohort, end, TEMP.MAIN.ftag(f), draw, master)).encode()).digest()
    return int.from_bytes(h[:8], 'big')


def configure():
    TEMP.COHORTS = COHORTS
    TEMP.FRACTIONS = FRACTIONS
    TEMP.B = B
    TEMP.PARTS = PARTS
    TEMP.unit_seed = unit_seed


if __name__ == '__main__':
    configure()
    TEMP.main()
