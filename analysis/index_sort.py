"""Simulated selection on recorded surface markers."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_study as MAIN
import selection_base as SEL

COHORTS = ('index_sort_mep', 'index_sort_lmpp')
REGIMES = ('MAR_rand', 'mat_+1.5', 'orth_1.5', 'facA_+1.5', 'facA_+3.0', 'facA_-1.5', 'facA_hard', 'facU_+1.5',
           'facU_+3.0')
DRAWS = 48
N_REF = (50, 100)
ROLES = ('facA', 'facU')

_draw_design = SEL.draw_design


def unit_seed(cohort, regime, draw, master):
    h = hashlib.sha256(('index_sort|%s|%s|%d|%s' % (cohort, regime, draw, master)).encode()).digest()
    return int.from_bytes(h[:8], 'big')


def draw_design(np, D, sets, r):
    """the selection study's design draw; in a recorded-channel regime, part C's covariate is the proxy channel."""
    dz = _draw_design(np, D, sets, r)
    axis = SEL.regime_spec(r['regime'])[0]
    if ('p_' + axis) in sets:
        dz['cov_noisy'] = np.asarray(sets['p_' + axis], dtype=np.float64)
    return dz


def configure():
    SEL.COHORTS = COHORTS
    SEL.REGIMES = REGIMES
    SEL.DRAWS = DRAWS
    SEL.N_REF = N_REF
    SEL.unit_seed = unit_seed
    SEL.draw_design = draw_design


def cmd_prep(a):
    """the selection study's axes for the gate, then the recorded channels' roles."""
    import numpy as np
    from scipy.stats import spearmanr
    SEL.cmd_prep(a)
    sets, meta = SEL.load_sets(np, a.sets, a.cohort)
    with np.load(Path(a.data_dir) / ('%s.npz' % a.cohort), allow_pickle=False) as z:
        facs = np.asarray(z['facs'], dtype=np.float64)
        names = [str(s) for s in z['facs_names']]
    G = sets['G'].astype(np.int64)
    F = facs[G]
    sd = F.std(axis=0)
    usable = [j for j in range(len(names)) if sd[j] > 0]
    Z = (F - F.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    rho = {names[j]: float(spearmanr(Z[:, j], sets['z_mat']).correlation) for j in usable}
    jA = max(usable, key=lambda j: abs(rho[names[j]]))
    jU = min(usable, key=lambda j: abs(rho[names[j]]))
    if jA == jU:
        raise SystemExit('one usable channel only')
    R = np.corrcoef(Z[:, usable], rowvar=False)

    def proxy(j):
        i = usable.index(j)
        k = max((u for u in range(len(usable)) if u != i), key=lambda u: abs(R[i, u]))
        return usable[k], float(R[i, k])

    roles = {}
    extra = {}
    for role, j in (('facA', jA), ('facU', jU)):
        pj, r_p = proxy(j)
        extra['z_' + role] = Z[:, j]
        extra['p_' + role] = Z[:, pj]
        roles[role] = dict(channel=names[j], rho_mat=rho[names[j]],
                           rho_orth=float(spearmanr(Z[:, j], sets['z_orth']).correlation),
                           proxy=names[pj], r_proxy=r_p)
    meta.update(index_sort=dict(channels_rho_mat=rho, roles=roles, n_usable=len(usable)))
    dest = SEL.sets_path(a.sets, a.cohort)

    def _w(p):
        with open(p, 'wb') as fh:
            np.savez(fh, meta=json.dumps(meta), **{k: v for k, v in sets.items()}, **extra)
    MAIN.write_atomic(dest, _w)
    print(json.dumps(meta['index_sort']))


def main():
    configure()
    if len(sys.argv) > 1 and sys.argv[1] == 'prep':
        ap = argparse.ArgumentParser()
        ap.add_argument('cmd')
        ap.add_argument('--cohort', required=True)
        ap.add_argument('--data-dir', required=True)
        ap.add_argument('--engine', default=__import__('os').environ.get('FW_ENGINE'))
        ap.add_argument('--sets', required=True)
        cmd_prep(ap.parse_args())
        return
    SEL.main()


if __name__ == '__main__':
    main()
