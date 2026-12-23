"""Most likely fate of every scored cell in two sorted libraries, with and without weights."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

LIBS = {'fetal_liver_2': dict(name='Fetal liver 2', fates=['Erythroid', 'Myeloid', 'Lymphoid', 'Megakaryocyte', 'Mast']),
        'fetal_marrow_1': dict(name='Fetal marrow 1', fates=None)}
LENGTHS = (15, 60)
N_TARGETS = 48
SETTLED = 0.8
MIN_FLIP = 20
N_PERM = 10000
MARKERS = {'Erythroid': ['GATA1', 'KLF1', 'TFRC', 'CA1', 'APOC1'],
           'Myeloid': ['MPO', 'ELANE', 'AZU1', 'LYZ', 'CEBPA'],
           'Lymphoid': ['DNTT', 'CD79A', 'VPREB1', 'IGLL1', 'IL7R'],
           'Megakaryocyte': ['ITGA2B', 'PF4', 'GP9', 'VWF', 'PLEK'],
           'Mast': ['TPSAB1', 'CPA3', 'HDC', 'MS4A2']}


def load_H(d, lib, L, kind, idx):
    z = np.load(Path(d) / ('sorted_%s_L%d_%s_%s.npz' % (lib, L, kind, idx)), allow_pickle=False)
    H = z['H_ev'].astype(np.float64)
    meta = json.loads(str(z['meta']))
    assert meta['lib'] == lib and int(meta['L']) == L and meta['kind'] == kind and str(meta['idx']) == str(idx)
    assert meta['finite'] and H.shape[0] == meta['n_eval'], meta
    return H


def modal(dT, HT, K):
    """Modal fate per cell over target draws: largest share, then larger mean probability, then lower index."""
    n = dT.shape[1]
    pi = np.stack([(dT == k).mean(axis=0) for k in range(K)], axis=1)
    hbar = HT.mean(axis=0)
    m = np.empty(n, dtype=np.int64)
    for i in range(n):
        best = np.flatnonzero(pi[i] == pi[i].max())
        if len(best) > 1:
            hb = hbar[i, best]
            best = best[hb == hb.max()]
        m[i] = best[0]
    return pi, m


def shares(d, K):
    return [float((d == k).mean()) for k in range(K)]


def readouts(U, W, HT, mask=None):
    K = U.shape[1]
    dU, dW = U.argmax(axis=1), W.argmax(axis=1)
    dT = HT.argmax(axis=2)
    pi, m = modal(dT, HT, K)
    if mask is not None:
        U, W, HT, dU, dW, pi, m = U[mask], W[mask], HT[:, mask], dU[mask], dW[mask], pi[mask], m[mask]
    n = len(dU)
    flip = dW != dU
    settled = pi[np.arange(n), m] >= SETTLED
    fm = np.zeros((K, K), dtype=int)
    for a, b in zip(dU, dW):
        fm[a, b] += 1
    agree = lambda d, sel: (float((d[sel] == m[sel]).mean()) if sel.any() else None)
    return dict(n=n, n_flip=int(flip.sum()), flip_share=float(flip.mean()) if n else None,
                flip_matrix=fm.tolist(), n_settled=int(settled.sum()),
                agree_all=dict(U=agree(dU, np.ones(n, bool)), W=agree(dW, np.ones(n, bool))),
                agree_settled=dict(U=agree(dU, settled), W=agree(dW, settled)),
                flipped=dict(W_is_mode=agree(dW, flip), U_is_mode=agree(dU, flip),
                             neither=(float(((dW[flip] != m[flip]) & (dU[flip] != m[flip])).mean()) if flip.any() else None),
                             W_is_mode_settled=agree(dW, flip & settled), n_settled=int((flip & settled).sum())),
                mean_H=dict(U=U.mean(axis=0).tolist(), W=W.mean(axis=0).tolist(), T=HT.mean(axis=(0, 1)).tolist()),
                dominant_share=dict(U=shares(dU, K), W=shares(dW, K), T_mode=shares(m, K)),
                _d=(dU, dW, m, settled))


def lineage_scores(raw_path, cells, ev, fates):
    import scipy.sparse as sp
    X = sp.load_npz(raw_path).tocsr()
    genes = cells['genes']
    sym = np.array([g.split('|')[1] for g in genes])
    hv = cells['hvg']
    tot = np.asarray(X.sum(axis=1)).ravel()
    Xe = X[ev]
    te = tot[ev]
    S, info = {}, {}
    for fate in fates:
        zs, used = [], []
        for g in MARKERS[fate]:
            cols = np.flatnonzero(sym == g)
            if len(cols) == 0:
                continue
            c = np.asarray(Xe[:, cols].sum(axis=1)).ravel()
            v = np.log1p(c / te * 1e4)
            sd = v.std()
            if sd == 0:
                continue
            zs.append((v - v.mean()) / sd)
            used.append(dict(gene=g, columns=len(cols), hvg=bool(hv[cols].any())))
        S[fate] = np.mean(zs, axis=0) if zs else np.full(len(ev), np.nan)
        info[fate] = used
    return S, info


def perm_test(x, y, seed_text):
    """One-sided: mean(x) > mean(y). p = (1 + #perm >= obs) / (1 + N_PERM)."""
    rng = np.random.default_rng(int(hashlib.sha256(seed_text.encode()).hexdigest()[:16], 16))
    allv = np.concatenate([x, y])
    nx = len(x)
    obs = x.mean() - y.mean()
    cnt = 0
    for _ in range(N_PERM):
        p = rng.permutation(allv)
        if p[:nx].mean() - p[nx:].mean() >= obs:
            cnt += 1
    return float(obs), float((1 + cnt) / (1 + N_PERM))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sorted-out', required=True)
    ap.add_argument('--cells', required=True)
    ap.add_argument('--raw', required=True)
    ap.add_argument('--json', type=Path, required=True)
    ap.add_argument('--md', type=Path, required=True)
    a = ap.parse_args()
    cells = np.load(a.cells, allow_pickle=False)
    res = dict(study='fate_readings', libraries={})
    md = ['# fate_readings: a biological reading on a physically sorted design (fate_readings)', '']
    for lib, spec in LIBS.items():
        R = {}
        for L in LENGTHS:
            U = load_H(a.sorted_out, lib, L, 'est', 'unweighted')
            W = load_H(a.sorted_out, lib, L, 'est', 'max1_hc')
            HT = np.stack([load_H(a.sorted_out, lib, L, 'tgt', r) for r in range(N_TARGETS)])
            K = U.shape[1]
            fates = spec['fates'] or ['fate%d' % k for k in range(K)]
            assert len(fates) == K
            r = readouts(U, W, HT)
            dU, dW, m, settled = r.pop('_d')
            out = dict(all=r, fates=fates)
            if lib == 'fetal_liver_2':
                scored = cells['scored']
                assert np.all(np.diff(scored) > 0) and len(scored) == U.shape[0]
                lab = cells['labels'][scored]
                out['by_label'] = {}
                for name in ('HSC_MPP', 'MEMP'):
                    rr = readouts(U, W, HT, mask=(lab == name))
                    rr.pop('_d')
                    out['by_label'][name] = rr
                if L == 15:
                    fm = np.array(r['flip_matrix'])
                    np.fill_diagonal(fm, 0)
                    ai, bi = np.unravel_index(fm.argmax(), fm.shape)
                    ms = dict(flip=[fates[ai], fates[bi]], n_flip=int(fm[ai, bi]))
                    if fm[ai, bi] >= MIN_FLIP:
                        S, info = lineage_scores(a.raw, cells, scored, fates)
                        delta = S[fates[bi]] - S[fates[ai]]
                        g_flip = (dU == ai) & (dW == bi)
                        g_a = (dU == ai) & (dW == ai)
                        g_b = (dU == bi) & (dW == bi)
                        obs, p = perm_test(delta[g_flip], delta[g_a], 'fate_readings|perm|%s|%s' % (fates[ai], fates[bi]))
                        ms.update(n_stable_a=int(g_a.sum()), n_stable_b=int(g_b.sum()),
                                  mean_delta=dict(flipped=float(delta[g_flip].mean()),
                                                  stable_a=float(delta[g_a].mean()) if g_a.any() else None,
                                                  stable_b=float(delta[g_b].mean()) if g_b.any() else None),
                                  diff_flipped_minus_stable_a=obs, p_one_sided=p, support=bool(p < 0.05),
                                  markers={k: info[k] for k in (fates[ai], fates[bi])})
                    else:
                        ms.update(support=None, note='fewer than %d cells make the most frequent flip' % MIN_FLIP)
                    out['marker_support'] = ms
            R['L%d' % L] = out
        res['libraries'][lib] = dict(name=spec['name'], **R)
        # markdown
        for L in LENGTHS:
            o = R['L%d' % L]
            r, fates = o['all'], o['fates']
            md += ['## %s, %s, L = %d' % (lib, spec['name'], L), '',
                   '- Evaluation cells: %d. Dominant fate changed by weighting: %d (%.1f%%). Settled cells (modal fate '
                   'in at least 80%% of the 48 targets): %d.' % (r['n'], r['n_flip'], 100 * r['flip_share'], r['n_settled']),
                   '- Agreement with the targets\' modal fate: unweighted %.3f, weighted %.3f; on settled cells %s and %s.' % (
                       r['agree_all']['U'], r['agree_all']['W'],
                       '%.3f' % r['agree_settled']['U'] if r['agree_settled']['U'] is not None else '-',
                       '%.3f' % r['agree_settled']['W'] if r['agree_settled']['W'] is not None else '-'),
                   '- Flipped cells: the weighted fate is the modal one in %s, the unweighted in %s, neither in %s.' % tuple(
                       ('%.3f' % r['flipped'][k]) if r['flipped'][k] is not None else '-' for k in ('W_is_mode', 'U_is_mode', 'neither')),
                   '', '| Fate | mean H: U | W | targets | dominant share: U | W | targets\' mode |', '|---|---|---|---|---|---|---|']
            for k, f in enumerate(fates):
                md.append('| %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |' % (
                    f, r['mean_H']['U'][k], r['mean_H']['W'][k], r['mean_H']['T'][k],
                    r['dominant_share']['U'][k], r['dominant_share']['W'][k], r['dominant_share']['T_mode'][k]))
            md += ['', 'Flip matrix (rows: unweighted dominant fate; columns: weighted):', '',
                   '| U \\ W | ' + ' | '.join(fates) + ' |', '|---|' + '---|' * len(fates)]
            for k, f in enumerate(fates):
                md.append('| %s | ' % f + ' | '.join(str(x) for x in r['flip_matrix'][k]) + ' |')
            md.append('')
            if 'by_label' in o:
                for name, rr in o['by_label'].items():
                    md.append('- **%s** (%d cells): flips %d (%.1f%%); agreement U %.3f, W %.3f; dominant shares U %s, W %s, '
                              'targets %s.' % (name, rr['n'], rr['n_flip'], 100 * rr['flip_share'], rr['agree_all']['U'],
                                               rr['agree_all']['W'], [round(x, 3) for x in rr['dominant_share']['U']],
                                               [round(x, 3) for x in rr['dominant_share']['W']],
                                               [round(x, 3) for x in rr['dominant_share']['T_mode']]))
                md.append('')
            if 'marker_support' in o:
                ms = o['marker_support']
                md.append('- **Marker support**, most frequent flip %s -> %s (%d cells): %s' % (
                    ms['flip'][0], ms['flip'][1], ms['n_flip'],
                    ('mean Delta flipped %.3f, stable at %s %.3f (%d cells), stable at %s %s (%d cells); one-sided p = %.4f; '
                     'support %s.' % (ms['mean_delta']['flipped'], ms['flip'][0], ms['mean_delta']['stable_a'], ms['n_stable_a'],
                                      ms['flip'][1], ('%.3f' % ms['mean_delta']['stable_b']) if ms['mean_delta']['stable_b'] is not None else '-',
                                      ms['n_stable_b'], ms['p_one_sided'], ms['support'])) if ms.get('support') is not None else ms['note']))
                md.append('')
    a.json.write_text(json.dumps(res, indent=1))
    a.md.write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
