"""Genes ranked by the correlation of their expression with a fate probability, against the ranking on the full data."""
import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import t

ARMS = {'none': 'H_ga', 'weights': 'H_gaw', 'twin': 'H_twin'}
FR = (0.5, 0.2, 0.1, 0.05)
TOP = 50
MIN_P = 0.05      # a population is read only if some scored cell reaches it with this probability in the full data


def scores(E, h):
    """atanh of the correlation of every gene (columns of the standardised matrix E) with the fate probability h"""
    ok = np.isfinite(h)
    if not ok.all():
        E = E[ok] - E[ok].mean(axis=0)
        E = E / np.sqrt((E ** 2).sum(axis=0))
        h = h[ok]
    v = h - h.mean()
    s = np.sqrt((v ** 2).sum())
    if s == 0:
        return np.full(E.shape[1], np.nan)
    return np.arctanh(np.clip(E.T @ (v / s), -0.999999, 0.999999))


def cohort(args):
    code, k, runs, data = args
    runs, data = Path(runs), Path(data)
    with np.load(data / f'{code}.npz', allow_pickle=False) as z:
        X = sparse.csr_matrix((z['X_data'], z['X_indices'], z['X_indptr']), shape=tuple(z['X_shape']))
        scored = z['scored']
    F = np.load(runs / 'full' / f'{code}.npz', allow_pickle=False)
    assert np.array_equal(F['scored'], scored)
    E = np.asarray(X[scored].todense(), dtype=np.float64)
    E = E[:, (E > 0).sum(axis=0) >= 20]
    E = E - E.mean(axis=0)
    E = E / np.sqrt((E ** 2).sum(axis=0))
    full = [scores(E, F['H_full'][:, j]) for j in range(F['H_full'].shape[1])]
    top = [set(np.argsort(-z, kind='stable')[:TOP].tolist()) for z in full]
    reached = [j for j in range(F['H_full'].shape[1]) if np.nanmax(F['H_full'][:, j]) >= MIN_P]
    Z, O, OO, miss, flat = defaultdict(dict), defaultdict(dict), defaultdict(dict), 0, 0
    for p in sorted((runs / 'draws' / code).glob('*.npz')):
        with np.load(p, allow_pickle=False) as d:
            m = json.loads(str(d['meta']))
            u = (int(m['pop']), float(m['f']))
            if u[0] not in reached:
                continue
            for a, key in ARMS.items():
                H = d[key]
                miss += int((~np.isfinite(H)).any(axis=1).sum())
                zs = [scores(E, H[:, j]) for j in range(H.shape[1])]
                ov = [0.0 if np.isnan(zs[j]).any() else len(top[j] & set(np.argsort(-zs[j], kind='stable')[:TOP].tolist())) / TOP for j in range(H.shape[1])]
                flat += int(np.isnan(zs[u[0]]).any())
                zs = [np.nan_to_num(x) for x in zs]
                Z[u + (a,)][int(m['draw'])] = zs[u[0]]
                O[u + (a,)][int(m['draw'])] = ov[u[0]]
                OO[u + (a,)][int(m['draw'])] = float(np.mean([ov[j] for j in range(len(ov)) if j != u[0] and j in reached]))
    out = dict(code=code, genes=int(E.shape[1]), missing_cells=miss, reached=reached, draws_without_a_list=flat, f={})
    for f in FR:
        pops = sorted({u[0] for u in Z if u[1] == f})
        if not pops:
            continue
        r = dict(pops=pops, overlap={}, overlap_others={})
        n = {len(Z[(j, f, a)]) for j in pops for a in ARMS}
        assert len(n) == 1, (code, f, n)
        draws = sorted(Z[(pops[0], f, 'none')])

        def cn(a, keep):
            C, N = [], []
            for j in pops:
                M = np.array([Z[(j, f, a)][d] for d in keep]) - full[j]
                v = M.var(axis=0, ddof=1)
                C.append(np.mean(M.mean(axis=0) ** 2 - v / len(keep)))
                N.append(np.mean(v))
            return float(np.mean(C)), float(np.mean(N))
        base = {a: cn(a, draws) for a in ARMS}
        jk = {a: np.array([cn(a, [x for x in draws if x != d]) for d in draws]) for a in ARMS}
        nd = len(draws)
        gap = jk['none'][:, 0] - jk['twin'][:, 0]
        se = np.sqrt((nd - 1) / nd * ((gap - gap.mean()) ** 2).sum())
        g = base['none'][0] - base['twin'][0]
        r['guard'] = bool(g - t.ppf(0.975, nd - 1) * se > 0 and base['twin'][0] <= 0.25 * base['none'][0])
        r['C'] = {a: base[a][0] for a in ARMS}
        r['N'] = {a: base[a][1] for a in ARMS}
        r['e_S'] = (base['weights'][0] - base['twin'][0]) / g
        r['q'] = (base['weights'][1] - base['none'][1]) / (base['none'][0] - base['weights'][0])
        for a in ARMS:
            r['overlap'][a] = float(np.mean([list(O[(j, f, a)].values()) for j in pops]))
            r['overlap_others'][a] = float(np.mean([list(OO[(j, f, a)].values()) for j in pops]))
        out['f'][str(f)] = r
    return out


def across(v, level=0.975):
    v = np.asarray(v, float)
    m, s = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    return dict(n=len(v), mean=float(m), lo=float(m - t.ppf(level, len(v) - 1) * s), hi=float(m + t.ppf(level, len(v) - 1) * s),
                upper95=float(m + t.ppf(0.95, len(v) - 1) * s))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--k', type=int, required=True)
    p.add_argument('--runs', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--json', required=True)
    p.add_argument('--md', required=True)
    p.add_argument('--procs', type=int, default=6)
    a = p.parse_args()
    codes = ['circulating_cd34_pos', 'retinal_organoid', 'mammary_gland', 'ileum', 'thymic_organoid', 'fetal_lung', 'fetal_kidney', 'zebrafish_blood', 'airway_culture', 'cerebellum', 'cortex_slices']
    with ProcessPoolExecutor(a.procs) as ex:
        R = list(ex.map(cohort, [(c, a.k, a.runs, a.data) for c in codes]))
    out = dict(study='driver_genes', k=a.k, top=TOP, cohorts=R, f={})
    L = [f'# Driver genes after thinning, lists of {a.k} cells', '',
         '| f | Counting | e_S mean (upper) | S | q mean (upper) | Overlap none / weights / twin | twin - none | weights - none | twin - weights |', '|---|---|---|---|---|---|---|---|---|']
    for f in map(str, FR):
        rows = [r for r in R if f in r['f']]
        cnt = [r for r in rows if r['f'][f]['guard']]
        d = dict(cohorts=len(rows), counting=[r['code'] for r in cnt])
        if len(cnt) > 1:
            s, q = across([r['f'][f]['e_S'] for r in cnt]), across([r['f'][f]['q'] for r in cnt])
            d.update(e_S=s, q=q, S=bool(len(cnt) >= 2 * len(rows) / 3 and s['mean'] <= 0.25 and s['upper95'] < 0.5), P=bool(q['upper95'] < 1))
        for key in ('overlap', 'overlap_others'):
            o = {x: np.array([r['f'][f][key][x] for r in rows]) for x in ARMS}
            d[key] = dict(means={x: float(o[x].mean()) for x in ARMS}, twin_minus_none=across(o['twin'] - o['none']), weights_minus_none=across(o['weights'] - o['none']),
                          twin_minus_weights=across(o['twin'] - o['weights']))
        out['f'][f] = d
        w = lambda x: '%.3f [%.3f, %.3f]' % (x['mean'], x['lo'], x['hi'])
        for key, name in (('overlap', f), ('overlap_others', f + ', other lineages')):
            o = d[key]
            L.append('| %s | %d of %d | %s | %s | %s | %s | %s | %s | %s |' % (name, len(cnt), len(rows), '%.3f (%.3f)' % (d['e_S']['mean'], d['e_S']['upper95']) if key == 'overlap' and 'e_S' in d else '',
                     ('holds' if d.get('S') else 'fails') if key == 'overlap' else '', '%.3f (%.3f)' % (d['q']['mean'], d['q']['upper95']) if key == 'overlap' and 'q' in d else '',
                     ' / '.join('%.3f' % o['means'][x] for x in ('none', 'weights', 'twin')), w(o['twin_minus_none']), w(o['weights_minus_none']), w(o['twin_minus_weights'])))
    L += ['', '| Cohort (f = 0.2) | Genes | Guard | C none | C twin | e_S | q | Overlap none / weights / twin |', '|---|---|---|---|---|---|---|---|']
    for r in R:
        x = r['f']['0.2']
        L.append('| %s | %d | %s | %.3g | %.3g | %.3f | %.3f | %s |' % (r['code'], r['genes'], x['guard'], x['C']['none'], x['C']['twin'], x['e_S'], x['q'], ' / '.join('%.3f' % x['overlap'][y] for y in ('none', 'weights', 'twin'))))
    Path(a.json).write_text(json.dumps(out, indent=1))
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
