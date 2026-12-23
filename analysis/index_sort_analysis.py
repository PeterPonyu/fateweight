"""Residual shift for selection on recorded surface markers."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import index_sort as INDEX  # noqa: E402
import main_study_analysis as MAIN_A
import selection_base_analysis as SEL_A
from index_sort_prepare import ENDS  # noqa: E402

INDEX.configure()
SEL = INDEX.SEL
ARMS = ('gate', 'sg2x', 'sg3x', 'sg5x', 'sg2n', 'sg3n', 'sg5n', 'pl50', 'pg50', 'pl100', 'pg100', 'oracle')
PART_OF = dict(gate='A', oracle='A', sg2x='B', sg3x='B', sg5x='B', sg2n='C', sg3n='C', sg5n='C')
MEETS = (0.25, 0.5)


def arms_for(regime):
    return ARMS if SEL.oracle_defined(regime) else tuple(a for a in ARMS if a != 'oracle')


def unit_reading(pe, arms):
    groups = sorted(pe)
    rd = {m: MAIN_A.cohort_reading(groups, pe, m) for m in arms}
    Cga, Ctw, Cg = MAIN_A.getter('GA', 'C'), MAIN_A.getter('twin', 'C'), MAIN_A.getter('gate', 'C')
    for m in arms:
        e = rd[m]['e_S']
        rd[m]['meets'] = bool(rd[m]['guard']['holds'] and e['value'] <= MEETS[0] and e['ci95'][1] < MEETS[1])
        if m != 'gate':
            Ce = MAIN_A.getter(m, 'C')
            rd[m]['vs_gate'] = MAIN_A.interval(*MAIN_A.ratio_stats(groups, pe, lambda t, mo: Ce(t, mo) - Cg(t, mo),
                                                           lambda t, mo: Cga(t, mo) - Ctw(t, mo)))
    return rd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tasks', type=Path, required=True)
    ap.add_argument('--sets', type=Path, required=True)
    ap.add_argument('--json', type=Path, required=True)
    ap.add_argument('--md', type=Path, required=True)
    a = ap.parse_args()
    by = defaultdict(lambda: defaultdict(list))
    for r in SEL.read_tasks(a.tasks):
        by[(r['cohort'], r['regime'])][r['draw']].append(r)
    fulls, missing, metas, units = {}, [], defaultdict(list), {}
    for (cohort, regime), draws in sorted(by.items()):
        fp = a.out / 'full' / ('%s.npz' % cohort)
        paths = {d: [a.out / 'draws' / cohort / ('%s.npz' % r['task']) for r in sorted(rows, key=lambda r: r['part'])]
                 for d, rows in draws.items()}
        absent = [p.name for d in sorted(paths) for p in paths[d] if not p.exists()]
        absent += [] if fp.exists() else ['full/' + cohort]
        if absent:
            missing += absent
            continue
        if cohort not in fulls:
            fulls[cohort] = MAIN_A.load_npz(fp)['H_full']
        merged = []
        for d in sorted(paths):
            m = {}
            for p in paths[d]:
                z = MAIN_A.load_npz(p)
                metas[(cohort, regime, z['meta']['part'])].append(z['meta'])
                m.update({k: v for k, v in z.items() if k.startswith('H_')})
            merged.append(m)
        arms = arms_for(regime)
        terms, ok = SEL_A.group_terms(fulls[cohort], merged, arms)
        rd = unit_reading({0: dict(terms=terms, ok=int(ok.sum()))}, arms)
        for m in arms:
            rd[m]['weights'] = SEL_A.weight_diagnostics(metas[(cohort, regime, PART_OF.get(m, 'D'))], m)
        units.setdefault(cohort, {})[regime] = dict(arms=rd, draws=len(merged), scored_ok=int(ok.sum()))
    roles = {}
    for c in INDEX.COHORTS:
        _, meta = SEL.load_sets(np, a.sets, c)
        roles[c] = dict(gate=meta['gate'], gate_name=ENDS[int(meta['gate'])], n_gate=meta['n_gate'],
                        **meta.get('index_sort', {}))
    res = dict(study='index_sort', n_missing=len(missing), missing=missing[:50], roles=roles, units=units)
    with open(a.json, 'w') as fh:
        json.dump(res, fh, indent=1, default=float)
    write_md(res, a.md)
    print('missing %d; units %d' % (len(missing), sum(len(v) for v in units.values())))


def fmt_iv(iv, d=3):
    return '%.*f [%.*f, %.*f]' % (d, iv['value'], d, iv['ci95'][0], d, iv['ci95'][1])


def write_md(res, path):
    L = ['# index_sort under index_sort: summary (descriptive)', '',
         'Nestorowa 2016, 1,645 index-sorted cells; mean inclusion 0.2 inside the gate; 48 draws per unit. Each unit '
         'is read on its own with main\'s draws-only jackknife. "meets": the guard holds, e_S <= 0.25 and the upper end '
         'of its 95% interval < 0.5. In the recorded-channel regimes (fac*), the sg*n arms use the proxy channel.',
         '', 'Missing outputs: %d.' % res['n_missing'], '']
    for c, rl in sorted(res['roles'].items()):
        L += ['## %s: gate %s (%d cells)' % (c, rl['gate_name'], rl['n_gate']), '']
        for role in ('facA', 'facU'):
            r = rl.get('roles', {}).get(role)
            if r:
                L.append('- %s = %s (Spearman rho with z_mat %.3f, with z_orth %.3f); proxy %s (r %.3f).' % (
                    role, r['channel'], r['rho_mat'], r['rho_orth'], r['proxy'], r['r_proxy']))
        L += ['', '| Regime | guard (C_GA, C_twin) | gate | sg5x | sg5n (proxy in fac*) | pg100 | pl100 | oracle |',
              '|---|---|---|---|---|---|---|---|']
        for reg in INDEX.REGIMES:
            u = res['units'].get(c, {}).get(reg)
            if not u:
                continue
            A = u['arms']
            g = A['gate']['guard']
            cells = []
            for m in ('gate', 'sg5x', 'sg5n', 'pg100', 'pl100', 'oracle'):
                if m not in A:
                    cells.append('—')
                    continue
                cells.append(fmt_iv(A[m]['e_S']) + (' ✓' if A[m]['meets'] else ''))
            L.append('| %s | %s (%.5f, %.5f) | %s |' % (reg, 'holds' if g['holds'] else 'fails', g['C_GA'],
                                                       g['C_twin'], ' | '.join(cells)))
        L += ['', 'Difference from the gate weights, e_S(arm) − e_S(gate) [95%]:', '',
              '| Regime | sg5x | sg5n | pg100 | oracle |', '|---|---|---|---|---|']
        for reg in INDEX.REGIMES:
            u = res['units'].get(c, {}).get(reg)
            if not u:
                continue
            A = u['arms']
            L.append('| %s | %s |' % (reg, ' | '.join(fmt_iv(A[m]['vs_gate']) if m in A else '—'
                                                       for m in ('sg5x', 'sg5n', 'pg100', 'oracle'))))
        L.append('')
    with open(path, 'w') as fh:
        fh.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
