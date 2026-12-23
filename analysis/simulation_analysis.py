"""Residual shift and noise slopes of the simulation."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_study_analysis as MAIN_A  # noqa: E402
import simulation as T  # noqa: E402

SIM_ARMS = (('twin', 'H_twin'), ('GA', 'H_none'), ('GA-w', 'H_PLW'), ('P', 'H_P'), ('L', 'H_L'), ('W', 'H_W'),
           ('PL', 'H_PL'), ('PW', 'H_PW'), ('LW', 'H_LW'), ('OW', 'H_OW'), ('resc', 'H_resc'))
RATE_LO, RATE_HI = 1000, 100000


def reading(per, pop, arm):
    rd = MAIN_A.cohort_reading([pop], per, arm)
    Ce, Ctw = MAIN_A.getter(arm, 'C'), MAIN_A.getter('twin', 'C')
    B = MAIN_A.interval(*MAIN_A.linear_stats([pop], per, lambda t, m: Ce(t, m) - Ctw(t, m)))
    return dict(C=rd['C_arm'], N=rd['N_arm'], e_S=rd['e_S'], q=rd['q'], B=B, guard=rd['guard']['holds'])


def slope(xs, ys):
    x, y = np.log(np.asarray(xs, float)), np.log(np.asarray(ys, float))
    if len(x) < 2 or not np.all(np.isfinite(y)):
        return None
    return float(np.polyfit(x, y, 1)[0])


def one_run(run_dir, tasks):
    MAIN_A.ARMS = SIM_ARMS
    by = defaultdict(list)
    for r in MAIN_A.read_tasks(tasks):
        by[(r['cohort'], int(r['pop']), r['f'])].append(r)
    res, missing = defaultdict(dict), []
    for (cohort, pop, f), rows in sorted(by.items()):
        fp = run_dir / 'full' / ('%s.npz' % cohort)
        paths = [run_dir / 'draws' / cohort / ('%s.npz' % r['task']) for r in sorted(rows, key=lambda r: int(r['draw']))]
        absent = [p.name for p in paths if not p.exists()] + ([] if fp.exists() else ['full/' + cohort])
        if absent:
            missing += absent
            continue
        full = MAIN_A.load_npz(fp)['H_full']
        draws = [MAIN_A.load_npz(p) for p in paths]
        terms, ok = MAIN_A.group_terms(full, draws)
        per = {pop: dict(terms=terms)}
        g, nc = T.parse_cohort(cohort)
        res[(g, f)][nc] = dict(ok=int(ok.sum()), n_scored=int(len(ok)), R=len(draws),
                               arms={arm: reading(per, pop, arm) for arm, _ in SIM_ARMS if arm not in ('twin', 'GA')},
                               C_GA=float(np.mean(terms['GA']['c'])), C_twin=float(np.mean(terms['twin']['c'])),
                               N_GA=float(np.mean(terms['GA']['n'])), N_twin=float(np.mean(terms['twin']['n'])))
    out = dict(study='simulation', n_missing=len(missing), missing=missing[:50], cells={}, rates={})
    for (g, f), sizes in sorted(res.items()):
        out['cells']['%s|%s' % (g, f)] = {str(nc): v for nc, v in sorted(sizes.items())}
        rates = {}
        in_range = [nc for nc in sorted(sizes) if RATE_LO <= nc <= RATE_HI]
        for arm, _ in SIM_ARMS:
            if arm in ('twin', 'GA'):
                Ns = [sizes[nc]['N_' + arm] for nc in in_range]
                Cs = [sizes[nc]['C_' + arm] for nc in in_range]
                Bs = None
            else:
                Ns = [sizes[nc]['arms'][arm]['N'] for nc in in_range]
                Cs = [sizes[nc]['arms'][arm]['C'] for nc in in_range]
                Bs = [sizes[nc]['arms'][arm]['B']['value'] for nc in in_range]
            lo_hi = RATE_LO in sizes and RATE_HI in sizes
            rates[arm] = dict(slope_logN=slope(in_range, Ns),
                              C_ratio=(Cs[-1] / Cs[0]) if lo_hi and Cs[0] > 0 else None,
                              B_ratio=(Bs[-1] / Bs[0]) if lo_hi and Bs and Bs[0] > 0 else None)
        out['rates']['%s|%s' % (g, f)] = rates
    return out


def es(run, g, f, nc, arm):
    v = run['cells'].get('%s|%s' % (g, f), {}).get(str(nc))
    return None if v is None else v['arms'][arm]['e_S']['value']


def checks(runs):
    """The checks fixed in the design. Each is evaluated only when every value it needs exists."""
    G, big = tuple(T.GEOMETRIES), [nc for nc in T.NC if nc >= 1000]
    k_lo, k_hi = min(runs), max(runs)
    out = {}

    def outcome(vals, cond):
        return 'not evaluable' if any(v is None for v in vals) else ('holds' if cond() else 'fails')
    v = [es(runs[k_lo], g, '0.05', 100000, 'GA-w') for g in G]
    out['C1_flat_in_n'] = outcome(v, lambda: all(x > 0.1 for x in v))
    pairs = [(es(runs[k_hi], g, '0.05', nc, 'GA-w'), es(runs[k_lo], g, '0.05', nc, 'GA-w')) for g in G for nc in big]
    out['C2_falls_with_k'] = outcome([x for p in pairs for x in p], lambda: all(hi < 0.5 * lo for hi, lo in pairs))
    fs = [T.MAIN.ftag(f) for f in T.FRACTIONS]
    trip = [(k, g, f, nc) for k in runs for g in G for f in fs for nc in big]
    d3 = [(es(runs[k], g, f, nc, 'OW'), es(runs[k], g, f, nc, 'GA-w')) for k, g, f, nc in trip]
    out['C3_oracle_lists_same'] = outcome([x for p in d3 for x in p], lambda: all(abs(a - b) <= 0.05 for a, b in d3))
    d4 = [es(runs[k], g, f, nc, arm) for k, g, f, nc in trip for arm in ('P', 'L', 'PL')]
    out['C4_P_L_PL_remove_nothing'] = outcome(d4, lambda: all(x >= 0.8 for x in d4))
    d5 = [(es(runs[k], g, f, nc, 'W'), es(runs[k], g, f, nc, 'GA-w')) for k, g, f, nc in trip]
    out['C5_walk_alone_as_good'] = outcome([x for p in d5 for x in p], lambda: all(a <= b + 0.02 for a, b in d5))
    v6 = [es(runs[k_lo], g, '0.2', 100000, 'resc') for g in G]
    out['C6_rescaling_fails'] = outcome(v6, lambda: sum(x > 0.5 for x in v6) >= 2)
    sl = [runs[k_lo]['rates'].get('%s|0.2' % g, {}).get('GA-w', {}).get('slope_logN') for g in G]
    out['C7_noise_slope'] = outcome(sl, lambda: all(-0.75 <= x <= -0.15 for x in sl))
    return out


def k_slopes(runs):
    """Slope of log e_S(GA-w) on log K, per geometry, f and n_c, where every e_S is positive."""
    res = {}
    for g in T.GEOMETRIES:
        for f in T.FRACTIONS:
            ft = T.MAIN.ftag(f)
            for nc in T.NC:
                vals = [es(runs[k], g, ft, nc, 'GA-w') for k in sorted(runs)]
                if all(v is not None and v > 0 for v in vals):
                    res['%s|%s|%d' % (g, ft, nc)] = slope(sorted(runs), vals)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True, help='K=DIR for each list size')
    ap.add_argument('--tasks', type=Path, required=True)
    ap.add_argument('--json', type=Path, required=True)
    ap.add_argument('--md', type=Path, required=True)
    a = ap.parse_args()
    runs = {int(x.split('=', 1)[0]): one_run(Path(x.split('=', 1)[1]), a.tasks) for x in a.runs}
    res = dict(study='simulation', runs={str(k): v for k, v in runs.items()}, checks=checks(runs), k_slopes=k_slopes(runs))
    with open(a.json, 'w') as fh:
        json.dump(res, fh, indent=1, default=float)
    L = ['# simulation simulations: summary', '', '## Checks (simulation)', '']
    L += ['- %s: %s' % (k, v) for k, v in res['checks'].items()]
    for k, out in sorted(runs.items()):
        L += write_run_md(out, k)
    a.md.write_text('\n'.join(L) + '\n')
    print('missing', {k: v['n_missing'] for k, v in runs.items()}, 'checks', res['checks'])


def write_run_md(out, k):
    L = ['', '## K = %d' % k, '', 'e_S per arm (rows: geometry, f, n_c). Numbers from the records.', '']
    arms = [x for x, _ in SIM_ARMS if x not in ('twin', 'GA')]
    L += ['| geometry | f | n_c | C(GA) | C(twin) | ' + ' | '.join(arms) + ' |', '|' + '---|' * (5 + len(arms))]
    for key, sizes in out['cells'].items():
        g, f = key.split('|')
        for nc, v in sizes.items():
            L.append('| %s | %s | %s | %.3g | %.3g | ' % (g, f, nc, v['C_GA'], v['C_twin'])
                     + ' | '.join(MAIN_A.fmt(v['arms'][x]['e_S']['value'], 3) for x in arms) + ' |')
    L += ['', '## Rates over n_c in [1e3, 1e5]', '', '| geometry | f | arm | slope of log N | C ratio | B ratio |',
          '|---|---|---|---|---|---|']
    for key, rates in out['rates'].items():
        g, f = key.split('|')
        for arm, r in rates.items():
            L.append('| %s | %s | %s | %s | %s | %s |' % (g, f, arm, MAIN_A.fmt(r['slope_logN'], 2), MAIN_A.fmt(r['C_ratio'], 3),
                                                          MAIN_A.fmt(r['B_ratio'], 3)))
    return L


if __name__ == '__main__':
    main()
