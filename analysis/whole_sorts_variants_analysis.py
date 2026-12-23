"""Residual shift, noise cost and ratios of the total error for the other list lengths and corrections."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import whole_sorts as SORTS  # noqa: E402
import whole_sorts_analysis as A  # noqa: E402

MAIN_A = A.MAIN_A
ARMS = dict(K=('PLW', 'LW', 'W', 'T', 'down'), M=('PLW', 'LW', 'down', 'dup', 'smote', 'dm1', 'db05', 'cmn'))
AGAINST = ('GA', 'twin', 'down', 'LW', 'PLW')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=('K', 'M'), required=True)
    ap.add_argument('--k', type=int, required=True)
    for x in ('out', 'tasks', 'json', 'md'):
        ap.add_argument('--' + x, type=Path, required=True)
    ap.add_argument('--base', type=Path)
    ap.add_argument('--full', type=Path, nargs='+', required=True)
    ap.add_argument('--codes', required=True)
    ap.add_argument('--family', required=True)
    a = ap.parse_args()
    codes, arms = tuple(a.codes.split(',')), ARMS[a.part]
    MAIN_A.ARMS = (('twin', 'H_twin'), ('GA', 'H_none')) + tuple((x, 'H_' + x) for x in arms)
    by, missing, check = defaultdict(list), [], 0.0
    for r in SORTS.read_tasks(a.tasks):
        if r['cohort'] in codes:
            by[(r['cohort'], r['design'])].append(r)
    per, sizes = defaultdict(dict), {}
    none, some, left_out = defaultdict(Counter), defaultdict(Counter), []
    kd = 'k%d' % a.k
    for (c, g), rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r['draw'])
        own = [a.out / kd / ('draws' if a.part == 'K' else 'other') / c / (r['task'] + '.npz') for r in rs]
        base = [a.base / kd / 'draws' / c / (r['task'] + '.npz') for r in rs] if a.part == 'M' else []
        fp = next((d / (c + '.npz') for d in a.full if (d / (c + '.npz')).exists()), a.full[0] / (c + '.npz'))
        lost = [p.name for p in own + base + [fp] if not p.exists()]
        if lost:
            missing += lost
            continue
        full, draws = MAIN_A.load_npz(fp)['H_full'], []
        for j, p in enumerate(own):
            z = MAIN_A.load_npz(p)
            if a.part == 'M':
                b = MAIN_A.load_npz(base[j])
                x, y = z['H_none'].astype(np.float64), b['H_none'].astype(np.float64)
                assert (np.isfinite(x) == np.isfinite(y)).all(), p.name
                check = max(check, float(np.nanmax(np.abs(x - y))))
                z = dict({h: v for h, v in z.items() if h != 'H_none'}, **{h: v for h, v in b.items() if h in ('H_twin', 'H_none', 'H_PLW', 'H_LW', 'H_down')})
            draws.append({h: v.astype(np.float64) for h, v in z.items() if h != 'meta'})
        ok = np.isfinite(full).all(1)
        for z in draws:                                         # the rule on missing answers: which units can be read, and which samples have no answer
            for h, v in z.items():
                m = np.isfinite(v).all(1)
                ok &= m
                some[c][h] += int(not m.all())
                none[c][h] += int(2 * m.sum() < len(m))
        if 2 * ok.sum() < len(ok):
            left_out.append('%s|%d' % (c, g))
            continue
        terms, _ = MAIN_A.group_terms(full, draws)
        per[c][g] = dict(terms=terms, ok=int(ok.sum()))
    few = [c for c in codes if 2 * len(per.get(c, {})) < len({g for x, g in by if x == c})]
    for c in few:
        per.pop(c, None)
    rows = {x: {c: MAIN_A.cohort_reading(sorted(per[c]), per[c], x) for c in per} for x in arms}
    fam = {x: MAIN_A.family_reading(rows[x], codes) for x in arms}
    count = fam['PLW']['counting']
    res = dict(study='whole_sorts_variants', part=a.part, family=a.family, k=a.k, n_missing=len(missing), missing=missing[:20], cohorts=list(codes), arms=fam,
               largest_difference_of_the_unweighted_answers=check if a.part == 'M' else None,
               designs_left_out=left_out, cohorts_without_enough_designs=few,
               samples_without_answer={c: {h: n for h, n in v.items() if n} for c, v in none.items() if any(v.values())},
               samples_with_any_unread_cell={c: {h: n for h, n in v.items() if n} for c, v in some.items() if any(v.values())},
               paired={'%s - %s' % (x, y): A.paired(rows, x, y, count) for x in arms for y in ('PLW', 'LW') if x != y},
               error_ratio={'%s / %s' % (x, y): A.error_ratio(per, codes, x, y) for x in arms for y in AGAINST if x != y},
               errors={c: {x: A.error(per, c, x) for x in ('twin', 'GA') + arms} for c in per},
               per_cohort={c: dict(guard=rows['PLW'][c]['guard'], **{x: dict(e_S=rows[x][c]['e_S'], q=rows[x][c]['q']) for x in arms}) for c in per})
    a.json.write_text(json.dumps(res, indent=1, default=float) + '\n')
    f = MAIN_A.fmt
    L = ['# Whole sorts, part %s, group %s, %d-cell lists' % (a.part, a.family, a.k), '', 'Missing files: %d. Counting: %d of %d cohorts. Designs left out: %d.' % (len(missing), len(count), len(codes), len(left_out)), '',
         'Samples without an answer: ' + json.dumps(res['samples_without_answer']), '', '| Arm | Mean e_S | Upper | S | Mean q | Upper | P |', '|---|---|---|---|---|---|---|']
    for x in arms:
        s, p = fam[x].get('S', {}), fam[x].get('P', {})
        L.append('| %s | %s | %s | %s | %s | %s | %s |' % (x, f(s.get('mean'), 3), f(s.get('upper'), 3), s.get('outcome'), f(p.get('mean'), 3), f(p.get('upper'), 3), p.get('outcome')))
    L += ['', '| Error C + N, geometric mean over cohorts | Ratio | 95% |', '|---|---|---|']
    L += ['| %s | %.3f | %.3f to %.3f |' % (x, v['ratio'], v['ci95'][0], v['ci95'][1]) for x, v in res['error_ratio'].items()]
    a.md.write_text('\n'.join(L) + '\n')
    print('part %s family %s k %d: missing %d, counting %d of %d%s' % (a.part, a.family, a.k, len(missing), len(count), len(codes), ', check %.2g' % check if a.part == 'M' else ''))


if __name__ == '__main__':
    main()
