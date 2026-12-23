"""Residual shift, noise cost and ratios of the total error for weights from shares and from wrong labels."""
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
STORED = ('H_twin', 'H_none', 'H_PLW', 'H_LW', 'H_down')
OWN = ('share', 'ref10000', 'ref2000', 'ref500', 'lab02', 'lab05', 'lab10')
AGAINST = ('GA', 'twin', 'down', 'PLW', 'share')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, required=True)
    for x in ('out', 'base', 'tasks', 'json', 'md'):
        ap.add_argument('--' + x, type=Path, required=True)
    ap.add_argument('--full', type=Path, nargs='+', required=True)
    ap.add_argument('--codes', required=True)
    ap.add_argument('--family', required=True)
    a = ap.parse_args()
    arms = ('PLW', 'LW', 'down') + OWN + (('most',) if a.family == 'new' else ())
    codes = tuple(a.codes.split(','))
    MAIN_A.ARMS = (('twin', 'H_twin'), ('GA', 'H_none')) + tuple((x, 'H_' + x) for x in arms)
    by, missing, check, n_check = defaultdict(list), [], 0.0, 0
    for r in SORTS.read_tasks(a.tasks):
        if r['cohort'] in codes:
            by[(r['cohort'], r['design'])].append(r)
    per, notes = defaultdict(dict), defaultdict(lambda: defaultdict(list))
    none, left_out, kd = defaultdict(Counter), [], 'k%d' % a.k
    for (c, g), rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r['draw'])
        own = [a.out / kd / c / (r['task'] + '.npz') for r in rs]
        base = [a.base / kd / 'draws' / c / (r['task'] + '.npz') for r in rs]
        fp = next((d / (c + '.npz') for d in a.full if (d / (c + '.npz')).exists()), a.full[0] / (c + '.npz'))
        lost = [p.name for p in own + base + [fp] if not p.exists()]
        if lost:
            missing += lost
            continue
        full, draws = MAIN_A.load_npz(fp)['H_full'], []
        for r, p, q in zip(rs, own, base):
            z, b = MAIN_A.load_npz(p), MAIN_A.load_npz(q)
            if r['draw'] == 0:
                x, y = z['H_PLW'].astype(np.float64), b['H_PLW'].astype(np.float64)
                assert (np.isfinite(x) == np.isfinite(y)).all(), p.name
                check, n_check = max(check, float(np.nanmax(np.abs(x - y)))), n_check + 1
            for h, v in z['meta']['arms'].items():
                notes[h][c].append((v['short'], v['links'], v.get('rms_log_error', 0.0)))
            draws.append(dict({h: b[h].astype(np.float64) for h in STORED}, **{'H_' + h: z['H_' + h].astype(np.float64) for h in arms if 'H_' + h not in STORED}))
        ok = np.isfinite(full).all(1)
        for z in draws:                                         # the rule on missing answers: which units can be read, and which samples have no answer
            for h, v in z.items():
                m = np.isfinite(v).all(1)
                ok &= m
                none[c][h] += int(2 * m.sum() < len(m))
        if 2 * ok.sum() < len(ok):
            left_out.append('%s|%d' % (c, g))
            continue
        terms, _ = MAIN_A.group_terms(full, draws)
        per[c][g] = dict(terms=terms, ok=int(ok.sum()))
    if check > 1e-6:
        raise SystemExit('the repeated answer differs from the stored one by %.2g: nothing is read' % check)
    few = [c for c in codes if 2 * len(per.get(c, {})) < len({g for x, g in by if x == c})]
    for c in few:
        per.pop(c, None)
    rows = {x: {c: MAIN_A.cohort_reading(sorted(per[c]), per[c], x) for c in per} for x in arms}
    fam = {x: MAIN_A.family_reading(rows[x], codes) for x in arms}
    count = fam['PLW']['counting']
    res = dict(study='shares_labels', family=a.family, k=a.k, n_missing=len(missing), missing=missing[:20], cohorts=list(codes), arms=fam,
               largest_difference_of_the_repeated_answers=check, n_repeated=n_check, designs_left_out=left_out, cohorts_without_enough_designs=few,
               samples_without_answer={c: {h: n for h, n in v.items() if n} for c, v in none.items() if any(v.values())},
               paired={'%s - %s' % (x, y): A.paired(rows, x, y, count) for x in arms for y in ('PLW', 'share') if x != y},
               error_ratio={'%s / %s' % (x, y): A.error_ratio(per, codes, x, y) for x in arms for y in AGAINST if x != y},
               errors={c: {x: A.error(per, c, x) for x in ('twin', 'GA') + arms} for c in per},
               lists={h: {c: dict(zip(('short', 'links', 'rms_log_error'), np.mean(v, 0).round(4).tolist())) for c, v in d.items()} for h, d in notes.items()},
               per_cohort={c: dict(guard=rows['PLW'][c]['guard'], **{x: dict(e_S=rows[x][c]['e_S'], q=rows[x][c]['q']) for x in arms}) for c in per})
    a.json.write_text(json.dumps(res, indent=1, default=float) + '\n')
    f = MAIN_A.fmt
    L = ['# Shares and labels, group %s, %d-cell lists' % (a.family, a.k), '', 'Missing files: %d. Counting: %d of %d cohorts. Designs left out: %d. Repeated answers: %d, largest difference %.2g.'
         % (len(missing), len(count), len(codes), len(left_out), n_check, check), '',
         'Samples without an answer: ' + json.dumps(res['samples_without_answer']), '', '| Arm | Mean e_S | Upper | S | Mean q | Upper | P |', '|---|---|---|---|---|---|---|']
    for x in arms:
        s, p = fam[x].get('S', {}), fam[x].get('P', {})
        L.append('| %s | %s | %s | %s | %s | %s | %s |' % (x, f(s.get('mean'), 3), f(s.get('upper'), 3), s.get('outcome'), f(p.get('mean'), 3), f(p.get('upper'), 3), p.get('outcome')))
    L += ['', '| Error C + N, geometric mean over cohorts | Ratio | 95% |', '|---|---|---|']
    L += ['| %s | %.3f | %.3f to %.3f |' % (x, v['ratio'], v['ci95'][0], v['ci95'][1]) for x, v in res['error_ratio'].items()]
    L += ['', '| Weights | short lists, largest cohort mean | links per cell, median cohort | rms log error of the weights, median cohort |', '|---|---|---|---|']
    L += ['| %s | %.4f | %.1f | %.3f |' % (h, max(v['short'] for v in d.values()), np.median([v['links'] for v in d.values()]), np.median([v['rms_log_error'] for v in d.values()])) for h, d in res['lists'].items()]
    a.md.write_text('\n'.join(L) + '\n')
    print('family %s k %d: missing %d, counting %d of %d, check %.2g' % (a.family, a.k, len(missing), len(count), len(codes), check))


if __name__ == '__main__':
    main()
