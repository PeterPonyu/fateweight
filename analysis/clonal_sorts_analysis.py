"""Clonal skill after whole sorts, against the unthinned graph, uniform thinning and cutting to the lowest rate."""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import clonal_analysis as CLONAL_A  # noqa: E402
import clonal_skill as KS  # noqa: E402
import main_study_analysis as MAIN_A  # noqa: E402

FAMILIES, RULE_K = CLONAL_A.FAMILIES, CLONAL_A.RULE_K
Z95 = 1.959963984540054


def skill(Z, H):
    """The skill of one answer, every scored cell read; a cell without an answer takes the floor."""
    _, am, af = KS.skill_parts(Z, np.arange(len(Z['scored'])), H)
    return 1.0 - am.sum() / af.sum()


def difference(a, b):
    """Mean of a - b over units and draws (lists of one array of draws per unit), units weighted equally, with the shared rules' interval (draws only)."""
    d = [x - y for x, y in zip(a, b)]
    m = float(np.mean([x.mean() for x in d]))
    h = Z95 * math.sqrt(sum(x.var(ddof=1) / len(x) for x in d)) / len(d)
    return dict(value=m, ci95=[m - h, m + h])


def across(values):
    r = MAIN_A.across(values)
    r['ci95_two_sided'] = CLONAL_A.across_two_sided(values)
    return r


def rule_k(values, enough):
    k = across(values)
    k['holds'] = bool(enough and k.get('upper') is not None and k['mean'] <= RULE_K[0] and k['upper'] < RULE_K[1])
    two = k['ci95_two_sided']
    k['outcome'] = 'holds' if k['holds'] else 'loss shown' if enough and two and two[0] > 0 else 'no decision'
    return k


def check(a):
    ref = json.load(open(a.check))
    by, worst, n = defaultdict(list), 0.0, 0
    for r in MAIN_A.read_tasks(a.tasks):
        by[(r['cohort'], float(r['f']), int(r['pop']))].append(r)
    for c in sorted({k[0] for k in by}):
        Z = KS.load_clonal(a.bundles / (c + '.npz'))
        for f in sorted({k[1] for k in by if k[0] == c}):
            S = {h: [np.array([skill(Z, MAIN_A.load_npz(a.out / 'draws' / c / (r['task'] + '.npz'))['H_' + h]) for r in sorted(rs, key=lambda r: int(r['draw']))])
                     for k, rs in sorted(by.items()) if k[:2] == (c, f)] for h in ('ga', 'gaw')}
            d = difference(S['ga'], S['gaw'])
            q = ref['cohorts'][MAIN_A.ftag(f)][c]['K']
            worst = max([worst, abs(d['value'] - q['value'])] + [abs(x - y) for x, y in zip(d['ci95'], q['ci95'])])
            n += 1
    print('check: %d readings of the clonal study repeated, largest difference %.2g' % (n, worst))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, choices=(15, 60))
    for x in ('out', 'tasks', 'bundles'):
        ap.add_argument('--' + x, type=Path, required=True)
    for x in ('full', 'json', 'md', 'check'):
        ap.add_argument('--' + x, type=Path)
    a = ap.parse_args()
    if a.check:
        return check(a)
    import whole_sorts as SORTS
    import whole_sorts_analysis as SORTS_A  # its methods replace those of the main study
    ARMS = SORTS_A.ARMS
    by, missing = defaultdict(list), []
    for r in SORTS.read_tasks(a.tasks):
        by[(r['cohort'], r['design'])].append(r)
    per, S, full_skill = defaultdict(dict), defaultdict(lambda: defaultdict(list)), {}
    for (c, g), rs in sorted(by.items()):
        ps = [a.out / ('k%d' % a.k) / 'draws' / c / (r['task'] + '.npz') for r in sorted(rs, key=lambda r: r['draw'])]
        fp = a.full / (c + '.npz')
        lost = [p.name for p in ps + [fp] if not p.exists()]
        if lost:
            missing += lost
            continue
        full = MAIN_A.load_npz(fp)['H_full']
        Z = KS.load_clonal(a.bundles / (c + '.npz'))
        full_skill[c] = skill(Z, full)
        draws = [{h: (v.astype(np.float64) if h != 'meta' else v) for h, v in MAIN_A.load_npz(p).items()} for p in ps]
        terms, ok = MAIN_A.group_terms(full, draws)
        per[c][g] = dict(terms=terms, ok=int(ok.sum()))
        for x in ('none', 'twin') + ARMS:
            S[c][x].append(np.array([skill(Z, d['H_' + x]) for d in draws]))
        S[c]['full'].append(np.full(len(draws), full_skill[c]))
    rows = {x: {c: MAIN_A.cohort_reading(sorted(per[c]), per[c], x) for c in per} for x in ARMS}
    res = dict(study='clonal_sorts', k=a.k, n_missing=len(missing), missing=missing[:20], families={}, cohorts={})
    for c in per:
        res['cohorts'][c] = dict(guard=rows['PLW'][c]['guard'], designs=len(per[c]), skill={x: float(np.mean([v.mean() for v in S[c][x]])) for x in S[c]},
                                 loss={x: difference(S[c]['none'], S[c][x]) for x in ARMS}, over_cutting={x: difference(S[c][x], S[c]['down']) for x in ARMS},
                                 unthinned_minus={x: difference(S[c]['full'], S[c][x]) for x in ARMS}, uniform_minus={x: difference(S[c]['twin'], S[c][x]) for x in ARMS},
                                 **{x: dict(e_S=rows[x][c]['e_S'], q=rows[x][c]['q']) for x in ARMS})
    L = ['# Clonal skill after whole sorts, %d-cell lists' % a.k, '', 'Missing files: %d.' % len(missing), '']
    for fam, cs in FAMILIES.items():
        fr = {x: MAIN_A.family_reading(rows[x], cs) for x in ARMS}
        cnt, enough = fr['PLW']['counting'], fr['PLW']['enough']
        o = dict(counting=cnt, enough=enough, arms={})
        L += ['## %s: %d of %d count' % (fam, len(cnt), len(cs)), '', '| Arm | Loss of skill | Upper | K | Gain over cutting [95%] | Unthinned minus arm | e_S (upper) | S | q upper | P |', '|---|---|---|---|---|---|---|---|---|---|']
        for x in ARMS:
            k = rule_k([res['cohorts'][c]['loss'][x]['value'] for c in cnt], enough)
            over = across([res['cohorts'][c]['over_cutting'][x]['value'] for c in cnt])
            un = across([res['cohorts'][c]['unthinned_minus'][x]['value'] for c in cnt])
            tw = across([res['cohorts'][c]['uniform_minus'][x]['value'] for c in cnt])
            s, p = fr[x].get('S', {}), fr[x].get('P', {})
            o['arms'][x] = dict(K=k, over_cutting=over, unthinned_minus=un, uniform_minus=tw, S=s, P=p)
            f = MAIN_A.fmt
            two = over['ci95_two_sided'] or [None, None]
            L.append('| %s | %s | %s | %s | %s [%s, %s] | %s | %s (%s) | %s | %s | %s |' % (x, f(k.get('mean'), 3), f(k.get('upper'), 3), k['outcome'], f(over.get('mean'), 3), f(two[0], 3),
                     f(two[1], 3), f(un.get('mean'), 3), f(s.get('mean'), 3), f(s.get('upper'), 3), s.get('outcome'), f(p.get('upper'), 3), p.get('outcome')))
        L.append('')
        res['families'][fam] = o
    a.json.write_text(json.dumps(res, indent=1, default=float) + '\n')
    a.md.write_text('\n'.join(L) + '\n')
    print('k %d: missing %d; counting %s' % (a.k, len(missing), {f: len(v['counting']) for f, v in res['families'].items()}))


if __name__ == '__main__':
    main()
