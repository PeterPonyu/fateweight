"""Skill, loss of skill, intervals and the skill criterion."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import clonal_skill as KS  # noqa: E402
import main_study_analysis as MAIN_A  # noqa: E402

FAMILIES = {'C-dev': ('blood_transplanted', 'blood_cytokine_culture', 'blood_lsk_culture', 'reprogramming', 'ventral_midbrain', 'cord_blood',), 'C-conf': ('blood_in_vitro', 'reprogramming_2', 'cancer_persisters', 'stem_cell_transplant', 'mouse_marrow_2', 'zebrafish_brain', 'postnatal_forebrain', 'brain_organoid', 'neural_culture_1', 'neural_culture_2',)}
SOURCE = {'blood_lsk_culture': 'CellTag-multi', 'reprogramming': 'CellTag-multi', 'neural_culture_1': 'SISBAR', 'neural_culture_2': 'SISBAR'}
RULE_K = (0.01, 0.02)
BOOT = 2000


def t975(k):
    from scipy.stats import t as tdist
    return float(tdist.ppf(0.975, k - 1))


def clone_weights(grp_id):
    clones_all = np.unique(grp_id)
    rng = np.random.default_rng(0)
    W = np.array([np.bincount(np.searchsorted(clones_all, rng.choice(clones_all, len(clones_all))),
                              minlength=len(clones_all)) for _ in range(BOOT)], float)
    return clones_all, W


def skills_of_draws(Z, mats, W, clones_all):
    """Point skill per draw and its clone-bootstrap replicates, for each estimate in mats (R x n_scored x K)."""
    rp = np.arange(len(Z['scored']))
    out = {}
    for e, M in mats.items():
        pts, boots = [], []
        for s in range(M.shape[0]):
            u, am, af = KS.skill_parts(Z, rp, M[s])
            idx = np.searchsorted(clones_all, u)
            pts.append(1.0 - am.sum() / af.sum())
            Wc = W[:, idx]
            boots.append(1.0 - (Wc @ am) / (Wc @ af))
        out[e] = (np.array(pts), np.stack(boots, axis=1))      # (R,), (BOOT, R)
    return out


def loss_interval(per_pop, a, b):
    """A skill difference a - b, populations weighted equally, with two intervals within the cohort:
    ci95, the shared rules': draws only (the delete-one-draw jackknife within each population, which for a mean over draws is the
    draws' variance over R); ci95_clones_and_draws, beside: rules_on_design's clone bootstrap plus that."""
    pts = np.array([p[a][0] - p[b][0] for p in per_pop])                      # (P, R)
    loss = float(pts.mean())
    boot = np.mean([(p[a][1] - p[b][1]).mean(1) for p in per_pop], axis=0)   # (BOOT,)
    var_c = float(np.var(boot, ddof=1))
    var_d = float(sum(np.var(pts[q], ddof=1) / pts.shape[1] for q in range(len(per_pop))) / len(per_pop) ** 2)
    z = 1.959963984540054
    hd, hb = z * math.sqrt(var_d), z * math.sqrt(var_c + var_d)
    return dict(value=loss, ci95=[loss - hd, loss + hd], ci95_clones_and_draws=[loss - hb, loss + hb],
                var_clones=var_c, var_draws=var_d)


def across_two_sided(values):
    v = np.asarray(values, float)
    k = len(v)
    if k < 2:
        return None
    m = float(v.mean())
    h = t975(k) * float(v.std(ddof=1)) / math.sqrt(k)
    return [m - h, m + h]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tasks', type=Path, required=True)
    ap.add_argument('--bundles', type=Path, required=True)
    ap.add_argument('--json', type=Path, required=True)
    ap.add_argument('--md', type=Path, required=True)
    a = ap.parse_args()
    by = defaultdict(list)
    for r in MAIN_A.read_tasks(a.tasks):
        by[(r['cohort'], int(r['pop']), float(r['f']))].append(r)
    fulls, clonal, cw, per_f, sk_f, missing = {}, {}, {}, defaultdict(dict), defaultdict(dict), []
    for (cohort, pop, f), rows in sorted(by.items()):
        fp = a.out / 'full' / ('%s.npz' % cohort)
        if not fp.exists():
            missing.append('full/' + cohort)
            continue
        if cohort not in fulls:
            fulls[cohort] = MAIN_A.load_npz(fp)['H_full']
            clonal[cohort] = KS.load_clonal(a.bundles / ('%s.npz' % cohort))
            cw[cohort] = clone_weights(clonal[cohort]['grp_id'])
        paths = [a.out / 'draws' / cohort / ('%s.npz' % r['task']) for r in sorted(rows, key=lambda r: int(r['draw']))]
        absent = [p.name for p in paths if not p.exists()]
        if absent:
            missing += absent
            continue
        draws = [MAIN_A.load_npz(p) for p in paths]
        terms, ok = MAIN_A.group_terms(fulls[cohort], draws)
        per_f[(cohort, f)][pop] = dict(terms=terms, ok=int(ok.sum()))
        mats = {'GA': np.stack([d['H_ga'] for d in draws]), 'GA-w': np.stack([d['H_gaw'] for d in draws]),
                'twin': np.stack([d['H_twin'] for d in draws]), 'full': fulls[cohort][None]}
        clones_all, W = cw[cohort]
        sk_f[(cohort, f)][pop] = skills_of_draws(clonal[cohort], mats, W, clones_all)
    res = dict(study='clonal', missing=missing[:50], n_missing=len(missing), cohorts={}, families={})
    for (cohort, f), per in sorted(per_f.items()):
        groups = sorted(per)
        rd = MAIN_A.cohort_reading(groups, per, 'GA-w')
        sp = [sk_f[(cohort, f)][g] for g in groups]
        full_pt = sp[0]['full'][0][0]
        for p in sp:                                   # the unthinned answer's skill, repeated over draws
            R = len(p['GA'][0])
            p['full_r'] = (np.full(R, full_pt), np.repeat(p['full'][1], R, axis=1))
        rd['K'] = loss_interval(sp, 'GA', 'GA-w')
        rd['K_vs_twin'] = loss_interval(sp, 'twin', 'GA-w')
        rd['K_vs_unthinned'] = loss_interval(sp, 'full_r', 'GA-w')
        rd['skill'] = dict(full=float(full_pt), GA=float(np.mean([p['GA'][0].mean() for p in sp])),
                           GA_w=float(np.mean([p['GA-w'][0].mean() for p in sp])),
                           twin=float(np.mean([p['twin'][0].mean() for p in sp])))
        rd['n_populations'] = len(groups)
        res['cohorts'].setdefault(MAIN_A.ftag(f), {})[cohort] = rd
    for fk, rows in res['cohorts'].items():
        res['families'][fk] = {}
        for fam, cs in FAMILIES.items():
            fr = MAIN_A.family_reading(rows, cs)
            counting = fr['counting']
            k = MAIN_A.across([rows[c]['K']['value'] for c in counting])
            if fr['enough'] and k.get('upper') is not None:
                k['holds'] = bool(k['mean'] <= RULE_K[0] and k['upper'] < RULE_K[1])
                two = across_two_sided([rows[c]['K']['value'] for c in counting])
                k['ci95_two_sided'] = two
                k['outcome'] = 'holds' if k['holds'] else ('loss shown' if two and two[0] > 0 else 'no decision')
            else:
                k['holds'] = False
                k['outcome'] = 'no decision'
            fr['K'] = k
            fr['K_vs_twin'] = MAIN_A.across([rows[c]['K_vs_twin']['value'] for c in counting])
            fr['K_vs_unthinned'] = MAIN_A.across([rows[c]['K_vs_unthinned']['value'] for c in counting])
            loo = {}
            for src in sorted(set(SOURCE.get(c, c) for c in counting)):
                keep = [c for c in counting if SOURCE.get(c, c) != src]
                if len(keep) >= 2:
                    loo[src] = MAIN_A.across([rows[c]['K']['value'] for c in keep])
            fr['K_leave_one_source_out'] = loo
            res['families'][fk][fam] = fr
    with open(a.json, 'w') as fh:
        json.dump(res, fh, indent=1, default=float)
    L = ['# clonal: rule K on the clonal cohorts (summary)', '']
    for fk in sorted(res['families'], key=float, reverse=True):
        L += ['## f = %s' % fk, '', '| Family | counting | K mean | K upper | K | S mean | S upper | S | P upper |',
              '|---|---|---|---|---|---|---|---|---|']
        for fam in FAMILIES:
            fr = res['families'][fk][fam]
            k, s, p = fr['K'], fr.get('S', {}), fr.get('P', {})
            L.append('| %s | %d of %d | %s | %s | %s | %s | %s | %s | %s |' % (
                fam, len(fr['counting']), len(fr['cohorts']), MAIN_A.fmt(k.get('mean')), MAIN_A.fmt(k.get('upper')),
                k.get('outcome'), MAIN_A.fmt(s.get('mean')), MAIN_A.fmt(s.get('upper')), s.get('outcome', '—'),
                MAIN_A.fmt(p.get('upper'))))
        L.append('')
    a.md.write_text('\n'.join(L) + '\n')
    print('missing %d; cohort readings %d' % (len(missing), sum(len(v) for v in res['cohorts'].values())))


if __name__ == '__main__':
    main()
