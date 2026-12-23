"""Residual shift of each sorted library and the likely cause where it misses the limit."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

LIBS = ['cancer_persisters', 'marrow_lin_neg', 'marrow_cd34_pos', 'mouse_marrow_kit_pos', 'fetal_liver_4', 'fetal_liver_3', 'fetal_liver_1', 'fetal_liver_2', 'crypt_lineage', 'fetal_marrow_1', 'fetal_marrow_2', 'fetal_marrow_3', 'fetal_marrow_4', 'fetal_marrow_5', 'fetal_marrow_6', 'fetal_marrow_7']
RECORDS = json.loads(os.environ.get('SORTED_RECORDS', '{}'))   # library: (earlier summary file, multiplexed)
TOL = 1e-6
LIMIT, UPPER = 0.25, 0.5


def c_val(H, Hs, idxs):
    acc = []
    for a in range(len(idxs)):
        for b in range(a + 1, len(idxs)):
            i, j = idxs[a], idxs[b]
            acc.append(float(((H - Hs[i]) * (H - Hs[j])).sum(1).mean()))
    return float(np.mean(acc))


def jack_ratio(H_w, H_u, T):
    """The records' e_S and its delete-one-draw jackknife."""
    R = T.shape[0]
    idx = list(range(R))
    cw, cu = c_val(H_w, T, idx), c_val(H_u, T, idx)
    es = cw / max(cu, 1e-12)
    jk = np.array([c_val(H_w, T, [i for i in idx if i != s]) / max(c_val(H_u, T, [i for i in idx if i != s]), 1e-12)
                   for s in range(R)])
    se = float(math.sqrt((R - 1.0) / R * float(((jk - jk.mean()) ** 2).sum())))
    return dict(C=cw, C_unw=cu, e_S=es, se_jack=se, ci95=[es - 1.96 * se, es + 1.96 * se])


def jack_twin(H_w, H_u, T, V):
    """e_tw, the guard's difference C_U - C_T, and their grouped delete-one jackknife (draw s of both sets)."""
    R = min(T.shape[0], V.shape[0])
    idx = list(range(R))

    def stats(ix):
        cw, cu, ct = c_val(H_w, T, ix), c_val(H_u, T, ix), c_val(H_u, V, ix)
        return cw, cu, ct, (cw - ct) / max(cu - ct, 1e-12) if cu - ct > 0 else float('nan'), cu - ct
    cw, cu, ct, et, dd = stats(idx)
    jk = [stats([i for i in idx if i != s]) for s in range(R)]
    je = np.array([x[3] for x in jk])
    jd = np.array([x[4] for x in jk])
    f = (R - 1.0) / R
    se_e = float(math.sqrt(f * float(((je - je.mean()) ** 2).sum()))) if np.isfinite(je).all() else float('nan')
    se_d = float(math.sqrt(f * float(((jd - jd.mean()) ** 2).sum())))
    guard = bool(dd - 1.96 * se_d > 0 and ct <= 0.25 * cu)
    return dict(C_W=cw, C_U=cu, C_T=ct, e_tw=et, se_tw=se_e, ci95_tw=[et - 1.96 * se_e, et + 1.96 * se_e],
                D=dd, se_D=se_d, D_lower95=dd - 1.96 * se_d, C_T_over_C_U=ct / max(cu, 1e-12), guard=guard,
                R=R)


def meets(point, upper):
    return bool(np.isfinite(point) and np.isfinite(upper) and point <= LIMIT and upper < UPPER)


def load_items(outs, lib, L, kind, n):
    H = []
    for r in range(n):
        name = 'sorted_%s_L%d_%s_%s.npz' % (lib, L, kind, r)
        p = next((Path(o) / name for o in outs if (Path(o) / name).exists()), None)
        if p is None:
            return None
        H.append(np.load(p)['H_ev'])
    return np.stack(H)


def load_est(outs, lib, L, name):
    p = next((Path(o) / ('sorted_%s_L%d_est_%s.npz' % (lib, L, name)) for o in outs
              if (Path(o) / ('sorted_%s_L%d_est_%s.npz' % (lib, L, name))).exists()), None)
    return None if p is None else np.load(p)['H_ev']


def record_of(records, lib):
    f, nested = RECORDS[lib]
    r = json.load(open(Path(records) / f))['cohorts'][lib]
    est = r['prop_r12']['estimators'] if nested else r
    return est, r


def reproduce(outs, records, lib):
    """Acceptance: the first 12 target draws at L = 15 give the record's anchor_max1_hc C, C_unw, e_S and se."""
    T = load_items(outs, lib, 15, 'tgt', 12)
    Hu, Hw = load_est(outs, lib, 15, 'unweighted'), load_est(outs, lib, 15, 'max1_hc')
    if T is None or Hu is None or Hw is None:
        return dict(ok=False, why='items missing')
    mine = jack_ratio(Hw, Hu, T)
    rec = record_of(records, lib)[0]['anchor_max1_hc']
    dev = {k: abs(mine[k] - rec[k]) / max(abs(rec[k]), 1e-12) for k in ('C', 'C_unw', 'e_S', 'se_jack')}
    return dict(ok=bool(max(dev.values()) <= TOL), max_rel_dev=max(dev.values()), mine=mine,
                record={k: rec[k] for k in ('C', 'C_unw', 'e_S', 'se_jack', 'ci95')})


def mode1_of(records, lib):
    """Mode 1 (sorted against unsorted cells of the same specimen), where the library has unsorted cells:
    specimen_summary.json, independent_ref.class_mode1_diag (Popescu F7 and F6)."""
    p = Path(records) / 'specimen_summary.json'
    if not p.exists():
        return None
    r = json.load(open(p))['cohorts'].get(lib) or {}
    ir = r.get('independent_ref') or {}
    return ir.get('class_mode1_diag') if ir.get('n_ref') else None


def descriptors(data, lib):
    """From the prepared library (sorted_libraries.prepare): size, gates, target sizes, and where the targets drop cells."""
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import scipy.sparse as sp
    import sorted_libraries
    origin, ci = {c: (o, i) for c, o, i in sorted_libraries.LIBS}[lib]
    d = sorted_libraries.prepare(np, sp, Path(data) / ('%s.npz' % lib), lib, origin, ci)
    g, eo = d['g_s'], d['eo_s']
    dropped = d['n_seq'] - d['n_target']
    trans = np.array([float((eo[g == k] < 0).mean()) if (g == k).any() else 0.0 for k in range(d['G'])])
    return dict(n_cells=int(len(g)), n_ungated=int((g < 0).sum()), G=int(d['G']), K=int(d['K']),
                n_eval=int(len(d['eval_local'])), n_target=int(d['n_target'].sum() + (g < 0).sum()),
                f_gate=[round(float(x), 4) for x in d['f_exact']], weight_ratio=float(1.0 / d['f_exact'].min()),
                transient_share_by_gate=[round(float(x), 3) for x in trans],
                transient_share_of_dropped=float((dropped * trans).sum() / dropped.sum()) if dropped.sum() else 0.0,
                k_pool={L: sorted_libraries.k_pool(d['f_exact'], L) for L in sorted_libraries.LS})


def label(s15, s60):
    """the study of sorted libraries, in order: N noise, Z meets once size is corrected, U unresolved, L meets with 60-cell lists,
    W fails both."""
    if not s15['guard']:
        return 'N'
    if meets(s15['e_tw'], s15['ci95_tw'][1]):
        return 'Z'
    if not s60['guard']:
        return 'U'
    if meets(s60['e_tw'], s60['ci95_tw'][1]):
        return 'L'
    return 'W'


LABEL_TEXT = {
    'N': "small-cell noise: the guard fails, so the sort's shift is not separable from what the targets' smaller size "
         "and resampling cause",
    'Z': "size: once the shift that the targets' smaller size causes is removed, the weights meet the limit",
    'L': 'intermediate-gate thinning: 15-cell lists are too short for the thinned gates; 60-cell lists meet the limit',
    'W': 'within-gate selection (by elimination): the miss stands with size removed and with 60-cell lists',
    'U': 'unresolved: the guard fails with 60-cell lists',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', nargs='+', required=True)
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--records', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--check', default=None)
    ap.add_argument('--json', default=None)
    ap.add_argument('--md', default=None)
    a = ap.parse_args()
    if a.check:
        print(json.dumps(reproduce(a.out, a.records, a.check), indent=1))
        return 0
    res = {}
    for lib in LIBS:
        rep = reproduce(a.out, a.records, lib)
        entry = dict(name=lib, reproduction=rep, descriptors=descriptors(a.data, lib))
        rec_est, rec = record_of(a.records, lib)
        entry['record_e_S'] = rec_est['anchor_max1_hc']['e_S']
        entry['record_ci95'] = rec_est['anchor_max1_hc']['ci95']
        entry['record_meets'] = meets(rec_est['anchor_max1_hc']['e_S'], rec_est['anchor_max1_hc']['ci95'][1])
        entry['mode2'] = rec.get('mode2_stratum_diag')
        entry['mode1'] = mode1_of(a.records, lib)
        by_L = {}
        for L in (15, 60):
            T = load_items(a.out, lib, L, 'tgt', 48)
            V = load_items(a.out, lib, L, 'twin', 48)
            Hu, Hw = load_est(a.out, lib, L, 'unweighted'), load_est(a.out, lib, L, 'max1_hc')
            if T is None or V is None or Hu is None or Hw is None:
                by_L[L] = None
                continue
            s = jack_ratio(Hw, Hu, T)
            s.update(jack_twin(Hw, Hu, T, V))
            s['meets_e_S'] = meets(s['e_S'], s['ci95'][1])
            s['meets_e_tw'] = meets(s['e_tw'], s['ci95_tw'][1])
            by_L[L] = s
        entry['by_L'] = by_L
        if not rep['ok']:
            entry['label'] = 'not-evaluable'
        elif by_L[15] is None or by_L[60] is None:
            entry['label'] = 'incomplete'
        else:
            entry['label'] = label(by_L[15], by_L[60])
        res[lib] = entry
    misses = [l for l in LIBS if l != 'fetal_marrow_7' and not res[l]['record_meets']]
    passes = [l for l in LIBS if l != 'fetal_marrow_7' and res[l]['record_meets']]
    summary = dict(misses=misses, passes=passes,
                   miss_labels={l: res[l]['label'] for l in misses},
                   pass_labels={l: res[l]['label'] for l in passes},
                   null_label=res['fetal_marrow_7']['label'],
                   counts={k: sum(res[l]['label'] == k for l in misses) for k in
                           ('N', 'Z', 'L', 'W', 'U', 'not-evaluable', 'incomplete')},
                   reproduced=sum(res[l]['reproduction']['ok'] for l in LIBS))
    out = dict(rule=dict(limit=LIMIT, upper=UPPER, tolerance=TOL, labels=LABEL_TEXT), summary=summary, libraries=res,
               written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, default=float))
    lines = ['# sorted summary (sorted): causes of the sorted-design misses', '',
             'Written %s from the items in %s.' % (out['written_utc'], ', '.join(a.out)), '',
             'Reproduced %d of 16 libraries (first 12 target draws, L = 15, against the records).' %
             summary['reproduced'], '',
             '| Library | Record e_S | L15 e_S (R=48) | C_T/C_U | guard | e_tw L15 [95%] | e_tw L60 [95%] | guard L60 | '
             'Label |', '|---|---|---|---|---|---|---|---|---|']
    for lib in misses + passes + ['fetal_marrow_7']:
        e = res[lib]
        s15, s60 = e['by_L'].get(15), e['by_L'].get(60)
        if s15 is None or s60 is None:
            lines.append('| %s (%s) | %.3f | – | – | – | – | – | – | %s |' % (e['name'], lib, e['record_e_S'], e['label']))
            continue
        lines.append('| %s (%s)%s | %.3f | %.3f | %.2f | %s | %.3f [%.3f, %.3f] | %.3f [%.3f, %.3f] | %s | %s |' % (
            e['name'], lib, '' if lib in misses else (' (met)' if lib in passes else ''), e['record_e_S'], s15['e_S'],
            s15['C_T_over_C_U'], 'holds' if s15['guard'] else 'fails', s15['e_tw'], s15['ci95_tw'][0],
            s15['ci95_tw'][1], s60['e_tw'], s60['ci95_tw'][0], s60['ci95_tw'][1],
            'holds' if s60['guard'] else 'fails', e['label']))
    lines += ['', 'Misses by label: ' + ', '.join('%s %d' % (k, v) for k, v in summary['counts'].items() if v), '']
    if a.md:
        Path(a.md).write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    sys.exit(main())
