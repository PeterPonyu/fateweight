"""Collects the runs on large graphs: iterations, times, agreement of the solvers and their slopes."""
import json
import sys
from pathlib import Path

import numpy as np

SIZES = (100000, 300000, 1000000, 3000000, 10000000)
res = {'missing': [], 'rows': [], 'slopes': {}, 'criteria': {}}
rec = {}
for g in ('wide', 'edge'):
    for s in ('blood_transplanted', 'reprogramming'):
        for n in SIZES:
            p = Path(sys.argv[1]) / f'{g}_{s}_{n}.json'
            if not p.exists():
                res['missing'].append(f'{g} {s} {n}')
                continue
            r = rec[g, s, n] = json.load(open(p))
            k = dict(arm=g, source=s, n_target=n, n=r['n'], components=r['n_components'],
                     largest_share=r['largest_component_share'], reached=r['transient_reached_share'], nnz=r['nnz_M'],
                     fallback_share=r['knn_fallback_rows'] / r['n'], t_knn=r['seconds_knn_gpu'], t_system=r['seconds_system'],
                     t_gpu=r['seconds_pcg_gpu'], its=r['pcg_iterations'], t_cpu=r.get('seconds_amg_cpu'), gpu_vs_cpu=r.get('max_abs_diff'),
                     gpu_vs_tight=r['max_abs_diff_gpu_vs_tight'], cpu_vs_tight=r.get('max_abs_diff_cpu_vs_tight'),
                     lists_identical=r.get('knn_rows_identical'), peak_gb=r['gpu_peak_gb'], rss_gb=r['max_rss_gb'])
            res['rows'].append(k)
R = res['rows']
for g in ('wide', 'edge'):
    for s in ('blood_transplanted', 'reprogramming'):
        q = [r for r in R if r['arm'] == g and r['source'] == s]
        x, y = np.log([r['n'] for r in q]), np.log([r['its'] for r in q])
        res['slopes'][f'{g} {s}'] = dict(sizes=len(q), slope=float(np.polyfit(x, y, 1)[0]), first=q[0]['its'], last=q[-1]['its'], last_n=q[-1]['n'])
    q = [r for r in R if r['arm'] == g]
    a = [r for r in q if r['gpu_vs_cpu'] is not None]
    res['criteria'][g] = dict(A_max=max(r['gpu_vs_cpu'] for r in a), A=all(r['gpu_vs_cpu'] <= 1e-9 for r in a), A_runs=len(a),
                              A_fail=[(r['source'], r['n_target'], r['gpu_vs_cpu'], r['gpu_vs_tight'], r['cpu_vs_tight']) for r in a if r['gpu_vs_cpu'] > 1e-9],
                              B_min=min(r['reached'] for r in q), B=all(r['reached'] >= 0.999 for r in q),
                              B_fail=[(r['source'], r['n_target'], r['reached']) for r in q if r['reached'] < 0.999],
                              speedup_1e6=[round(r['t_cpu'] / r['t_gpu'], 1) for r in a if r['n_target'] >= 1e6],
                              max_fallback=max(r['fallback_share'] for r in q))
json.dump(res, open(sys.argv[2], 'w'), indent=1)
print('missing', res['missing'])
f = lambda v, p='%.3g': '-' if v is None else p % v
print('arm  src       n    comps  reached   fallback    knn s  sys s  gpu s   its    cpu s  gpu-cpu  gpu-tight cpu-tight  GB')
for r in R:
    print('%s %s %9d %6d %.6f %.2e %8.1f %6.1f %6.2f %5d %8s %8s %8s %8s %5.1f' % (r['arm'], r['source'], r['n'], r['components'], r['reached'], r['fallback_share'], r['t_knn'], r['t_system'], r['t_gpu'], r['its'], f(r['t_cpu'], '%.0f'), f(r['gpu_vs_cpu']), f(r['gpu_vs_tight']), f(r['cpu_vs_tight']), r['peak_gb']))
print(json.dumps(res['slopes'], indent=0)); print(json.dumps(res['criteria'], indent=0))
