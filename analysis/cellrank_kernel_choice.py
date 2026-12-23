"""Compares the versions of the kernel weights by their total error on the 22 earlier datasets."""
import json
import sys

import numpy as np
from scipy.stats import t

R = [json.load(open(p)) for p in sys.argv[1:5]]
assert [(r['kind'], r['k']) for r in R] == [('one', 15), ('one', 60), ('sort', 15), ('sort', 60)] and not any(r['n_missing'] for r in R)
C = R[0]['cohorts']
L = {x: np.array([[np.log(r['errors'][c][x]) for r in R] for c in C]) for x in ('W', 'DW', 'PW')}      # cohorts by settings
best = min(L, key=lambda x: L[x].mean())
d = (L[best] - L['W']).mean(axis=1)
h = float(t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
ci = [float(np.exp(d.mean() - h)), float(np.exp(d.mean() + h))]
out = dict(study='cellrank_kernel', cohorts=C, geometric_mean_error={x: dict(zip(('one15', 'one60', 'sort15', 'sort60'), np.exp(L[x].mean(axis=0)).tolist()), all=float(np.exp(L[x].mean()))) for x in L},
           best=best, best_over_W=dict(ratio=float(np.exp(d.mean())), ci95=ci), chosen='W' if best == 'W' or ci[1] >= 1 else best)
json.dump(out, open(sys.argv[5], 'w'), indent=1)
print(json.dumps(out, indent=1))
