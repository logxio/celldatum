"""Exact empirical 1D W1 by integrating the two empirical quantile functions."""
import numpy as np
from functools import lru_cache

@lru_cache(maxsize=64)
def _coupling(m, n):
    # Integer arithmetic avoids missing or double-counting common rational knots.
    knots = np.union1d(np.arange(m + 1, dtype=np.int64) * n,
                       np.arange(n + 1, dtype=np.int64) * m)
    return knots[:-1] // n, knots[:-1] // m, np.diff(knots) / float(m * n)

def w1_genes_exact(pred_log, truth_sorted):
    pred = np.asarray(pred_log, dtype=np.float64)
    truth = np.asarray(truth_sorted, dtype=np.float64)
    if pred.ndim != 2 or truth.ndim != 2 or pred.shape[1] != truth.shape[1]:
        raise ValueError('Expected two sample-by-gene matrices on the same gene axis')
    if min(len(pred), len(truth)) == 0 or not (np.isfinite(pred).all() and np.isfinite(truth).all()):
        raise ValueError('Empirical distributions must be nonempty and finite')
    if np.any(np.diff(truth, axis=0) < 0):
        raise ValueError('truth_sorted must be sorted along the sample axis')
    i, j, weights = _coupling(len(pred), len(truth))
    return np.sum(np.abs(np.sort(pred, axis=0)[i] - truth[j]) * weights[:, None], axis=0)

def unit_tests():
    from scipy.stats import wasserstein_distance
    rng = np.random.default_rng(55)
    cases=[]
    for m,n in [(2,3),(400,86),(400,129),(400,143),(400,298),(400,397),(400,400),(86,400),(1,3)]:
        for law in ['normal','ties','constant']:
            a,b = rng.normal(size=(m,41)),rng.normal(size=(n,41))
            if law=='ties': a,b=np.round(a),np.round(b)
            if law=='constant': a[:]=0.;b[:]=2.
            exact=w1_genes_exact(a,np.sort(b,axis=0))
            oracle=np.array([wasserstein_distance(a[:,g],b[:,g]) for g in range(a.shape[1])])
            err=float(np.max(np.abs(exact-oracle)))
            assert err < 1e-13, (m,n,law,err)
            cases.append(dict(m=m,n=n,law=law,max_error=err))
    got=float(w1_genes_exact(np.array([[0.],[10.]]),np.array([[0.],[1.],[2.]]))[0])
    assert abs(got-13/3)<1e-13
    return dict(cases=cases,max_error=max(c['max_error'] for c in cases),F18_example=got)
