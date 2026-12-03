"""Shared helpers for the Table S6 operator-ablation and non-identity PyDESeq2 experiments. Frozen inputs are read, never written."""
import os
for _k, _v in dict(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
                   NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1').items():
    os.environ[_k] = _v
import sys
import json
import time
import resource
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(os.environ.get('CELLDATUM_S6_OUT', 'table_s6_outputs')).resolve()
OUT.mkdir(parents=True, exist_ok=True)
# Frozen archived inputs (not bundled): generator clouds and the 2,000 gene sci-Plex2 count tables.
P21 = Path(os.environ.get('CELLDATUM_S6_GENERATIVE_DIR', 'inputs/generative')).resolve()  # generative_inputs/, generative_predictions/
S43 = Path(os.environ.get('CELLDATUM_S6_SCIPLEX_DIR', 'inputs/sciplex')).resolve()  # sciplex_g2000_counts.npz, sciplex_obs.csv, sciplex_pool_indices.npz
from celldatum.realize import realize_counts  # noqa: E402  (installed wheel)
from celldatum._core.nb import estimate_alpha  # noqa: E402

NORM = 1e4
START = time.time()


def peak_rss_gib():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**30 if sys.platform == 'darwin' else r / 2**20


def plain(v):
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return plain(v.tolist())
    if isinstance(v, np.generic):
        return plain(v.item())
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def save_json(name, obj):
    (OUT / name).write_text(json.dumps(plain(obj), indent=2, allow_nan=False) + '\n')


def log_matrix(x):
    x = np.asarray(x, dtype=np.float64)
    return np.log1p(x / np.maximum(x.sum(1, keepdims=True), 1) * NORM)


def de(logs, reference):
    """Two sided Wilcoxon rank sum per gene with BH; constant coordinates get p = 1 (convention of the archived generator benchmark)."""
    p = np.ones(logs.shape[1])
    for lo in range(0, len(p), 256):
        hi = min(lo + 256, len(p))
        a, b = logs[:, lo:hi], reference[:, lo:hi]
        active = np.maximum(a.max(0), b.max(0)) > np.minimum(a.min(0), b.min(0))
        if active.any():
            r = stats.mannwhitneyu(a[:, active], b[:, active], axis=0, alternative='two-sided',
                                   method='asymptotic', use_continuity=True)
            pp = np.ones(hi - lo)
            pp[active] = np.nan_to_num(r.pvalue, nan=1.0)
            p[lo:hi] = pp
    return dict(p=p, q=stats.false_discovery_control(p), delta=logs.mean(0) - reference.mean(0))


def set_f1(pred, truth):
    tp, fp, fn = int(np.sum(pred & truth)), int(np.sum(pred & ~truth)), int(np.sum(~pred & truth))
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else 1.0


# ---------------------------------------------------------------- operators
def alpha_hat(T):
    return np.maximum(estimate_alpha(T), 1e-3)


def _nb(rng, mu, a):
    return rng.poisson(rng.gamma(1 / a, mu * a + 1e-12)).astype(np.int64)


def uncalibrated(T, target, rng, kind, a=None):
    """Naive expm1 inverse of the log1p mean profile, per template depth (random-route convention)."""
    rows = T.sum(1)
    rate = np.expm1(np.clip(target, 0, None))
    mu = rows[:, None] * rate[None, :] / NORM
    if kind == 'nb':
        return _nb(rng, mu, (alpha_hat(T) if a is None else a)[None, :])
    if kind == 'poisson':
        return rng.poisson(mu).astype(np.int64)
    p = rate / rate.sum()
    return np.stack([rng.multinomial(int(r), p) for r in rows]).astype(np.int64)


def calibrated(T, c, rng, kind, a=None):
    """Independent draws from the CellDatum-calibrated gene proportions c / sum(c)."""
    rows = T.sum(1)
    p = c / c.sum()
    mu = rows[:, None] * p[None, :]
    if kind == 'nb':
        return _nb(rng, mu, (alpha_hat(T) if a is None else a)[None, :])
    if kind == 'poisson':
        return rng.poisson(mu).astype(np.int64)
    return np.stack([rng.multinomial(int(r), p) for r in rows]).astype(np.int64)


def seqgendiff(T, c, rng):
    """Bidirectional count thinning from real control cells toward column totals c (Gerard 2020 style)."""
    T = np.asarray(T, np.int64)
    s, r = T.sum(0), T.sum(1)
    R = r.sum()
    out = T.copy()
    down, up = c < s, c > s
    if down.any():
        out[:, down] = rng.binomial(T[:, down], (c[down] / s[down])[None, :])
    if up.any():
        out[:, up] = T[:, up] + rng.poisson(np.outer(r, (c[up] - s[up])) / R)
    return out


def seqgendiff_z(T, c, out):
    """z-scores of the realized column totals under the exact thinning law (mean c, analytic variance)."""
    s, r = T.sum(0), T.sum(1)
    var = np.zeros(len(c))
    down, up = c < s, c > s
    pr = np.where(down, c / np.maximum(s, 1), 1.0)
    var[down] = (T[:, down] * pr[down][None, :] * (1 - pr[down])[None, :]).sum(0)
    var[up] = (c[up] - s[up]).astype(float)
    ok = var > 0
    z = (out.sum(0) - c)[ok] / np.sqrt(var[ok])
    return float(z.mean()), float(z.std(ddof=1)), int(ok.sum())


def template_copula(T, Z):
    """Sort every gene column of Z onto the exact rank order of the real control column (ties: depth, then index)."""
    N, G = T.shape
    r = T.sum(1)
    idx = np.broadcast_to(np.arange(N)[:, None], (N, G))
    rr = np.broadcast_to(r[:, None], (N, G))
    order = np.lexsort((idx, rr, T), axis=0)
    out = np.empty_like(Z)
    np.put_along_axis(out, order, np.sort(Z, axis=0), axis=0)
    return out


def col_exact(Z, c, r, rng):
    """Integer adjustment so every column sums exactly to c; row depths are not conserved."""
    out = Z.copy()
    diff = c - out.sum(0)
    w = r / r.sum()
    for g in np.flatnonzero(diff):
        d = int(diff[g])
        if d > 0:
            out[:, g] += rng.multinomial(d, w)
        else:
            out[:, g] -= rng.multivariate_hypergeometric(out[:, g], -d)
    assert np.array_equal(out.sum(0), c) and out.min() >= 0
    return out


def mean_pdist(a, b):
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * (a @ b.T)
    return float(np.sqrt(np.maximum(d2, 0.0)).mean())


def energy(a, b, bb=None):
    return 2 * mean_pdist(a, b) - mean_pdist(a, a) - (mean_pdist(b, b) if bb is None else bb)


def w1_genes(pred_log, truth_sorted):
    """Exact empirical W1; retain the original driver interface."""
    from exact_w1 import w1_genes_exact
    return w1_genes_exact(pred_log, truth_sorted)
