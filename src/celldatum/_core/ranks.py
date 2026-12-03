"""Pooled tie Wilcoxon statistics and whole family BH transactions."""
import numpy as np
from scipy.stats import norm, false_discovery_control
from .._validation import finite_real


def wilcoxon_z(values, sorted_reference):
    x = np.asarray(values, float)
    ref = np.asarray(sorted_reference, float)
    n, m = len(x), len(ref)
    v, c = np.unique(x, return_counts=True)
    lo = np.searchsorted(ref, v, side='left')
    hi = np.searchsorted(ref, v, side='right')
    u = .5 * np.sum(c * (lo + hi))
    _, rc = np.unique(ref, return_counts=True)
    c = c.astype(float)
    r = (hi - lo).astype(float)
    rc = rc.astype(float)
    ties = np.sum(rc**3 - rc) + np.sum((r + c)**3 - r**3 - c)
    variance = n * m / 12 * (n + m + 1 - ties / ((n + m) * (n + m - 1)))
    delta = u - n * m / 2
    return float(np.sign(delta) * max(abs(delta) - .5, 0) / np.sqrt(variance)) if variance > 0 else 0.


def rank_pvalues(counts, reference_counts, tested_mask):
    """Return signed z and two sided raw p in log1p(CPM) coordinates."""
    x = np.asarray(counts)
    ref = np.asarray(reference_counts)
    xd = x.sum(axis=1)
    rd = ref.sum(axis=1)
    if np.any(xd <= 0) or np.any(rd <= 0):
        raise ValueError('Rank tests require positive cell depths')
    gs = np.flatnonzero(tested_mask)
    z = np.array([wilcoxon_z(np.log1p(x[:, g] * (1e6 / xd)), np.sort(np.log1p(ref[:, g] * (1e6 / rd)))) for g in gs])
    return z, 2 * norm.sf(np.abs(z))


def transactional_bh_guard(parent, proposal, evaluate_pvalues, *, alpha=.05):
    """Commit one dual margin proposal only when all BH calls remain identical.

    The callback must return raw p for the complete tested family in fixed order.
    Both acceptance and rollback return a fresh integer matrix and diagnostics.
    """
    finite_real('alpha', alpha, minimum=0, maximum=1,
                min_inclusive=False, max_inclusive=False)
    a = np.asarray(parent)
    b = np.asarray(proposal)
    if a.shape != b.shape or not np.array_equal(a.sum(0), b.sum(0)) or not np.array_equal(a.sum(1), b.sum(1)):
        raise ValueError('A BH transaction must preserve both integer margins')
    if np.any(b < 0) or np.any(b != np.floor(b)):
        raise ValueError('Invalid proposed counts')
    pa = np.asarray(evaluate_pvalues(a), float)
    pb = np.asarray(evaluate_pvalues(b), float)
    if pa.shape != pb.shape or pa.ndim != 1 or not len(pa) or not np.isfinite(pa).all() or not np.isfinite(pb).all():
        raise ValueError('Expected complete finite p value families')
    if np.any(pa < 0) or np.any(pa > 1) or np.any(pb < 0) or np.any(pb > 1):
        raise ValueError('P values must lie between zero and one')
    before = false_discovery_control(pa) < alpha
    after = false_discovery_control(pb) < alpha
    flips = int(np.count_nonzero(before != after))
    return (b if flips == 0 else a).copy(), dict(accepted=flips == 0, proposed_cflip=flips, cflip=0, family_size=len(pa))
