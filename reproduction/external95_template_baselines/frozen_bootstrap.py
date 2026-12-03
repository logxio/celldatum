"""Frozen target-weighted family bootstrap (2,000 draws, seed 20261121)."""
import numpy as np
def paired(a, b, higher, draws=2000, seed=20261121):
    """Target-weighted difference, family-cluster percentile confidence interval."""
    if set(a) != set(b):
        raise ValueError(f'Unequal target coverage: {len(a)} versus {len(b)}')
    keys = sorted(a)
    if not keys:
        raise ValueError('Empty paired comparison')
    if any(a[k][1] != b[k][1] for k in keys):
        raise ValueError('Family assignments differ between paired methods')
    av = np.array([a[k][0] for k in keys], dtype=float)
    bv = np.array([b[k][0] for k in keys], dtype=float)
    if not np.isfinite(av).all() or not np.isfinite(bv).all():
        raise ValueError('Nonfinite paired measurements')
    delta = (av - bv) * (1 if higher else -1)
    families = np.array([a[k][1] for k in keys])
    unique, inverse = np.unique(families, return_inverse=True)
    total = np.bincount(inverse, weights=delta)
    counts = np.bincount(inverse)
    if draws < 2:
        raise ValueError('At least two bootstrap draws required')
    # Batches cap memory even when the family axis is much larger than S12.
    rng = np.random.default_rng(seed)
    sampled = []
    for start in range(0, draws, 64):
        ix = rng.integers(0, len(unique), (min(64, draws-start), len(unique)))
        sampled.extend(total[ix].sum(1) / counts[ix].sum(1))
    identifiable = len(unique) > 1
    low, high = np.quantile(sampled, [.025, .975])
    return dict(targets=len(keys), unique_targets=len({k[1] for k in keys}),
                family_clusters=len(unique), ours=float(av.mean()),
                comparator=float(bv.mean()), net_gain=float(delta.mean()),
                ci_low=float(low) if identifiable else None,
                ci_high=float(high) if identifiable else None,
                ci_identifiable=identifiable,
                wins=int((delta > 1e-12).sum()),
                ties=int((np.abs(delta) <= 1e-12).sum()),
                losses=int((delta < -1e-12).sum()), bootstrap_replicates=draws,
                higher_is_better=bool(higher))
