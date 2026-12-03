"""Exact integer row and column margins with deterministic tie resolution."""
import numpy as np
from scipy import sparse


def integer_counts(counts):
    x = counts.toarray() if sparse.issparse(counts) else np.asarray(counts)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all() or np.any(x < 0) or np.any(x != np.floor(x)):
        raise ValueError('Counts must be a finite nonnegative integer matrix')
    if np.max(x) > np.iinfo(np.int64).max // x.size:
        raise ValueError('Counts exceed the exact int64 accumulation range')
    return x.astype(np.int64, copy=True)


def apportion(weights, total):
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or not np.isfinite(w).all() or np.any(w < 0) or total < 0 or int(total) != total:
        raise ValueError('Expected nonnegative weights and an integer total')
    if w.sum() == 0:
        if total:
            raise ValueError('Positive mass requires positive weights')
        return np.zeros(len(w), dtype=np.int64)
    ideal = w / w.sum() * int(total)
    out = np.floor(ideal).astype(np.int64)
    left = int(total) - int(out.sum())
    if left:
        out[np.argsort(-(ideal - out), kind='stable')[:left]] += 1
    return out


def allocate_columns(template, columns):
    """Scale empirical columns and resolve fractional cells by largest remainder."""
    x = integer_counts(template)
    columns = np.asarray(columns)
    if columns.shape != (x.shape[1],) or np.any(columns < 0) or np.any(columns != np.floor(columns)):
        raise ValueError('Invalid column margins')
    depth = x.sum(axis=1)
    if int(columns.sum()) != int(depth.sum()):
        raise ValueError('Row and column masses differ')
    for lo in range(0, x.shape[1], 512):
        hi = min(x.shape[1], lo + 512)
        w = x[:, lo:hi].astype(float)
        sums = w.sum(axis=0)
        zero = sums == 0
        w[:, zero] = depth[:, None]
        sums[zero] = depth.sum()
        ideal = w / np.maximum(sums, 1)[None, :] * columns[None, lo:hi]
        v = np.floor(ideal).astype(np.int64)
        left = columns[lo:hi] - v.sum(axis=0)
        order = np.argsort(-(ideal - v), axis=0, kind='stable')
        rr, cc = np.nonzero(np.arange(len(x))[:, None] < left[None, :])
        v[order[rr, cc], cc] += 1
        x[:, lo:hi] = v
    return x


def _capacity_share(capacity, amount):
    """Hamilton allocation with evenly spaced decisions among equal remainders."""
    total = int(capacity.sum())
    if amount == total:
        return capacity.copy()
    if int(capacity.max(initial=0)) * amount <= np.iinfo(np.int64).max:
        numerator = capacity * amount
        values, remainder = np.divmod(numerator, total)
    else:
        pairs = [divmod(int(c) * amount, total) for c in capacity]
        values = np.array([v for v, _ in pairs], dtype=np.int64)
        remainder = np.array([r for _, r in pairs], dtype=np.int64)
    left = amount - int(values.sum())
    if left:
        cutoff = np.partition(remainder, len(remainder) - left)[-left]
        above = remainder > cutoff
        values[above] += 1
        ties = np.flatnonzero(remainder == cutoff)
        needed = left - int(above.sum())
        chosen = ((2 * np.arange(needed) + 1) * len(ties)) // (2 * needed)
        values[ties[chosen]] += 1
    return values


def swap_transport(counts, row_totals, reservoir_mask=None):
    """Pair surplus and deficit cells within depth order, retaining every column.

    Reservoir capacity is apportioned proportionally first. A transfer between two
    cells in one gene changes row mass and leaves column mass unchanged.
    """
    x = integer_counts(counts)
    rows = np.asarray(row_totals, dtype=np.int64)
    if rows.shape != (len(x),) or np.any(rows < 0) or rows.sum() != x.sum():
        raise ValueError('Incompatible row margins')
    residual = rows - x.sum(axis=1)
    order = np.argsort(rows, kind='stable')
    donors = order[residual[order] < 0]
    receivers = order[residual[order] > 0]
    reservoir = np.zeros(x.shape[1], bool) if reservoir_mask is None else np.asarray(reservoir_mask, bool)
    if reservoir.shape != (x.shape[1],):
        raise ValueError('Invalid reservoir mask')
    groups = [np.flatnonzero(reservoir), np.flatnonzero(~reservoir)]
    i = j = 0
    while i < len(donors) and j < len(receivers):
        a, b = donors[i], receivers[j]
        amount = int(min(-residual[a], residual[b]))
        remaining = amount
        for gs in groups:
            capacity = x[a, gs]
            take = min(remaining, int(capacity.sum()))
            if take:
                values = _capacity_share(capacity, take)
                x[a, gs] -= values
                x[b, gs] += values
                remaining -= take
            if not remaining:
                break
        residual[a] += amount
        residual[b] -= amount
        i += residual[a] == 0
        j += residual[b] == 0
    if np.any(residual):
        raise RuntimeError('Integer row transport did not close')
    return x


def verify_dual_conservation(counts, row_totals, column_totals):
    x = integer_counts(counts)
    rows = np.asarray(row_totals)
    cols = np.asarray(column_totals)
    if rows.shape != (x.shape[0],) or cols.shape != (x.shape[1],):
        raise ValueError('Margin shapes differ')
    r = int(np.abs(x.sum(axis=1) - rows).sum())
    c = int(np.abs(x.sum(axis=0) - cols).sum())
    return dict(row_l1=r, column_l1=c, passed=r == 0 and c == 0)


def check_empirical_depth_conservation(counts, reference_counts):
    """Compare sorted empirical cell depths, independent of cell ordering.

    Equal matrix shapes are required. The relative discrepancy uses each
    reference order statistic with a unit denominator for zero depth cells.
    """
    def depths(matrix):
        x = matrix if sparse.issparse(matrix) else np.asarray(matrix)
        if x.ndim != 2 or not all(x.shape):
            raise ValueError('Counts must be a nonempty matrix')
        values = x.data if sparse.issparse(x) else x
        if not np.isfinite(values).all() or np.any(values < 0) or np.any(values != np.floor(values)):
            raise ValueError('Counts must be finite nonnegative integers')
        entries = max(1, values.size)
        if np.max(values, initial=0) > np.iinfo(np.int64).max // entries:
            raise ValueError('Counts exceed the exact int64 accumulation range')
        rows = np.asarray(x.sum(axis=1, dtype=np.int64)).ravel()
        return x.shape, np.sort(rows)
    shape, observed = depths(counts)
    reference_shape, expected = depths(reference_counts)
    if shape != reference_shape:
        raise ValueError('Count and reference shapes differ')
    difference = observed - expected
    row_l1 = int(np.abs(difference).sum())
    return dict(row_l1=row_l1, total_mass_diff=int(difference.sum()),
                max_quantile_rel_diff=float(np.max(np.abs(difference) / np.maximum(expected, 1))),
                conserved=bool(row_l1 == 0))
