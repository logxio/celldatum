"""Framework independent control calibrated NB count realization."""
import hashlib
from dataclasses import dataclass
from collections import OrderedDict
from threading import RLock
from typing import Any
import numpy as np
from scipy import sparse
from ._core.margins import integer_counts, apportion
from ._core.moments import calibrate_log1p_marginals, invert_log_mean
from ._validation import finite_real
from ._core.nb import NBDCDOT

inverse_control_calibrated = calibrate_log1p_marginals
MAX_WORKING_BYTES = int(3.5 * 1024**3)


def _check_memory(shape, max_working_bytes):
    max_working_bytes = finite_real('max_working_bytes', max_working_bytes, minimum=0, min_inclusive=False)
    if len(shape) != 2 or not all(shape):
        raise ValueError('Control counts must be a nonempty matrix')
    # Covers simultaneous NB/CDF/quantile arrays and the correlation block.
    estimate = int(shape[0]) * int(shape[1]) * 256 + int(shape[1]) * 64 * 16
    if max_working_bytes <= 0 or estimate > min(max_working_bytes, MAX_WORKING_BYTES):
        raise MemoryError(f'Estimated realization workspace {estimate} bytes exceeds the memory budget')


@dataclass(frozen=True)
class RealizationResult:
    counts: np.ndarray
    row_depth_max_err: int
    col_sum_max_err: int
    seed_variance: float
    dispersion_summary: dict[str, float]
    column_totals: np.ndarray
    row_depths: np.ndarray
    diagnostics: dict[str, Any]

    def to_dict(self):
        return dict(row_depth_max_err=self.row_depth_max_err,
                    col_sum_max_err=self.col_sum_max_err, seed_variance=self.seed_variance,
                    dispersion_summary=self.dispersion_summary, diagnostics=self.diagnostics,
                    method=self.diagnostics['bridge']+'+nb_dcdot_v2')


def nb_dcdot_v2(ntc_counts, column_totals, *, reservoir_mask=None, return_diagnostics=False):
    """Emit with the exact verified NB transport operator and integer margins."""
    _check_memory(getattr(ntc_counts, 'shape', np.shape(ntc_counts)), MAX_WORKING_BYTES)
    x = integer_counts(ntc_counts)
    return NBDCDOT(x, reservoir_mask=reservoir_mask).emit(
        column_totals, return_diagnostics=return_diagnostics)


_TEMPLATE = {}
_TEMPLATE_LOCK = RLock()
NORMALIZATION_CACHE_SIZE = 8


def clear_template_cache():
    """Release the retained control template and its bounded normalization LRU.

    In-flight calls own their fitted snapshot and finish independently.
    """
    with _TEMPLATE_LOCK:
        _TEMPLATE.clear()


def _template_state(x, reservoir_mask, normalization=1e4):
    """Return one fitted snapshot and one normalization snapshot atomically.

    Emission never writes fitted state. The lock protects fitting and LRU access,
    while numerical emission uses local references outside the lock.
    """
    mask = None if reservoir_mask is None else np.asarray(reservoir_mask, bool).tobytes()
    key = (x.shape, hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=16).digest(), mask)
    norm = float(normalization)
    with _TEMPLATE_LOCK:
        if _TEMPLATE.get('key') != key:
            model = NBDCDOT(x, reservoir_mask=reservoir_mask)
            _TEMPLATE.clear()
            _TEMPLATE.update(key=key, model=model, normalizations=OrderedDict())
        model = _TEMPLATE['model']
        normalizations = _TEMPLATE['normalizations']
        if norm not in normalizations:
            rows, cols = x.sum(1), x.sum(0)
            ctrl_log_matrix = np.log1p(x / rows[:, None] * norm)
            control_log = ctrl_log_matrix.mean(0)
            control_cpm = cols / x.sum() * 1e6
            for value in (ctrl_log_matrix, control_log, control_cpm):
                value.flags.writeable = False
            normalizations[norm] = (ctrl_log_matrix, control_log, control_cpm, None)
            if len(normalizations) > NORMALIZATION_CACHE_SIZE:
                normalizations.popitem(last=False)
        normalizations.move_to_end(norm)
        return model, normalizations, normalizations[norm]


def _template_model(x, reservoir_mask, normalization=1e4):
    """Compatibility helper for the standalone quadrature/timing reproducer."""
    return _template_state(x, reservoir_mask, normalization)[0]


def _cache_denominators(normalizations, norm, state, denominators):
    # A local cache may outlive the global slot, or its norm may have been evicted.
    # Never resurrect an evicted entry or mutate an array seen by another caller.
    denominators.flags.writeable = False
    with _TEMPLATE_LOCK:
        if normalizations.get(norm) is state:
            normalizations[norm] = (*state[:3], denominators)


def _cloud_copula(cloud, rows, u_ctrl, ctrl_log=None):
    """Permute control NB PIT values within depth strata using row-centered clouds."""
    if (ctrl_log is not None and cloud.shape == ctrl_log.shape
            and np.allclose(cloud, ctrl_log, atol=1e-6, rtol=1e-5)):
        return u_ctrl.copy()
    m, n = len(cloud), len(rows)
    if m == n:
        picked = np.arange(n)
    else:
        proxy = np.maximum(np.expm1(np.clip(cloud, -20.0, 30.0)), 0.0).sum(1)
        cloud_order = np.argsort(proxy, kind='stable')
        template_rank = np.empty(n, np.int64)
        template_rank[np.argsort(rows, kind='stable')] = np.arange(n)
        picked = cloud_order[np.minimum(((template_rank + .5) * m / n).astype(np.int64), m - 1)]
    residual = cloud[picked] - cloud[picked].mean(1, keepdims=True)
    order_r = np.argsort(rows, kind='stable')
    width = min(n, max(16, int(round(np.sqrt(n)))))
    strata = [order_r[i:i + width] for i in range(0, n, width)]
    if len(strata) > 1 and len(strata[-1]) < max(8, width // 2):
        tail = strata.pop()
        strata[-1] = np.concatenate((strata[-1], tail))
    u_out = np.empty_like(u_ctrl)
    for subset in strata:
        u_sorted = np.sort(u_ctrl[subset], axis=0)
        ord_sub = np.lexsort((u_ctrl[subset], residual[subset]), axis=0)
        sub_out = np.empty_like(u_sorted)
        np.put_along_axis(sub_out, ord_sub, u_sorted, axis=0)
        u_out[subset] = sub_out
    return np.clip(u_out, np.finfo(float).eps, 1.0 - np.finfo(float).eps)


def realize_counts(ntc_counts, target_log_mean=None, *, target_cpm=None,
                   column_totals=None, normalization=1e4, reservoir_mask=None,
                   seed=None, max_working_bytes=MAX_WORKING_BYTES, reference_cloud=None):
    """Compile a gene vector into exact int64 counts with empirical cell depths.

    target_log_mean is mean log1p(normalization * counts / cell_depth).
    The calibrated inverse returns CPM under frozen control depths. Alternatively
    target_cpm is an arithmetic intensity vector, or column_totals specifies
    exact integer masses. Specify exactly one of these three representations.
    seed is accepted for pipeline compatibility; the operator uses no RNG.
    reference_cloud is an optional M x G matrix of per cell log1p predictions from
    a distributional generator. Column margins still come from the calibrated
    inverse (the cloud mean when no target is given); the cloud's per gene mid
    ranks replace the control copula so cell level structure survives while row
    depths and column sums stay exact. A cloud equal to the control log matrix
    returns the control counts unchanged. None keeps the control copula.
    """
    shape = getattr(ntc_counts, 'shape', np.shape(ntc_counts))
    _check_memory(shape, max_working_bytes)
    x = integer_counts(ntc_counts)
    if x.max() * float(x.size) > 2**52:
        raise ValueError('Exact arithmetic budget exceeded')
    rows, original_cols = x.sum(1), x.sum(0)
    if np.any(rows <= 0):
        raise ValueError('Every template cell needs positive depth')
    normalization = finite_real('normalization', normalization, minimum=0, min_inclusive=False)
    cloud = None
    if reference_cloud is not None:
        cloud = np.asarray(reference_cloud, float)
        if (cloud.ndim != 2 or cloud.shape[1] != original_cols.shape[0] or not cloud.shape[0]
                or not np.isfinite(cloud).all()):
            raise ValueError('reference_cloud must be a finite cells x genes matrix on the control gene axis')
        if target_log_mean is None and target_cpm is None and column_totals is None:
            target_log_mean = np.clip(cloud.mean(0), 0.0, np.log1p(normalization))
    if sum(v is not None for v in [target_log_mean, target_cpm, column_totals]) != 1:
        raise ValueError('Specify exactly one of target_log_mean, target_cpm, column_totals')
    model, normalizations, state = _template_state(x, reservoir_mask, normalization)
    alpha = model.alpha
    ctrl_log_matrix, control_log, control_cpm, denominators = state
    if column_totals is not None:
        c = np.asarray(column_totals)
        if (c.shape != original_cols.shape or not np.isfinite(c).all() or
                np.any(c < 0) or np.any(c != np.floor(c)) or np.any(c > rows.sum()) or
                sum(int(v) for v in c) != int(rows.sum())):
            raise ValueError('Integer column totals must equal the template total mass')
        columns = c.astype(np.int64)
    else:
        if target_log_mean is not None:
            prediction = np.asarray(target_log_mean, float)
            if prediction.shape != original_cols.shape:
                raise ValueError('target_log_mean must match the gene axis')
            if denominators is None and not np.array_equal(prediction, control_log):
                denominators = np.array([invert_log_mean(y, a, rows, normalization)
                                         for y, a in zip(control_log, alpha)])
                _cache_denominators(normalizations, float(normalization), state, denominators)
            mass = inverse_control_calibrated(prediction, control_log, control_cpm,
                                              alpha, rows, normalization, control_denominators=denominators)
            # Exact reference null is retained before floating point apportionment.
            if np.array_equal(prediction, control_log):
                columns = original_cols.copy()
            else:
                columns = apportion(mass, int(rows.sum()))
        else:
            mass = np.asarray(target_cpm, float)
            if mass.shape != original_cols.shape:
                raise ValueError('target_cpm must match the gene axis')
            columns = apportion(mass, int(rows.sum()))
    u = model.u if cloud is None else _cloud_copula(cloud, rows, model.u, ctrl_log_matrix)
    counts, diag = model.emit(columns, u=u, return_diagnostics=True)
    bridge = ('inverse_control_calibrated' if target_log_mean is not None else
              'arithmetic_cpm' if target_cpm is not None else 'explicit_column_totals')
    diag.update(bridge=bridge, cells=len(x), genes=x.shape[1], normalization=float(normalization))
    diag['coupling'] = 'control_copula'
    if cloud is not None:
        diag.update(coupling='reference_cloud_rank', cloud_cells=int(len(cloud)))
    rerr = int(np.max(np.abs(counts.sum(1) - rows)))
    cerr = int(np.max(np.abs(counts.sum(0) - columns)))
    if rerr or cerr:
        raise ArithmeticError('Integer margins must close exactly')
    summary = dict(min=float(alpha.min()), median=float(np.median(alpha)),
                   max=float(alpha.max()), mean=float(alpha.mean()))
    return RealizationResult(counts, rerr, cerr, 0.0, summary, columns.copy(), rows.copy(), diag)


def realize_anndata(control, target_log_mean=None, *, layer=None, count_layer=None, inplace=False, **kwargs):
    """Return an AnnData compatible copy containing realized integer counts.

    Objects exposing X, copy(), layers and uns work without importing anndata.
    A count matrix is converted to AnnData through the optional dependency.
    layer selects the control count layer; output X always contains counts.
    count_layer selects an additional output layer. An existing counts layer is
    always synchronized with X; unrelated layers and raw remain unchanged.
    """
    if hasattr(control, 'X'):
        obj = control if inplace else control.copy()
        counts = control.X if layer is None else control.layers[layer]
    else:
        try:
            import anndata as ad
        except ImportError as exc:
            raise ImportError('Install celldatum[anndata] to construct AnnData from a matrix') from exc
        counts = control
        obj = ad.AnnData(X=sparse.csr_matrix(control))
    result = realize_counts(counts, target_log_mean, **kwargs)
    obj.X = result.counts
    if hasattr(obj, 'layers'):
        output_layers = {'counts'} if 'counts' in obj.layers else set()
        if count_layer is not None:
            output_layers.add(count_layer)
        for name in output_layers:
            obj.layers[name] = result.counts.copy()
    if not hasattr(obj, 'uns'):
        obj.uns = {}
    obj.uns['celldatum'] = result.to_dict()
    return obj
