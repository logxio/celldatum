"""Support stratified cis operators and bilateral capacity bridges.

Calibration arrays are out of fold predictions on training data. Prediction
arrays contain log expression deltas relative to a supplied control anchor.
"""
from dataclasses import dataclass
import numpy as np
from ._core import anchor as _core_anchor
from ._validation import finite_real, validated_labels, validate_gene_axis


def _matrix(value, name):
    x = np.asarray(value, dtype=float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError(f'{name} must be a finite nonempty matrix')
    return x


def _mask(value, shape):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind != 'b':
        raise ValueError('cis_mask must be boolean and match the prediction matrix')
    return x


def _seen(value, rows):
    if value is None:
        return None
    x = np.asarray(value)
    if x.shape != (rows,) or x.dtype.kind != 'b':
        raise ValueError('seen_mask must be a boolean row vector')
    return x


def _anchor(value, shape):
    if value is None:
        return np.zeros(shape)
    x = np.asarray(value, float)
    if x.shape not in [(shape[1],), shape] or not np.isfinite(x).all():
        raise ValueError('control_anchor must match the gene axis or prediction matrix')
    return np.broadcast_to(x, shape).copy()


@dataclass(frozen=True)
class BasisDecomposition:
    control_anchor: np.ndarray
    cis_component: np.ndarray
    trans_component: np.ndarray

    @property
    def prediction(self):
        return self.control_anchor + self.cis_component + self.trans_component

    def __getitem__(self, key):
        return getattr(self, key)


class StratifiedCisTransBasis:
    """Fit the exact bounded cis operator separately by source support.

    fit consumes OOF deltas and truth deltas, never evaluation truth. The
    original operator's minimum support of five cis entries is retained.
    trans coordinates are preserved exactly. Orthogonality is coordinatewise.
    """
    def __init__(self, ridge=0.05):
        finite_real('ridge', ridge)
        self.ridge = float(ridge)

    def fit(self, base_oof, cis_oof, y, cis_mask, seen_mask=None, control_anchor=None):
        base = _matrix(base_oof, 'base_oof')
        cis, truth = _matrix(cis_oof, 'cis_oof'), _matrix(y, 'y')
        if base.shape != cis.shape or base.shape != truth.shape:
            raise ValueError('Calibration axes must agree')
        mask = _mask(cis_mask, base.shape)
        seen = _seen(seen_mask, len(base))
        self.global_params_, self.support_params_ = _core_anchor._fit_stratified_cis_operator(
            base, cis, truth, mask, seen, ridge=self.ridge)
        self.n_genes_ = base.shape[1]
        self.control_anchor_ = None
        if control_anchor is not None:
            a = np.asarray(control_anchor, float)
            if a.shape != (self.n_genes_,) or not np.isfinite(a).all():
                raise ValueError('Fitted control_anchor must be a gene vector')
            self.control_anchor_ = a.copy()
        return self

    def decompose(self, base_pred, cis_prior, cis_mask, seen_mask=None, control_anchor=None):
        if not hasattr(self, 'global_params_'):
            raise RuntimeError('Call fit with OOF calibration data first')
        base, cis = _matrix(base_pred, 'base_pred'), _matrix(cis_prior, 'cis_prior')
        if base.shape != cis.shape or base.shape[1] != self.n_genes_:
            raise ValueError('Prediction axes must match the fitted gene axis')
        mask = _mask(cis_mask, base.shape)
        seen = _seen(seen_mask, len(base))
        if self.support_params_ is not None and seen is None:
            raise ValueError('seen_mask is required for the fitted support strata')
        delta = _core_anchor._apply_stratified_cis_operator(
            base, cis, mask, seen, self.global_params_, self.support_params_)
        anchor = self.control_anchor_ if control_anchor is None else control_anchor
        return BasisDecomposition(_anchor(anchor, base.shape),
                                  np.where(mask, delta, 0.0), np.where(mask, 0.0, delta))

    def predict(self, base_pred, cis_prior, cis_mask, seen_mask=None, control_anchor=None):
        return self.decompose(base_pred, cis_prior, cis_mask, seen_mask, control_anchor).prediction


CellDatumBasis = StratifiedCisTransBasis


def attach_external_residual(base_pred, external_pred, cis_mask, *, weight=1.0, external_anchor=None):
    """Add an external delta on trans coordinates and retain every cis value.

    external_pred is an absolute prediction on the same scale as base_pred.
    Its residual is measured from base_pred by default. Pass external_anchor
    explicitly when the external predictor uses another anchor, including a
    zero gene vector for a model that already emits residuals.
    """
    finite_real('weight', weight, maximum=1)
    base, external = _matrix(base_pred, 'base_pred'), _matrix(external_pred, 'external_pred')
    if base.shape != external.shape:
        raise ValueError('External and base axes must agree')
    mask = _mask(cis_mask, base.shape)
    residual = external - (base if external_anchor is None else _anchor(external_anchor, base.shape))
    out = base.copy()
    out[~mask] += float(weight) * residual[~mask]
    return out


@dataclass(frozen=True)
class ExternalCalibration:
    weights: np.ndarray
    n_genes: int

    def predict(self, base_pred, external_pred, cis_mask):
        base, external = _matrix(base_pred, 'base_pred'), _matrix(external_pred, 'external_pred')
        if base.shape != external.shape or base.shape[1] != self.n_genes:
            raise ValueError('Prediction axes must match calibration')
        return attach_external_residual(base, external, cis_mask, weight=float(self.weights[1]))

    __call__ = predict


def calibrate_external_predictor(base_oof, external_oof, y, cis_mask):
    """Fit the original simplex gate on trans OOF calibration entries."""
    base, external, truth = (_matrix(v, n) for v, n in
                             [(base_oof, 'base_oof'), (external_oof, 'external_oof'), (y, 'y')])
    if base.shape != external.shape or base.shape != truth.shape:
        raise ValueError('OOF calibration axes must agree')
    mask = _mask(cis_mask, base.shape)
    if not np.any(~mask):
        return ExternalCalibration(np.array([1.0, 0.0]), base.shape[1])
    weights = _core_anchor.simplex_gate(np.stack([base, external], axis=-1), truth, mask=~mask)
    return ExternalCalibration(weights, base.shape[1])


class CrossContextBridge:
    """Expose every original bilateral capacity anchor, including FM ridge.

    fit uses source context perturbations and target control cells only.
    predict selects an original named channel or caller calibrated simplex
    weights. build returns (anchor_stack, names, source_seen, cis_prior).
    """
    def __init__(self, genes, fm=None, channel='xctx_std_capacity'):
        if genes is None or isinstance(genes, str):
            raise ValueError('genes must be a one-dimensional sequence of gene names')
        self.genes = validate_gene_axis(list(genes), name='genes')
        self.fm, self.channel = fm, channel

    def fit(self, source_states, target_ntc_rows):
        target = _matrix(target_ntc_rows, 'target_ntc_rows')
        if target.shape[1] != len(self.genes) or len(target) < 2 or np.any(target < 0):
            raise ValueError('Target control log profiles need two cells and matching genes')
        sources = []
        for state in source_states:
            controls = _matrix(state['control_rows'], 'source control_rows')
            if controls.shape[1] != len(self.genes) or len(controls) < 2 or np.any(controls < 0):
                raise ValueError('Source control log axes must match')
            real = {str(t): np.asarray(v, float).copy() for t, v in state['real'].items()}
            if '' not in real or any(v.shape != (len(self.genes),) or
                                      not np.isfinite(v).all() or np.any(v < 0) for v in real.values()):
                raise ValueError('Source profiles require a finite control anchor under the empty key')
            sources.append({'control_rows': controls.copy(), 'real': real})
        if not sources:
            raise ValueError('At least one source context is required')
        if self.fm is not None:
            if not self.fm or any(np.asarray(v).ndim != 1 or not np.isfinite(v).all()
                                  for v in self.fm.values()):
                raise ValueError('FM embeddings must be finite vectors')
            if len({len(v) for v in self.fm.values()}) != 1:
                raise ValueError('FM embedding widths must agree')
        self.source_states_, self.target_ntc_ = sources, target.copy()
        return self

    def build(self, targets):
        if not hasattr(self, 'source_states_'):
            raise RuntimeError('Call fit before building capacity anchors')
        if targets is None or isinstance(targets, str):
            raise ValueError('targets must be a one-dimensional sequence of labels')
        targets = list(targets)
        if not targets:
            raise ValueError('At least one target is required')
        targets = validated_labels(targets, len(targets), 'targets').tolist()
        return _core_anchor.build_context_capacity_anchors(
            self.source_states_, self.target_ntc_, self.genes, targets, self.fm)

    def predict(self, targets, *, weights=None):
        stack, names, _, _ = self.build(targets)
        if weights is None:
            if self.channel not in names:
                raise ValueError('Unknown capacity channel')
            delta = stack[:, :, names.index(self.channel)]
        else:
            w = np.asarray(weights, float)
            if w.shape != (len(names),) or not np.isfinite(w).all() or np.any(w < 0) or not np.isclose(w.sum(), 1):
                raise ValueError('weights must be a simplex over capacity channels')
            delta = stack @ w
        return self.target_ntc_.mean(0) + delta

    def decompose(self, targets, *, weights=None):
        if targets is None or isinstance(targets, str):
            raise ValueError('targets must be a one-dimensional sequence of labels')
        targets = list(targets)
        pred = self.predict(targets, weights=weights)
        anchor = np.broadcast_to(self.target_ntc_.mean(0), pred.shape).copy()
        delta = pred - anchor
        mask = _core_anchor._diag_mask(targets, self.genes)
        return BasisDecomposition(anchor, np.where(mask, delta, 0), np.where(mask, 0, delta))
