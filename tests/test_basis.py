import numpy as np
import pytest
from celldatum.basis import (CellDatumBasis, CrossContextBridge, attach_external_residual,
                             calibrate_external_predictor)
from celldatum._core import anchor as original


def data():
    rng = np.random.default_rng(49)
    base, cis, truth = [rng.normal(size=(20, 6)) for _ in range(3)]
    mask = np.zeros(base.shape, bool)
    mask[:, 0] = True
    seen = np.arange(20) < 10
    return base, cis, truth, mask, seen


def test_support_strata_exact_original_and_orthogonality():
    b, c, y, mask, seen = data()
    anchor = np.arange(6.)
    fit = CellDatumBasis().fit(b, c, y, mask, seen, anchor)
    g, p = original._fit_stratified_cis_operator(b, c, y, mask, seen)
    want = original._apply_stratified_cis_operator(b, c, mask, seen, g, p)
    parts = fit.decompose(b, c, mask, seen)
    np.testing.assert_array_equal(parts.prediction, anchor+want)
    np.testing.assert_array_equal(parts.cis_component*parts.trans_component, 0)
    np.testing.assert_array_equal(parts.trans_component[~mask], b[~mask])
    assert fit.global_params_ == g and fit.support_params_ == p
    with pytest.raises(ValueError):
        fit.predict(b, c, mask)


def test_external_residual_cis_hard_lock_and_no_mutation():
    b, c, y, mask, seen = data()
    before = b.copy()
    result = attach_external_residual(b, c, mask, weight=0.4)
    np.testing.assert_array_equal(b, before)
    np.testing.assert_array_equal(result[mask], b[mask])
    np.testing.assert_allclose(result[~mask], b[~mask]+0.4*(c[~mask]-b[~mask]))
    np.testing.assert_array_equal(attach_external_residual(b, c, mask, weight=0), b)
    direct = attach_external_residual(b, c, mask, external_anchor=np.zeros(b.shape[1]))
    np.testing.assert_allclose(direct[~mask], b[~mask]+c[~mask])


def test_external_calibration_matches_original_gate():
    b, c, y, mask, seen = data()
    y[~mask] = c[~mask]
    model = calibrate_external_predictor(b, c, y, mask)
    original_weights = original.simplex_gate(np.stack([b, c], -1), y, mask=~mask)
    np.testing.assert_array_equal(model.weights, original_weights)
    prediction = model(b, c, mask)
    np.testing.assert_array_equal(prediction[mask], b[mask])
    assert np.mean((prediction[~mask]-y[~mask])**2) < 1e-8


def test_all_cis_calibration_preserves_base():
    b, c, y, _, _ = data()
    mask = np.ones(b.shape, bool)
    np.testing.assert_array_equal(calibrate_external_predictor(b, c, y, mask)(b, c, mask), b)


@pytest.mark.parametrize('mutation', ['nan', 'shape', 'mask', 'seen', 'ridge'])
def test_input_validation(mutation):
    b, c, y, mask, seen = data()
    if mutation == 'nan': b[0, 0] = np.nan
    if mutation == 'shape': c = c[:3]
    if mutation == 'mask': mask = mask.astype(int)
    if mutation == 'seen': seen = seen[:-1]
    with pytest.raises(ValueError):
        CellDatumBasis(ridge=-1 if mutation == 'ridge' else .05).fit(b, c, y, mask, seen)


@pytest.mark.parametrize('with_fm', [False, True])
def test_cross_context_bilateral_all_channels_match(with_fm):
    rng = np.random.default_rng(53)
    genes = [f'G{i}' for i in range(24)]
    sources = []
    for _ in range(2):
        controls = rng.uniform(0.1, 2, (28, 24))
        real = {'': controls.mean(0)}
        real.update({t: rng.uniform(0.1, 2, 24) for t in genes[:22]})
        sources.append(dict(control_rows=controls, real=real))
    target_control = rng.uniform(.1, 2, (30, 24))
    targets = ['G0', 'G23', 'G2+G3']
    fm = {g: rng.normal(size=8) for g in genes} if with_fm else None
    bridge = CrossContextBridge(genes, fm).fit(sources, target_control)
    got = bridge.build(targets)
    want = original.build_context_capacity_anchors(sources, target_control, genes, targets, fm)
    for a, b in zip(got, want):
        np.testing.assert_array_equal(a, b)
    if with_fm:
        assert 'lpm_fm_capacity:1.0' in got[1] and 'lpm_fm_capacity:10.0' in got[1]
    decomposition = bridge.decompose(targets)
    np.testing.assert_allclose(decomposition.prediction, bridge.predict(targets), atol=1e-15)
    np.testing.assert_array_equal(decomposition.cis_component*decomposition.trans_component, 0)
