"""Numeric and label contracts at the remaining public scientific entry points."""
import numpy as np
import pytest

from celldatum import CellDatumBasis
from celldatum.basis import CrossContextBridge, attach_external_residual
from celldatum._core.moments import (
    calibrate_log1p_marginals, expected_log1p_nb, invert_log_mean,
)


BAD_REAL = [True, np.bool_(False), '0.05', None, 1j, np.nan, np.inf]


@pytest.mark.parametrize('bad', BAD_REAL)
def test_basis_rejects_non_real_or_boolean_ridge(bad):
    with pytest.raises(ValueError, match='ridge must be a finite non-boolean real number'):
        CellDatumBasis(ridge=bad)


@pytest.mark.parametrize('bad', BAD_REAL)
def test_external_residual_validates_weight_before_prediction_arrays(bad):
    with pytest.raises(ValueError, match='weight must be a finite non-boolean real number'):
        attach_external_residual(None, None, None, weight=bad)


@pytest.mark.parametrize('genes', [None, 'AB', [None], [np.nan], [['A']], []])
def test_capacity_bridge_rejects_invalid_gene_axes(genes):
    with pytest.raises(ValueError, match='genes'):
        CrossContextBridge(genes)


@pytest.mark.parametrize('targets', [None, 'A', [None], [np.nan], [['A']], []])
@pytest.mark.parametrize('entry', ['build', 'predict', 'decompose'])
def test_capacity_bridge_rejects_missing_or_nonvector_targets(targets, entry):
    control = np.array([[1., 2.], [2., 1.], [1.5, 1.5]])
    source = {'control_rows': control, 'real': {'': control.mean(0), 'A': np.array([2., 1.])}}
    bridge = CrossContextBridge(['A', 'B']).fit([source], control)
    with pytest.raises(ValueError, match='target'):
        getattr(bridge, entry)(targets)


@pytest.mark.parametrize('name', ['y', 'alpha', 'normalization'])
@pytest.mark.parametrize('bad', BAD_REAL)
def test_inverse_rejects_invalid_scalar_arguments(name, bad):
    values = dict(y=.4, alpha=.2, normalization=1.)
    values[name] = bad
    with pytest.raises(ValueError, match=f'{name} must be a finite non-boolean real number'):
        invert_log_mean(**values)


@pytest.mark.parametrize('name', ['mu', 'alpha', 'scale'])
@pytest.mark.parametrize('bad', BAD_REAL)
def test_forward_moment_rejects_invalid_scalar_arguments(name, bad):
    values = dict(mu=2., alpha=.2, scale=1.)
    values[name] = bad
    with pytest.raises(ValueError):
        expected_log1p_nb(**values)


@pytest.mark.parametrize('normalization', [1, 3, np.float32(2)])
def test_no_depth_inverse_accepts_real_normalization_dtypes(normalization):
    expected = invert_log_mean(.4, .2, normalization=float(normalization))
    assert invert_log_mean(.4, .2, normalization=normalization) == expected
    forward = expected_log1p_nb(expected, .2, float(normalization))
    assert forward == pytest.approx(.4, rel=2e-12)


@pytest.mark.parametrize('bad', BAD_REAL)
def test_identity_calibration_validates_normalization(bad):
    with pytest.raises(ValueError, match='normalization must be a finite non-boolean real number'):
        calibrate_log1p_marginals(1., 1., 2., .2, normalization=bad)


@pytest.mark.parametrize('name', ['y', 'control_log', 'control_cpm', 'alpha'])
@pytest.mark.parametrize('bad', [True, np.bool_(False), '0.05', 1j])
def test_calibration_rejects_nonreal_or_boolean_scalar_gene_parameters(name, bad):
    values = dict(y=1., control_log=1., control_cpm=2., alpha=.2)
    values[name] = bad
    with pytest.raises(ValueError, match=f'{name} must be a finite non-boolean real number'):
        calibrate_log1p_marginals(**values)
