import numpy as np
import pytest
from celldatum._core.moments import calibrate_log1p_marginals
from celldatum._core.moments import expected_log1p_nb


def test_exact_control_identity():
    y = np.array([0., .01, 2., 8.])
    mass = np.array([0., .2, 12., 10001.])
    assert np.array_equal(calibrate_log1p_marginals(y, y, mass, .8), mass)


@pytest.mark.parametrize('alpha', [0., .2, 2.])
def test_model_consistent_recovery(alpha):
    depths = np.array([800., 2000., 8000.])
    mu = np.array([750., 30000.])
    base = np.array([400., 15000.])
    forward = lambda q: expected_log1p_nb(depths*q/1e6, alpha, 1e4/depths)
    y, y0 = [np.array([forward(q) for q in qs]) for qs in (mu, base)]
    actual = calibrate_log1p_marginals(y, y0, base, alpha, depths, 1e4)
    np.testing.assert_allclose(actual, mu, rtol=1e-8)


def test_zero_activation_slope_and_continuity():
    tiny = 1e-7
    actual = calibrate_log1p_marginals(tiny, 0., 0., .5)
    assert actual == pytest.approx(tiny/np.log(2), rel=1e-3)
    assert calibrate_log1p_marginals(0., 0., 0., .5) == 0


@pytest.mark.parametrize('bad', [np.nan, np.inf, -1.])
def test_invalid_prediction(bad):
    with pytest.raises(ValueError):
        calibrate_log1p_marginals(bad, 1., 2., .5)


def test_inconsistent_control_rejected():
    with pytest.raises(ValueError):
        calibrate_log1p_marginals(1., 0., 2., .5)


def test_identity_still_validates_depths():
    with pytest.raises(ValueError):
        calibrate_log1p_marginals(1., 1., 2., .5, depths=[0.])
