"""Public names retain the scientific operators and historical interfaces."""
import numpy as np
import pytest

from celldatum._core.api import dcdot_emit
from celldatum._core.ranks import transactional_bh_guard


@pytest.mark.parametrize('name,historical', [('nb', 'nb_dcdot_v2'), ('copula', 'legacy_copula')])
def test_descriptive_method_names_are_elementwise_identical(name, historical):
    x = np.random.default_rng(901).poisson(4, (40, 12))
    cpm = np.arange(1., 13.)
    actual, diag = dcdot_emit(x, cpm, method=name, return_diagnostics=True)
    expected, old_diag = dcdot_emit(x, cpm, method=historical, return_diagnostics=True)
    np.testing.assert_array_equal(actual, expected)
    assert diag['method'] == old_diag['method'] == historical
    assert diag['passed'] and old_diag['passed']


def test_copula_alias_keeps_rank_guided_historical_path():
    x = np.random.default_rng(902).poisson(4, (40, 12))
    z = np.linspace(-2., 2., 12)
    mask = np.arange(12) < 8
    actual = dcdot_emit(x, np.arange(1., 13.), z, tested_mask=mask, method='copula')
    expected = dcdot_emit(x, np.arange(1., 13.), z, tested_mask=mask, method='legacy_copula')
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match='Explicit rank targets'):
        dcdot_emit(x, np.arange(1., 13.), z, method='nb')


@pytest.mark.parametrize('alpha', [True, np.bool_(False), '0.05', None, np.nan, np.inf, 0, 1])
def test_bh_alpha_rejects_invalid_values_before_callback(alpha):
    def never_called(_):
        raise AssertionError('Invalid alpha reached the statistic callback')
    with pytest.raises(ValueError, match='alpha must be a finite non-boolean real number'):
        transactional_bh_guard(None, None, never_called, alpha=alpha)
