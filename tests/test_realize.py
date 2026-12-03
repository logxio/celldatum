from copy import deepcopy
import numpy as np
import pytest
from scipy import sparse
from celldatum import realize_counts, realize_anndata
from celldatum._core.nb import NBDCDOT, estimate_alpha
from celldatum._core.margins import apportion
from celldatum._core.moments import calibrate_log1p_marginals
from celldatum.adapters import wrap_state_predictions, wrap_anndata_predictor, export_celleval_h5ad


class DuckData:
    def __init__(self, x):
        self.X, self.layers, self.uns = x, {}, {}
        self.var_names = [f'G{i}' for i in range(x.shape[1])]
    def copy(self):
        return deepcopy(self)
    def write_h5ad(self, path):
        self.written_path = path


@pytest.mark.parametrize('seed', range(8))
def test_exact_margins_determinism_original_and_new_support(seed):
    rng = np.random.default_rng(seed)
    x = rng.poisson(4, (20, 9)); x[:, -1] = 0
    weights = np.arange(1., 10.)
    expected = apportion(weights, int(x.sum()))
    a = realize_counts(x, target_cpm=weights, seed=seed)
    b = realize_counts(sparse.csr_matrix(x), column_totals=expected, seed=seed+100)
    np.testing.assert_array_equal(a.counts.sum(1), x.sum(1))
    np.testing.assert_array_equal(a.counts.sum(0), expected)
    np.testing.assert_array_equal(a.counts, b.counts)
    np.testing.assert_array_equal(a.counts, NBDCDOT(x).emit(expected))
    assert a.counts.dtype == np.int64 and a.counts[:, -1].sum() > 0
    assert a.seed_variance == a.row_depth_max_err == a.col_sum_max_err == 0


def test_control_log_identity_with_varying_depth():
    rng = np.random.default_rng(71)
    x = rng.poisson(np.linspace(1, 30, 30)[:, None]*np.linspace(.2, 3, 8))
    x[:, -1] = 0
    log_mean = np.log1p(x/x.sum(1)[:, None]*1e4).mean(0)
    result = realize_counts(x, log_mean)
    np.testing.assert_array_equal(result.counts, x)
    assert result.diagnostics['null_identity']


def test_calibrated_changed_prediction_exact_original_composition():
    rng = np.random.default_rng(35)
    x = rng.poisson(6, (12, 5))
    rows = x.sum(1)
    base = np.log1p(x/rows[:, None]*1e4).mean(0)
    target = base+np.array([.05, -.04, .08, -.01, .02])
    alpha = estimate_alpha(x)
    mass = x.sum(0)/x.sum()*1e6
    columns = apportion(calibrate_log1p_marginals(target, base, mass, alpha, rows, 1e4), int(x.sum()))
    expected = NBDCDOT(x).emit(columns)
    np.testing.assert_array_equal(realize_counts(x, target).counts, expected)


@pytest.mark.parametrize('case', ['fraction','negative','nan','zero_depth','wrong_cols','negative_mass','both','memory','negative_log'])
def test_realization_boundaries(case):
    x = np.full((4, 3), 3.)
    kwargs = {'target_cpm': np.ones(3)}
    if case == 'fraction': x[0, 0] = .1
    if case == 'negative': x[0, 0] = -1
    if case == 'nan': x[0, 0] = np.nan
    if case == 'zero_depth': x[0] = 0
    if case == 'wrong_cols': kwargs = {'column_totals': [1, 2, 3]}
    if case == 'negative_mass': kwargs = {'target_cpm': [-1, 2, 3]}
    if case == 'negative_log': kwargs = {'target_log_mean': [-1, 2, 3]}
    if case == 'both': kwargs['target_log_mean'] = np.ones(3)
    if case == 'memory': kwargs['max_working_bytes'] = 1
    with pytest.raises((ValueError, MemoryError)):
        realize_counts(x, **kwargs)


def test_duck_anndata_adapters_and_gene_alignment():
    x = np.arange(1, 25).reshape(6, 4)
    a = DuckData(x.copy())
    y = np.log1p(x/x.sum(1)[:, None]*1e4)
    output = realize_anndata(a, y.mean(0))
    np.testing.assert_array_equal(output.X, x)
    assert 'celldatum' not in a.uns
    state = DuckData(y[:, ::-1]); state.var_names = a.var_names[::-1]
    compiled = wrap_state_predictions(state, a)
    np.testing.assert_array_equal(compiled.counts, x)
    predictor = wrap_anndata_predictor(lambda data: state)
    np.testing.assert_array_equal(predictor(a).X, x)
    assert export_celleval_h5ad(output, 'example.h5ad').name == 'example.h5ad'


def test_lazy_anndata_matrix_import(monkeypatch):
    import builtins
    original = builtins.__import__
    def blocked(name, *args, **kwargs):
        if name == 'anndata': raise ImportError('absent in test')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', blocked)
    with pytest.raises(ImportError, match=r'celldatum\[anndata\]'):
        realize_anndata(np.ones((3, 4), int), target_cpm=np.ones(4))
    assert realize_anndata(DuckData(np.ones((3, 4), int)), target_cpm=np.ones(4)).X.dtype == np.int64


def test_real_anndata_export_roundtrip_when_available(tmp_path):
    ad = pytest.importorskip('anndata')
    x = np.arange(1, 25).reshape(6, 4)
    obj = ad.AnnData(X=x)
    output = realize_anndata(obj, column_totals=x.sum(0))
    path = tmp_path/'counts.h5ad'
    export_celleval_h5ad(output, path)
    loaded = ad.read_h5ad(path)
    np.testing.assert_array_equal(loaded.X, x)
    np.testing.assert_array_equal(loaded.layers['counts'], x)


def test_named_compiler_entrypoint():
    from celldatum.realize import nb_dcdot_v2
    x = np.arange(1, 25).reshape(6, 4)
    np.testing.assert_array_equal(nb_dcdot_v2(x, x.sum(0)), x)
