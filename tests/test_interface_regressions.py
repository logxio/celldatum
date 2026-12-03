"""Result and allocation regressions for the public array and H5AD protocols."""
import importlib
import numpy as np
import pytest
from scipy import sparse
from celldatum import certify
from celldatum.adapters import wrap_state_predictions, wrap_anndata_predictor
from celldatum.cli import main
from celldatum.h5ad import align_genes, realize_h5ad


def template():
    return np.random.default_rng(47).poisson(4, (20, 6)) + 1


@pytest.mark.parametrize('a,b,kwargs', [
    (['a', 'a'], ['a', 'b'], {}),
    (['a', 'b'], ['a', 'a'], {}),
    (['a', 'b'], ['a', 'b'], {'a_width': 3}),
    (['a'], ['b'], {'allow_gene_intersection': True}),
])
def test_gene_axis_rejects_ambiguous_names_width_and_zero_overlap(a, b, kwargs):
    with pytest.raises(ValueError):
        align_genes(a, b, **kwargs)


def test_gene_intersection_is_explicit_and_full_axis_reorders_exactly():
    with pytest.raises(ValueError, match='allow_gene_intersection'):
        align_genes(['a', 'b'], ['b', 'c'])
    left, right, info = align_genes(['a', 'b'], ['b', 'a'])
    assert left.tolist() == [0, 1] and right.tolist() == [1, 0]
    assert info == dict(common=2, only_first=0, only_second=0)


@pytest.mark.parametrize('labels', [[None]*20, [np.nan]*20, ['A']*19, np.array([['A']]*20)])
def test_certification_rejects_missing_or_misshaped_labels(labels):
    x = template()
    with pytest.raises(ValueError, match='pred_labels'):
        certify(x, x, pred_labels=labels)


def test_certify_precedes_sparse_densification(monkeypatch):
    value = sparse.csr_matrix((10000, 18080), dtype=np.int64)
    def forbidden(*a, **k):
        raise AssertionError('DENSIFY_SENTINEL')
    monkeypatch.setattr(sparse.csr_matrix, 'toarray', forbidden)
    with pytest.raises(MemoryError):
        certify(value, value)


def test_single_cell_dispersion_is_explicitly_unevaluated():
    x = np.arange(1, 7).reshape(1, 6)
    report = certify(x, x)
    assert report.blocks[0]['dispersion_ratio'] is None
    assert report.blocks[0]['dispersion_evaluated'] is False
    assert report.gates['jensen_and_dispersion']['passed'] is None
    assert report.gates['jensen_and_dispersion']['dispersion_unevaluated_blocks'] == ['all']


@pytest.mark.parametrize('value', [True, np.bool_(True), None, '10000', np.inf])
def test_adapter_normalization_has_shared_numeric_validation(value):
    with pytest.raises(ValueError, match='finite non-boolean real'):
        wrap_state_predictions(np.ones(6), template(), normalization=value)


@pytest.mark.parametrize('flags', [['--preserve-cell-structure'], ['--clip-outliers'],
                                   ['--template-seed', '-1'], ['--template-cells', '4']])
def test_cli_unsupported_array_flags_reject_before_file_io(flags):
    with pytest.raises(SystemExit) as error:
        main(['realize', 'missing.npy', 'missing.npy', 'missing.npz', *flags])
    assert error.value.code == 2


def make_h5ad(path, values, groups, names=None, key='perturbation'):
    ad = pytest.importorskip('anndata')
    pd = pytest.importorskip('pandas')
    obj = ad.AnnData(sparse.csr_matrix(values),
                     obs=pd.DataFrame({key: groups}, index=[f'c{i}' for i in range(len(values))]),
                     var=pd.DataFrame(index=names if names is not None else [f'g{i}' for i in range(values.shape[1])]))
    obj.write_h5ad(path)
    return obj


def test_h5ad_missing_obs_key_lists_columns(tmp_path):
    x = template()
    make_h5ad(tmp_path/'ctrl.h5ad', x, ['control']*len(x), key='condition')
    make_h5ad(tmp_path/'pred.h5ad', x, ['KO']*len(x))
    with pytest.raises(KeyError, match='condition'):
        realize_h5ad(tmp_path/'ctrl.h5ad', tmp_path/'pred.h5ad', tmp_path/'out.h5ad')


def test_h5ad_mean_only_records_actual_control_coupling(tmp_path):
    x = template()
    make_h5ad(tmp_path/'ctrl.h5ad', x, ['control']*len(x))
    y = np.log1p(x/x.sum(1,keepdims=True)*1e4).mean(0)[None]
    make_h5ad(tmp_path/'pred.h5ad', y, ['KO'])
    out = realize_h5ad(tmp_path/'ctrl.h5ad', tmp_path/'pred.h5ad', tmp_path/'out.h5ad',
                       preserve_cell_structure=True)
    assert out.uns['celldatum']['coupling'] == 'control_copula'


def test_h5ad_intersection_records_mass_depths_and_policy(tmp_path):
    x = template()
    make_h5ad(tmp_path/'ctrl.h5ad', x, ['control']*len(x))
    y = np.log1p(x/x.sum(1,keepdims=True)*1e4)
    make_h5ad(tmp_path/'pred.h5ad', y[:,1:], ['KO']*len(y), [f'g{i}' for i in range(1,6)])
    with pytest.raises(ValueError, match='allow_gene_intersection'):
        realize_h5ad(tmp_path/'ctrl.h5ad', tmp_path/'pred.h5ad', tmp_path/'bad.h5ad')
    out = realize_h5ad(tmp_path/'ctrl.h5ad', tmp_path/'pred.h5ad', tmp_path/'out.h5ad',
                       allow_gene_intersection=True)
    info = out.uns['celldatum']['gene_alignment']
    assert info['discarded_mass'] == int(x[:,0].sum())
    assert info['control_original_depths'] == x.sum(1).tolist()
    assert info['control_shared_depths'] == x[:,1:].sum(1).tolist()
    assert info['normalization_denominator_policy'] == 'shared_axis_per_cell_linear_renormalization'
    assert np.array_equal(out.X.toarray().sum(1), x[:,1:].sum(1))


def test_h5ad_cpm_cli_matches_direct_array_operator(tmp_path):
    from celldatum import realize_counts
    ad = pytest.importorskip('anndata')
    x = template()
    y = np.arange(1.,7.)[None]
    make_h5ad(tmp_path/'ctrl.h5ad', x, ['control']*len(x))
    make_h5ad(tmp_path/'pred.h5ad', y, ['KO'])
    assert main(['realize', str(tmp_path/'ctrl.h5ad'),str(tmp_path/'pred.h5ad'),str(tmp_path/'out.h5ad'),'-c']) == 0
    out = ad.read_h5ad(tmp_path/'out.h5ad')
    assert np.array_equal(out.X.toarray(), realize_counts(x, target_cpm=y[0]).counts)
    assert out.uns['celldatum']['prediction_space'] == 'cpm'


def test_prediction_is_densified_per_block(tmp_path, monkeypatch):
    module = importlib.import_module('celldatum.h5ad')
    x = template()
    make_h5ad(tmp_path/'ctrl.h5ad', x, ['control']*len(x))
    y = np.log1p(x[:9]/x[:9].sum(1,keepdims=True)*1e4)
    make_h5ad(tmp_path/'pred.h5ad', y, ['A']*3+['B']*6)
    seen=[]
    original=module.dense
    def observe(value):
        seen.append(value.shape)
        return original(value)
    monkeypatch.setattr(module,'dense',observe)
    realize_h5ad(tmp_path/'ctrl.h5ad', tmp_path/'pred.h5ad', tmp_path/'out.h5ad')
    assert (9,6) not in seen and (3,6) in seen and (6,6) in seen


def test_real_anndata_predictor_synchronizes_counts_layers():
    ad = pytest.importorskip('anndata')
    x = template()
    ctrl = ad.AnnData(x.copy())
    ctrl.layers['counts'] = x.copy()
    wrapped = wrap_anndata_predictor(lambda obj: np.ones(6), count_layer='realized')
    out = wrapped(ctrl)
    assert np.array_equal(out.X, out.layers['counts'])
    assert np.array_equal(out.X, out.layers['realized'])
    assert not np.array_equal(out.X, ctrl.layers['counts'])


def test_h5ad_preserve_flag_interleaves_without_template_pollution(tmp_path, monkeypatch):
    import threading
    from celldatum import realize_counts
    from celldatum._core.nb import NBDCDOT
    x = template()
    ycounts = np.random.default_rng(25).poisson(4, x.shape) + 1
    y = np.log1p(ycounts/ycounts.sum(1,keepdims=True)*1e4)
    make_h5ad(tmp_path/'ctrl.h5ad', x, ['control']*len(x))
    make_h5ad(tmp_path/'pred.h5ad', y, ['KO']*len(y))
    expected = realize_h5ad(tmp_path/'ctrl.h5ad', tmp_path/'pred.h5ad', tmp_path/'serial.h5ad',
                            preserve_cell_structure=True).X.toarray()
    ready, resume = threading.Event(), threading.Event()
    original = NBDCDOT.emit
    actual = {}
    def paused(self, *args, **kwargs):
        if threading.current_thread().name == 'preserved-h5ad':
            ready.set()
            if not resume.wait(10):
                raise RuntimeError('Event rendezvous timed out')
        return original(self, *args, **kwargs)
    def worker():
        try:
            actual['counts'] = realize_h5ad(tmp_path/'ctrl.h5ad', tmp_path/'pred.h5ad',
                                            tmp_path/'parallel.h5ad', preserve_cell_structure=True).X.toarray()
        except BaseException as error:
            actual['error'] = error
    monkeypatch.setattr(NBDCDOT, 'emit', paused)
    thread = threading.Thread(target=worker, name='preserved-h5ad')
    thread.start()
    try:
        assert ready.wait(10)
        realize_counts(x, target_cpm=np.arange(1.,7.), normalization=5000)
    finally:
        resume.set()
        thread.join(10)
    assert not thread.is_alive()
    assert 'error' not in actual, repr(actual.get('error'))
    assert np.array_equal(actual['counts'], expected)


def test_anndata_predictor_intersection_subsets_vars_and_layers():
    ad = pytest.importorskip('anndata')
    pd = pytest.importorskip('pandas')
    x = template()
    genes = [f'g{i}' for i in range(6)]
    ctrl = ad.AnnData(x.copy(), var=pd.DataFrame(index=genes))
    ctrl.layers['counts'] = x.copy()
    y = np.log1p(x / x.sum(1,keepdims=True) * 1e4)[:,1:]
    prediction = ad.AnnData(y, var=pd.DataFrame(index=genes[1:]))
    wrapped = wrap_anndata_predictor(lambda obj: prediction, allow_gene_intersection=True)
    out = wrapped(ctrl)
    assert out.shape == (20,5)
    assert list(out.var_names) == genes[1:]
    assert np.array_equal(out.X, out.layers['counts'])
    assert np.array_equal(out.X.sum(1), x[:,1:].sum(1))


def test_adapter_mean_only_cloud_records_control_mode():
    result = wrap_state_predictions(np.ones((1,6)), template(), preserve_cell_structure=True)
    assert result.diagnostics.get('coupling', 'control_copula') == 'control_copula'


def test_empty_h5ad_prediction_rejected_clearly(tmp_path):
    ad = pytest.importorskip('anndata')
    ctrl = ad.AnnData(np.ones((4, 3), dtype=int), obs={'perturbation': ['control']*4})
    pred = ad.AnnData(np.empty((0, 3)), obs={'perturbation': []})
    ctrl.write_h5ad(tmp_path/'control.h5ad')
    pred.write_h5ad(tmp_path/'prediction.h5ad')
    with pytest.raises(ValueError, match='Prediction input must be a nonempty'):
        realize_h5ad(tmp_path/'control.h5ad', tmp_path/'prediction.h5ad', tmp_path/'out.h5ad')
