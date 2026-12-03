import json
import numpy as np
import pytest
from scipy.spatial.distance import cdist
from celldatum import audit_predictions, check_family_overlap, realize_counts
from celldatum.audit import (align_benchmark_keys, BENCHMARK_KEYS,
                            BENCHMARK_DEFINITIONS, BENCHMARK_SOURCES)


def null_fixture():
    rng = np.random.default_rng(812)
    n, g = 300, 40
    mean = np.linspace(4., 30., g)
    alpha = np.linspace(.2, 3., g)
    control = rng.negative_binomial(1/alpha, 1/(1+alpha*mean), size=(n, g))
    log_mean = np.log1p(control/control.sum(1)[:, None]*1e4).mean(0)
    naive = np.expm1(log_mean)
    naive /= naive.sum()
    poisson = rng.poisson(control.sum(1)[:, None]*naive)
    return control, log_mean, poisson


def test_nb_pass_and_naive_poisson_inflation(tmp_path):
    control, log_mean, poisson = null_fixture()
    result = realize_counts(control, log_mean)
    good = audit_predictions(result.counts, control, control=control, null=True,
                             expected_row_depths=result.row_depths, expected_col_sums=result.column_totals,
                             expected_log_mean=log_mean)
    bad = audit_predictions(poisson, control, control=control, null=True, expected_log_mean=log_mean)
    assert good.status == 'PASS'
    assert good.metrics['null_perturbation_fdr'] == good.metrics['empty_de_rate'] == 0
    assert good.metrics['underdispersion_ratio'] == 1.0
    assert bad.status == 'REVIEW' and bad.metrics['naive_poisson_inflation']
    assert bad.metrics['empty_de_rate'] > .1 and bad.metrics['underdispersion_ratio'] < .5
    path = tmp_path/'certificate.json'
    assert json.loads(good.to_json(path)) == json.loads(path.read_text())
    assert 'PASS' in good.to_markdown(tmp_path/'certificate.md')


def test_distribution_estimators_and_cis_trans_partition():
    rng = np.random.default_rng(84)
    a, b = rng.poisson(4, (15, 6)), rng.poisson(6, (18, 6))
    mask = np.arange(6) < 2
    cert = audit_predictions(a, b, cis_mask=mask)
    metrics = cert.metrics
    la = np.log1p(a/a.sum(1)[:, None]*1e4)
    lb = np.log1p(b/b.sum(1)[:, None]*1e4)
    expected = 2*cdist(la, lb).mean()-cdist(la, la).mean()-cdist(lb, lb).mean()
    assert metrics['energy_hvg'] == pytest.approx(expected, abs=1e-12)
    assert metrics['energy_distance'] == pytest.approx(expected, abs=1e-12)
    parts = metrics['cis_trans']
    assert parts['cis_mse_contribution'] + parts['trans_mse_contribution'] == pytest.approx(metrics['mse'])
    assert align_benchmark_keys(metrics, 'scPerturBench')['MSE'] == metrics['mse']
    assert cert.metrics['null_perturbation_fdr'] is None


def test_published_metric_schema_and_missing_measurements():
    names = {'MSE', 'PCC-delta', 'E-distance', 'Wasserstein',
             'KL-divergence', 'Common-DEGs'}
    assert set(BENCHMARK_KEYS['scPerturBench'].values()) == names
    assert set(BENCHMARK_DEFINITIONS['scPerturBench']) == names
    # Publish all six names when the caller supplies each estimator.
    supplied = {key: i for i, key in enumerate(BENCHMARK_KEYS['scPerturBench'])}
    assert set(align_benchmark_keys(supplied, 'scPerturBench')) == names
    assert align_benchmark_keys({}, 'scPerturBench') == {}
    assert set(BENCHMARK_KEYS['cell-eval'].values()) == set(BENCHMARK_DEFINITIONS['cell-eval'])
    assert set(BENCHMARK_KEYS['cell-eval-table-s5'].values()) == set(
        BENCHMARK_SOURCES['cell-eval']['table_s5_names'])
    supplied = {key: i for i, key in enumerate(BENCHMARK_KEYS['cell-eval'])}
    assert align_benchmark_keys(supplied, 'cell-eval') == align_benchmark_keys(supplied, 'Cell-Eval (Cell 2026)')
    assert 'Directionality Agreement' in align_benchmark_keys(supplied, 'cell-eval')


def test_incompatible_estimators_are_not_relabelled():
    local = dict(mse=2.0, mse_loo=1.9, pearson_delta=-0.4,
                 energy_distance=3.0, energy_hvg=5.0, wasserstein=7.0,
                 empty_de_rate=0.02)
    assert align_benchmark_keys(local, 'scPerturBench') == {
        'MSE': 2.0, 'PCC-delta': -0.4, 'E-distance': 5.0}
    # Local MSE divides by genes, signed delta can differ from absolute delta,
    # and marginal Wasserstein is not a joint transport metric.
    assert align_benchmark_keys(local, 'cell-eval') == {}
    external = dict(cell_eval_mse=12.0, cell_eval_pearson_delta=0.8,
                    pds_l1=0.25, pds_l1_rescaled=0.5, de_pr_auc=0.7)
    mapped = align_benchmark_keys(local | external, 'cell-eval')
    assert mapped['MSE'] == 12.0
    assert mapped['Pearson Delta Correlation'] == 0.8
    assert mapped['PDS with L1'] == 0.25
    assert mapped['Rescaled PDS with L1'] == 0.5
    assert mapped['PR-AUC'] == 0.7
    assert align_benchmark_keys(local, 'cell-eval-legacy-distribution') == {
        'energy_distance': 3.0, 'wasserstein': 7.0}
    assert align_benchmark_keys(local, 'local-distribution') == {
        'energy_distance': 3.0, 'wasserstein': 7.0}
    assert align_benchmark_keys(local, 'cell-eval-distribution') == {
        'energy_distance': 3.0, 'wasserstein': 7.0}
    with pytest.raises(ValueError, match='Unknown benchmark'):
        align_benchmark_keys(local, 'unknown')


def test_certificate_records_publication_coverage_without_fabricating_scores():
    rng = np.random.default_rng(912)
    reference = rng.poisson(4, (10, 7))
    cert = audit_predictions(reference, reference)
    payload = json.loads(cert.to_json())
    coverage = payload['protocol']['benchmark_coverage']
    assert coverage['scPerturBench']['available'] == ['MSE', 'PCC-delta', 'E-distance']
    assert coverage['scPerturBench']['unavailable'] == ['Wasserstein', 'KL-divergence', 'Common-DEGs']
    assert coverage['cell-eval']['available'] == []
    assert not coverage['cell-eval']['scorer_parity']
    assert coverage['cell-eval']['source']['doi'] == '10.1016/j.cell.2026.07.052'


def test_zero_counts_nullable_json_and_no_dispersion_evidence():
    x = np.zeros((3, 4), int)
    cert = audit_predictions(x, x, null=True)
    assert cert.status == 'REVIEW'
    assert cert.metrics['underdispersion_ratio'] is None
    assert cert.metrics['pearson_delta'] is None
    assert 'NaN' not in cert.to_json()


def test_depth_conservation_detects_sorted_distribution_and_explicit_rows():
    x = np.array([[1, 2], [3, 4], [5, 6]])
    assert audit_predictions(x[::-1], x).checks['depth_conservation']
    assert not audit_predictions(x[::-1], x, expected_row_depths=x.sum(1)).checks['depth_conservation']
    assert not audit_predictions(x, x, expected_col_sums=x.sum(0)+1).checks['column_conservation']


def test_transitive_hgnc_families_composites_and_exact_overlap():
    family = {'A': ['F1'], 'B': ['F1', 'F2'], 'C': ['F2'], 'D': ['F3']}
    assert check_family_overlap(['A'], ['C'], family)['overlapping_test_genes'] == ['C']
    assert not check_family_overlap(['A+B'], ['B+D'], family)['passed']
    assert check_family_overlap(['A'], ['D'], family)['passed']
    assert not check_family_overlap(['Q'], ['Q'], {})['passed']
    assert check_family_overlap([], ['D'], family)['passed']


@pytest.mark.parametrize('case', ['nan','fraction','width','scale','mask','alpha','expected'])
def test_audit_validation(case):
    x = np.ones((4, 5), float)
    truth = x.copy()
    kwargs = {}
    if case == 'nan': x[0, 0] = np.nan
    if case == 'fraction': x[0, 0] = .5
    if case == 'width': truth = truth[:, :3]
    if case == 'scale': kwargs['normalization'] = -1
    if case == 'mask': kwargs['cis_mask'] = np.zeros((3, 5), bool)
    if case == 'alpha': kwargs['fdr_alpha'] = 1.0
    if case == 'expected': kwargs['expected_log_mean'] = np.ones(2)
    with pytest.raises(ValueError):
        audit_predictions(x, truth, **kwargs)


@pytest.mark.parametrize('parameter', [
    'normalization', 'fdr_alpha', 'min_dispersion_ratio',
    'max_empty_de_rate', 'log_mean_tolerance',
])
@pytest.mark.parametrize('value', [True, np.bool_(False), '0.05', None, 1j, np.nan, np.inf])
def test_audit_numeric_boundaries_reject_before_array_conversion(parameter, value):
    with pytest.raises(ValueError, match=f'{parameter} must be a finite non-boolean real number'):
        audit_predictions(None, None, **{parameter: value})


@pytest.mark.parametrize('genes', [[None], [np.nan], [['A']], ['']])
def test_family_overlap_rejects_missing_or_multidimensional_gene_labels(genes):
    with pytest.raises(ValueError, match='train_genes'):
        check_family_overlap(genes, ['B'], {})
