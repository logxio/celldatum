"""Regressions for unsafe counts, hidden bad blocks and log-profile boundaries."""
import json
from pathlib import Path
import numpy as np
import pytest
from celldatum.adapters import wrap_state_predictions
from celldatum.certify import certify, MAX_COUNT, INT64_MAX, _exact_sum
from celldatum.certify import _distribution_gate


def template():
    return np.random.default_rng(421).poisson(np.arange(1, 25), (40, 24)).astype(np.int64)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf, -1, .5, 1e20, 2**63, 2**64 - 1, MAX_COUNT + 1])
@pytest.mark.parametrize('which', ['pred', 'ctrl'])
def test_unsafe_counts_never_pass(bad, which):
    x = template()
    y = x.astype(float)
    y[0, 0] = bad
    if which == 'ctrl':
        with pytest.raises(ValueError, match='control matrix'):
            certify(x, y)
    else:
        report = certify(y, x)
        assert not report.passed
        assert report.gates['non_integer']['passed'] is False
        json.loads(report.to_json())  # No NaN/Infinity in diagnostics.


@pytest.mark.parametrize('shape', [(1, 8192), (8192, 1), (128, 64)])
@pytest.mark.parametrize('which', ['pred', 'ctrl'])
def test_int64_row_column_and_total_overflow_rejected(shape, which):
    unsafe = np.full(shape, MAX_COUNT, dtype=np.int64)
    valid = np.ones(shape, dtype=np.int64)
    if which == 'ctrl':
        with pytest.raises(ValueError, match='int64 accumulation'):
            certify(valid, unsafe)
    else:
        report = certify(unsafe, valid)
        assert not report.passed
        assert 'int64 accumulation' in report.gates['non_integer']['reason']


def test_large_valid_counts_and_l1_use_exact_nonnegative_totals():
    x = np.zeros((2, 16382), dtype=np.int64)
    x[0, :8191] = MAX_COUNT
    y = x[:, ::-1].copy()
    report = certify(y, x, pred_labels=['control'] * 2)
    expected = 2 * 8191 * MAX_COUNT
    assert expected > INT64_MAX
    assert report.gates['non_integer']['passed'] is True
    assert report.blocks[0]['null_col_l1'] == expected
    assert report.blocks[0]['row_l1'] == 0
    assert _exact_sum(np.array([INT64_MAX, INT64_MAX], dtype=np.int64)) == 2 * INT64_MAX


def test_overflow_block_cannot_hide_behind_two_control_copies():
    x = template()
    bad = x.astype(float)
    bad[0, 0] = 1e20
    report = certify(np.vstack([x, x, bad]), x,
                     pred_labels=['control'] * len(x) + ['healthy'] * len(x) + ['overflow'] * len(x))
    assert not report.passed
    assert report.gates['non_integer']['passed'] is False


@pytest.mark.parametrize('metric', ['jensen', 'dispersion', 'bridge'])
def test_each_distribution_metric_is_checked_per_block(metric):
    x = template()
    bad = np.zeros_like(x)
    bad[:, 0] = x.sum(1)
    opts = dict(max_jensen=100, min_dispersion=0, max_bridge_drift=100)
    if metric == 'jensen':
        opts['max_jensen'] = .05
    elif metric == 'dispersion':
        opts['min_dispersion'] = .5
    else:
        bad = x.copy()
        transfer = np.minimum(bad[:, 0], 1)
        bad[:, 0] -= transfer
        bad[:, 1] += transfer
        opts['max_bridge_drift'] = .00001
    report = certify(np.vstack([x, x, bad]), x,
                     pred_labels=['control'] * len(x) + ['healthy'] * len(x) + ['bad'] * len(x), **opts)
    gate = report.gates['jensen_and_dispersion']
    assert report.gates['margin_error']['passed'] is True
    assert gate['passed'] is False and gate['failing_blocks'] == ['bad']
    assert gate['jensen_abs_median'] == 0
    assert gate['dispersion_ratio_median'] == 1
    assert gate['near_null_bridge_drift_median'] == 0
    assert gate['jensen_abs_worst'] >= 0
    assert gate['dispersion_ratio_min'] >= 0
    assert gate['near_null_bridge_drift_worst'] >= 0


@pytest.mark.parametrize('which', ['pred', 'ctrl', 'both'])
def test_all_zero_comparisons_fail_with_reason(which):
    x = template()
    zero = np.zeros_like(x)
    report = certify(zero if which != 'ctrl' else x, zero if which != 'pred' else x)
    assert not report.passed
    assert 'zero total counts' in report.gates['non_integer']['message']


def test_sparse_counts_and_zero_genes_remain_valid():
    x = template()
    x[:, 3:] = 0
    report = certify(x, x, pred_labels=['control'] * len(x))
    assert report.passed


@pytest.mark.parametrize('shape', [(0, 24), (40, 0), (0, 0)])
def test_empty_axes_fail_as_degenerate_comparisons(shape):
    with pytest.raises(ValueError, match='nonempty'):
        certify(np.zeros(shape), np.zeros(shape))


@pytest.mark.parametrize('key,value', [('jensen_delta', .05), ('dispersion_ratio', .5),
                                      ('near_null_bridge_drift', .05)])
def test_distribution_thresholds_are_inclusive(key, value):
    row = dict(label='boundary', jensen_delta=0., dispersion_ratio=1., near_null_bridge_drift=0.)
    row[key] = value
    assert _distribution_gate([row], .05, .5, .05)['passed']
    row[key] = np.nextafter(value, 0. if key == 'dispersion_ratio' else np.inf)
    assert not _distribution_gate([row], .05, .5, .05)['passed']


@pytest.mark.parametrize('bad', [-2., 50.])
def test_h5ad_cli_requires_explicit_clipping_for_invalid_logs(tmp_path, bad):
    ad = pytest.importorskip('anndata')
    from celldatum.cli import main
    x = template()
    ctrl_path, pred_path, out_path = [tmp_path / name for name in ['ctrl.h5ad', 'pred.h5ad', 'out.h5ad']]
    ad.AnnData(x, obs={'perturbation':['control'] * len(x)}).write_h5ad(ctrl_path)
    y = np.log1p(x / x.sum(1, keepdims=True) * 1e4)
    y[0, 0] = bad
    ad.AnnData(y, obs={'perturbation':['A'] * len(y)}).write_h5ad(pred_path)
    args = ['realize', str(ctrl_path), str(pred_path), str(out_path)]
    with pytest.raises(ValueError, match='clip_outliers=True'):
        main(args)
    assert not out_path.exists()
    assert main(args + ['--clip-outliers']) == 0
    out = ad.read_h5ad(out_path)
    assert out.uns['celldatum']['row_depth_max_err'] == out.uns['celldatum']['col_sum_max_err'] == 0


@pytest.mark.parametrize('bad', [-2., -1.01e-6, 50., np.log1p(1e4) + .00101])
@pytest.mark.parametrize('matrix', [False, True])
def test_log_range_checked_before_averaging(bad, matrix):
    x = template()
    y = np.log1p(x / x.sum(1, keepdims=True) * 1e4)
    y = y if matrix else y.mean(0)
    y.flat[0] = bad
    with pytest.raises(ValueError, match='clip_outliers=True'):
        wrap_state_predictions(y, x)


@pytest.mark.parametrize('value', [-1e-6, -1e-8, 0., np.log1p(1e4) + .001])
def test_log_range_numerical_tolerance(value):
    x = template()
    y = np.log1p(x / x.sum(1, keepdims=True) * 1e4).mean(0)
    y[0] = value
    result = wrap_state_predictions(y, x)
    assert result.row_depth_max_err == result.col_sum_max_err == 0


def test_explicit_log_clipping_matches_direct_mean_clipping():
    from celldatum import realize_counts
    x = template()
    y = np.log1p(x / x.sum(1, keepdims=True) * 1e4)
    y[0, 0], y[1, 1] = -2, 50
    result = wrap_state_predictions(y, x, clip_outliers=True)
    expected = realize_counts(x, np.clip(y.mean(0), 0, np.log1p(1e4)))
    np.testing.assert_array_equal(result.counts, expected.counts)


@pytest.mark.parametrize('factor,warning', [(1., False), (.8, False), (1.25, False), (.36, True), (2., True), (0., True)])
def test_measured_reference_depth_diagnostics_preserve_gate_contract(factor, warning):
    x = template() * 100
    ref = np.rint(x * factor).astype(np.int64)
    report = certify(x, x, pred_labels=['A'] * len(x), ref=ref, ref_labels=['A'] * len(ref))
    # Identical normalized composition has the same valid frozen-depth comparison.
    if factor > 0:
        assert report.passed
    for diagnostic in [report.blocks[0], report.gates['margin_error']]:
        assert diagnostic['control_mean_depth'] == float(x.sum(1).mean())
        assert diagnostic['output_mean_depth'] == float(x.sum(1).mean())
        assert diagnostic['ref_mean_depth'] == float(ref.sum(1).mean())
        ratio = float(x.sum(1).mean()) / float(ref.sum(1).mean()) if factor else None
        assert diagnostic['output_vs_ref_depth_ratio'] == ratio
        assert ('reference_depth_warning' in diagnostic) == warning
        if warning:
            assert 'cannot automatically recover' in diagnostic['reference_depth_warning']


def test_reference_depth_warning_in_one_block_survives_summary():
    x = template() * 100
    y = np.vstack([x, x, x])
    ref = np.vstack([x, x, x // 2])
    labels = ['A'] * len(x) + ['B'] * len(x) + ['C'] * len(x)
    report = certify(y, x, pred_labels=labels, ref=ref, ref_labels=labels)
    assert report.passed
    assert report.gates['margin_error']['reference_depth_warning_blocks'] == ['C']
    assert 'reference_depth_warning' in report.gates['margin_error']


def test_unmatched_reference_blocks_have_explicit_nullable_depth_diagnostics():
    x = template()
    report = certify(np.vstack([x, x]), x, pred_labels=['A'] * len(x) + ['B'] * len(x),
                     ref=x, ref_labels=['A'] * len(x))
    assert report.passed
    matched, unmatched = report.blocks
    assert unmatched['ref_mean_depth'] is unmatched['output_vs_ref_depth_ratio'] is None
    assert unmatched['control_mean_depth'] == unmatched['output_mean_depth'] == matched['control_mean_depth']
    assert report.gates['margin_error']['output_vs_ref_depth_ratio'] == 1
    assert report.gates['margin_error']['reference_depth_unmatched_blocks'] == ['B']


ARCHIVES = json.loads((Path(__file__).parent / 'data' / 'archived_12_certifications.json').read_text())


@pytest.mark.parametrize('archive', ARCHIVES, ids=lambda a: a['model'] + ':' + a['dataset'])
def test_archived_h5ad_block_diagnostics_are_rechecked_without_median_masking(archive):
    """Replay recorded real H5AD diagnostics; original matrix cache is not bundled."""
    protocol = archive['protocol']
    gate = _distribution_gate(archive['blocks'], protocol['max_jensen'],
                              protocol['min_dispersion'], protocol['max_bridge_drift'])
    known_violation = (archive['dataset'] == 'sciPlex2_A549_chemical' and
                      archive['model'] in ['PCA-CFM (CellFlow architecture)', 'Latent-DDPM (Squidiff architecture)'])
    assert archive['original_badge'] == 'PASS'
    assert gate['passed'] == (not known_violation)
    assert gate['failing_blocks'] == (['SAHA_50'] if known_violation else [])
    # Existing exact-margin and null-burden defenses stay closed for all archives.
    assert all(b['row_l1'] == 0 for b in archive['blocks'])
    assert all(b.get('null_rate', 0) <= protocol['max_null_rate'] for b in archive['blocks'])
