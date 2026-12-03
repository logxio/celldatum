import json
import numpy as np
import pytest
from celldatum import realize_counts
from celldatum.adapters import wrap_state_predictions
from celldatum.certify import certify, REALIZE_HINT
from celldatum.cli import main

S = 1e4


def counts(n=80, g=50, seed=0, shift=1.0):
    r = np.random.default_rng(seed)
    mu = r.gamma(2, 3, g) * shift
    depth = r.lognormal(0, .3, n)
    x = r.poisson(depth[:, None] * mu[None, :]).astype(np.int64)
    x[x.sum(1) == 0, 0] = 1
    return x


def logn(x):
    return np.log1p(x / x.sum(1, keepdims=True) * S)


def test_non_integer_fails_with_fix_hint():
    x = counts()
    report = certify(logn(x), x)
    assert report.badge == 'FAIL (Non-Integer Matrix)'
    assert 'celldatum realize' in report.gates['non_integer']['message']
    assert 'PyDESeq2' in report.gates['non_integer']['message']
    assert REALIZE_HINT.startswith('celldatum realize')


def test_negative_entries_fail_integer_gate():
    x = counts()
    y = x.copy().astype(float)
    y[0, 0] = -1
    assert certify(y, x).gates['non_integer']['passed'] is False


def test_other_gates_skipped_when_non_integer():
    x = counts()
    gates = certify(logn(x), x).gates
    assert all(gates[k]['passed'] is None for k in ['margin_error', 'jensen_and_dispersion', 'null_fp_burden', 'family_overlap'])


def test_exact_control_copy_in_null_block_passes():
    x = counts()
    report = certify(x, x, pred_labels=['control'] * len(x))
    assert report.badge == 'PASS'
    assert report.gates['null_fp_burden']['null_discoveries'] == 0
    assert report.gates['margin_error']['null_col_l1_total'] == 0


def test_naive_poisson_fails_margin_gate():
    x = counts()
    y = np.random.default_rng(1).poisson(x).astype(np.int64)
    report = certify(y, x, pred_labels=['control'] * len(x))
    assert report.gates['margin_error']['passed'] is False
    assert 'Margin Error' in report.badge


def test_realized_perturbation_closes_margins():
    x = counts()
    target = logn(x).mean(0) + np.r_[np.full(5, .6), np.zeros(45)]
    result = realize_counts(x, target)
    report = certify(result.counts, x, pred_labels=['GENE1'] * len(x))
    assert report.gates['margin_error']['passed'] is True
    assert report.gates['margin_error']['row_l1_total'] == 0


def test_shifted_null_block_triggers_null_fp_burden():
    x = counts(n=150, g=60)
    shifted = counts(n=150, g=60, seed=3, shift=1.6)
    report = certify(shifted, x, pred_labels=['control'] * len(x))
    assert report.gates['null_fp_burden']['passed'] is False
    assert 'Control-Null FP Burden' in report.badge


def test_null_fp_burden_not_evaluated_without_control_block():
    x = counts()
    report = certify(x, x, pred_labels=['A'] * len(x))
    assert report.gates['null_fp_burden']['passed'] is None


def test_unequal_cells_use_relative_depth_tolerance():
    x = counts(n=100)
    y = counts(n=60, seed=5)
    report = certify(y, x, pred_labels=['A'] * 60)
    assert report.blocks[0]['equal_cells'] is False
    assert report.blocks[0]['row_rel_l1'] < 0.5


def test_gene_alignment_reports_missing():
    x = counts(g=20)
    names_c = [f'g{i}' for i in range(20)]
    names_p = [f'g{i}' for i in range(5, 25)]
    report = certify(x[:, :20], x, pred_genes=names_p, ctrl_genes=names_c, pred_labels=['A'] * len(x), allow_gene_intersection=True)
    assert {k:report.protocol['genes'][k] for k in ('common','pred_missing','ctrl_missing')} == dict(common=15, pred_missing=5, ctrl_missing=5)


def test_family_overlap_gate_pass_and_fail():
    x = counts()
    families = {'A': ['F1'], 'B': ['F1'], 'C': ['F2']}
    overlap = certify(x, x, pred_labels=['B'] * len(x), families=families, train_genes=['A'])
    clean = certify(x, x, pred_labels=['C'] * len(x), families=families, train_genes=['A'])
    assert overlap.gates['family_overlap']['passed'] is False
    assert clean.gates['family_overlap']['passed'] is True
    assert 'Family Overlap' in overlap.badge


def test_family_gate_unevaluated_by_default():
    x = counts()
    assert certify(x, x).gates['family_overlap']['passed'] is None


def test_report_json_and_markdown_roundtrip(tmp_path):
    x = counts()
    report = certify(x, x, pred_labels=['control'] * len(x))
    payload = json.loads(report.to_json(tmp_path / 'c.json'))
    assert payload['badge'] == 'PASS' and payload['schema'] == 'celldatum.certify.v2'
    text = report.to_markdown(tmp_path / 'c.md')
    assert 'PASS' in text and chr(0x2014) not in text and chr(0x2013) not in text


def test_ref_column_tv_reported():
    x = counts()
    ref = counts(seed=9, shift=1.3)
    report = certify(x, x, pred_labels=['A'] * len(x), ref=ref, ref_labels=['A'] * len(ref))
    assert report.blocks[0]['col_tv_vs_ref'] >= 0
    assert report.gates['margin_error']['col_tv_vs_ref_mean'] is not None


def test_ctrl_must_be_integer():
    x = counts()
    with pytest.raises(ValueError):
        certify(x, x.astype(float) + .5)


def test_width_mismatch_without_names_raises():
    with pytest.raises(ValueError):
        certify(counts(g=10), counts(g=12))


def test_reference_cloud_none_is_default_behaviour():
    x = counts(n=40, g=30)
    target = logn(x).mean(0) + np.r_[np.full(3, .5), np.zeros(27)]
    a = realize_counts(x, target).counts
    b = realize_counts(x, target, reference_cloud=None).counts
    assert np.array_equal(a, b)


def test_reference_cloud_equal_control_is_identity():
    x = counts(n=40, g=30)
    result = realize_counts(x, reference_cloud=logn(x))
    assert np.array_equal(result.counts, x)
    assert result.diagnostics['null_identity'] is True


def test_reference_cloud_margins_exact_and_structure_kept():
    r = np.random.default_rng(4)
    x = counts(n=80, g=40)
    latent = r.normal(size=(80, 1))
    cloud = logn(x).mean(0) + .15 * latent @ r.normal(size=(1, 40)) + np.r_[np.full(4, .5), np.zeros(36)]
    cloud = np.clip(cloud, 0, None)
    ranked = realize_counts(x, reference_cloud=cloud)
    plain = realize_counts(x, cloud.mean(0))
    assert ranked.row_depth_max_err == 0 and ranked.col_sum_max_err == 0
    pc = np.linalg.svd(cloud - cloud.mean(0), full_matrices=False)[0][:, 0]

    def corr(c):
        y = logn(c.counts)
        z = (y - y.mean(0)) @ np.linalg.svd(cloud - cloud.mean(0), full_matrices=False)[2][0]
        return abs(np.corrcoef(z, pc)[0, 1])
    assert corr(ranked) > corr(plain)
    assert ranked.diagnostics['coupling'] == 'reference_cloud_rank'


def test_reference_cloud_unequal_cells_closes_margins():
    x = counts(n=60, g=30)
    cloud = np.clip(logn(counts(n=45, g=30, seed=8, shift=1.2)), 0, None)
    result = realize_counts(x, reference_cloud=cloud)
    assert result.counts.shape == x.shape
    assert result.row_depth_max_err == 0 and result.col_sum_max_err == 0


def test_reference_cloud_bad_width_raises():
    x = counts(g=30)
    with pytest.raises(ValueError):
        realize_counts(x, reference_cloud=np.ones((10, 29)))


def test_adapter_flag_matches_direct_cloud():
    x = counts(n=40, g=30)
    cloud = np.clip(logn(counts(n=40, g=30, seed=2, shift=1.4)), 0, None)
    via_adapter = wrap_state_predictions(cloud, x, preserve_cell_structure=True)
    direct = realize_counts(x, cloud.mean(0), reference_cloud=cloud)
    assert np.array_equal(via_adapter.counts, direct.counts)


def test_adapter_flag_needs_matrix():
    x = counts(n=40, g=30)
    with pytest.raises(ValueError):
        wrap_state_predictions(np.ones(30), x, preserve_cell_structure=True)


def test_template_cache_matches_fresh_fit_and_survives_cloud_calls():
    x = counts(n=40, g=30)
    target = logn(x).mean(0) + np.r_[np.full(3, .5), np.zeros(27)]
    first = realize_counts(x, target).counts
    cloud = np.clip(logn(counts(n=40, g=30, seed=6, shift=1.3)), 0, None)
    realize_counts(x, reference_cloud=cloud)
    again = realize_counts(x, target).counts
    assert np.array_equal(first, again)


def test_margin_gate_ignores_near_null_column_drift_but_reports_it():
    x = counts(n=60, g=40)
    target = logn(x).mean(0) + np.r_[np.full(2, .3), np.zeros(38)]
    near_null = realize_counts(x, target).counts
    report = certify(near_null, x, pred_labels=['control'] * len(x))
    assert report.gates['margin_error']['passed'] is True
    assert report.gates['margin_error']['null_col_l1_total'] > 0






GENES = [f'g{i}' for i in range(40)]








def test_cli_certify_npy_inputs(tmp_path):
    x = counts(n=60, g=40)
    np.save(tmp_path / 'ctrl.npy', x)
    np.save(tmp_path / 'pred.npy', x)
    assert main(['certify', str(tmp_path / 'pred.npy'), '--ctrl', str(tmp_path / 'ctrl.npy')]) in (0, 1)










def noisy_sparse_cloud():
    x = counts(n=400, g=120, seed=17)
    x[:, 80:] = 0
    ctrl_log = logn(x)
    noise = np.random.default_rng(29).normal(0, .25, ctrl_log.shape)
    # A paired zero-mean residual cloud tests the rectification bias in isolation.
    noise -= noise.mean(0)
    return x, ctrl_log + noise


@pytest.mark.parametrize('route', ['direct', 'adapter'])
def test_unclipped_sparse_cloud_mean_has_no_background_rectification(route, tmp_path):
    x, cloud = noisy_sparse_cloud()
    if route == 'direct':
        out = realize_counts(x, reference_cloud=cloud).counts
    elif route == 'adapter':
        # Deliberately signed residuals require explicit mean clipping, after aggregation.
        out = wrap_state_predictions(cloud, x, clip_outliers=True).counts
    else:
        from celldatum import realize_h5ad
        from test_h5ad_integration import make_h5ad
        genes = [f'g{i}' for i in range(x.shape[1])]
        make_h5ad(tmp_path / 'ctrl.h5ad', x, ['control'] * len(x), genes)
        make_h5ad(tmp_path / 'cloud.h5ad', cloud, ['control'] * len(cloud), genes)
        out = realize_h5ad(tmp_path / 'ctrl.h5ad', tmp_path / 'cloud.h5ad', tmp_path / 'out.h5ad',
                           clip_outliers=True).X.toarray()
    assert out[:, 80:].sum() <= 1
    report = certify(out, x, pred_labels=['control'] * len(x))
    assert report.gates['null_fp_burden']['empty_de_rate'] <= .05
    assert report.badge == 'PASS'


def test_iid_sparse_residual_background_is_not_rectified():
    x, _ = noisy_sparse_cloud()
    cloud = logn(x) + np.random.default_rng(29).normal(0, .25, x.shape)
    fixed = realize_counts(x, reference_cloud=cloud).counts
    biased = realize_counts(x, np.clip(cloud, 0, np.log1p(S)).mean(0)).counts
    assert fixed[:, 80:].sum() < biased[:, 80:].sum() / 8
    assert certify(fixed, x, pred_labels=['control'] * len(x)).gates['null_fp_burden']['empty_de_rate'] <= .05


def test_depth_stratified_copula_preserves_marginals_and_latent_signal():
    x = counts(n=400, g=200, seed=12)
    r = np.random.default_rng(8)
    latent = r.normal(size=(len(x), 1))
    direction = r.normal(size=(1, x.shape[1]))
    cloud = logn(x).mean(0) + .2 * latent @ direction
    cloud -= (cloud.mean(0) - logn(x).mean(0))
    cloud[:, :3] += .04
    ranked = realize_counts(x, reference_cloud=cloud)
    plain = realize_counts(x, np.clip(cloud.mean(0), 0, np.log1p(S)))
    report = certify(ranked.counts, x, pred_labels=['control'] * len(x))
    assert report.badge == 'PASS'
    assert abs(report.blocks[0]['jensen_delta']) < .02
    assert .85 < report.blocks[0]['dispersion_ratio'] < 1.15
    pc = np.linalg.svd(cloud - cloud.mean(0), full_matrices=False)[2][0]
    corr = lambda y: abs(np.corrcoef((logn(y) - logn(y).mean(0)) @ pc, (cloud - cloud.mean(0)) @ pc)[0, 1])
    assert corr(ranked.counts) > corr(plain.counts)




def test_unequal_noisy_cloud_passes_all_evaluated_gates():
    x = counts(n=400, g=200, seed=12)
    cloud = np.tile(logn(x), (2, 1))
    cloud += np.random.default_rng(8).normal(0, .05, cloud.shape)
    cloud -= cloud.mean(0) - logn(x).mean(0)
    cloud[:, :3] += .04
    result = realize_counts(x, reference_cloud=cloud)
    assert not result.diagnostics['null_identity']
    report = certify(result.counts, x, pred_labels=['control'] * len(x))
    assert report.badge == 'PASS'
    assert result.row_depth_max_err == 0 and result.col_sum_max_err == 0
    assert all(g['passed'] is not False for g in report.gates.values())


def test_float32_control_cloud_restores_original_pit_and_counts():
    x = counts(n=160, g=60)
    result = realize_counts(x, reference_cloud=logn(x).astype(np.float32))
    np.testing.assert_array_equal(result.counts, x)


@pytest.mark.parametrize('alpha', [0.0, 1e-4, .01, .1, 1.0, 10.0])
def test_fixed_quadrature_agrees_with_independent_adaptive_integral(alpha):
    from scipy.integrate import quad
    from celldatum._core.moments import expected_log1p_nb, invert_log_mean
    depths = np.array([800., 2000., 8000.])
    for target in [1e-6, .01, .3, 2.0]:
        q = invert_log_mean(target, alpha, depths, S)
        mu, scale = q * depths / 1e6, S / depths
        def integrand(t):
            v = -np.expm1(-scale * t)
            z = -mu * v if alpha == 0 else -np.log1p(alpha * mu * v) / alpha
            return np.mean(-np.expm1(z)) * np.exp(-t) / t
        exact = quad(integrand, 0, np.inf, epsabs=1e-15, epsrel=2e-12, limit=300)[0]
        assert abs(expected_log1p_nb(mu, alpha, scale) - exact) / exact < 1e-9
        assert abs(exact - target) / target < 1e-9


@pytest.mark.parametrize('wide', [False, True])
def test_cached_empirical_depth_quadrature_matches_full_mixture(wide):
    from celldatum._core.moments import expected_log1p_nb, invert_log_mean
    depths = (np.geomspace(50, 200000, 800) if wide else np.random.default_rng(2).integers(500, 15000, 800))
    for alpha in [0., 1e-4, .1, 10.]:
        for y in [1e-6, .01, .5, 3.]:
            q = invert_log_mean(y, alpha, depths, S)
            assert abs(expected_log1p_nb(q * depths / 1e6, alpha, S / depths) - y) / y < 1e-9


@pytest.mark.parametrize('n,cuts', [(17, [0, 17]), (33, [0, 16, 33]),
                                  (50, [0, 16, 32, 50]), (81, [0, 16, 32, 48, 64, 81]),
                                  (101, [0, 16, 32, 48, 64, 80, 101])])
def test_short_trailing_stratum_preserves_every_control_pit(n, cuts):
    from celldatum.realize import _cloud_copula
    rng = np.random.default_rng(74)
    rows = rng.permutation(np.arange(n) + 100)
    control_pit = rng.uniform(.01, .99, (n, 13))
    cloud = rng.normal(size=(n + 7, 13))
    out = _cloud_copula(cloud, rows, control_pit)
    assert np.isfinite(out).all()
    order = np.argsort(rows, kind='stable')
    for lo, hi in zip(cuts, cuts[1:]):
        subset = order[lo:hi]
        np.testing.assert_array_equal(np.sort(out[subset], axis=0), np.sort(control_pit[subset], axis=0))


def test_control_null_burden_schema_and_denominators():
    x = counts(n=50, g=20)
    report = certify(x, x, pred_labels=['control'] * len(x))
    assert set(report.gates) == {'non_integer', 'margin_error', 'jensen_and_dispersion',
                                 'null_fp_burden', 'family_overlap'}
    gate = report.gates['null_fp_burden']
    assert gate['empty_de_rate'] == report.blocks[0]['null_calls'] / x.shape[1]
    assert gate['null_any_discovery_rate'] == float(report.blocks[0]['null_calls'] > 0)
    assert report.to_dict()['schema'] == 'celldatum.certify.v2'
    assert 'null_fp_burden' in json.loads(report.to_json())['gates']














import importlib.util
if importlib.util.find_spec('anndata') is not None:
    def layer_archives(tmp_path):
        from test_h5ad_integration import make_h5ad
        import anndata as ad
        x = counts(n=60, g=40)
        cp, pp = tmp_path/'ctrl.h5ad', tmp_path/'pred.h5ad'
        make_h5ad(cp, x, ['control']*60, GENES, layer='counts')
        c = ad.read_h5ad(cp); c.X = logn(x).astype(np.float32); c.write_h5ad(cp)
        make_h5ad(pp, logn(x), ['control']*60, GENES)
        return x, cp, pp

    def test_asymmetric_control_counts_and_external_prediction(tmp_path):
        from celldatum import realize_h5ad
        from celldatum.certify import certify_files
        x, cp, pp = layer_archives(tmp_path)
        assert certify_files(pp, cp, ctrl_layer='counts').badge == 'FAIL (Non-Integer Matrix)'
        out = realize_h5ad(cp, pp, tmp_path/'out.h5ad', ctrl_layer='counts')
        np.testing.assert_array_equal(out.X.toarray(), x)
        assert certify_files(tmp_path/'out.h5ad', cp, ctrl_layer='counts').badge == 'PASS'

    def test_realize_independent_prediction_layer_and_legacy_alias(tmp_path):
        from celldatum import realize_h5ad
        import anndata as ad
        x, cp, pp = layer_archives(tmp_path)
        p = ad.read_h5ad(pp); p.layers['model'] = p.X.copy(); p.X[:] = 0; p.write_h5ad(pp)
        a = realize_h5ad(cp, pp, tmp_path/'out.h5ad', ctrl_layer='counts', pred_layer='model')
        b = realize_h5ad(cp, pp, tmp_path/'old.h5ad', layer='counts', pred_layer='model')
        np.testing.assert_array_equal(a.X.toarray(), x)
        np.testing.assert_array_equal(a.X.toarray(), b.X.toarray())
        with pytest.raises(ValueError, match='must agree'):
            realize_h5ad(cp, pp, tmp_path/'bad.h5ad', layer='other', ctrl_layer='counts')

    def test_certify_independent_layers_and_strict_shared_layer(tmp_path):
        from celldatum.certify import certify_files
        import anndata as ad
        x, cp, pp = layer_archives(tmp_path)
        # A legacy shared selector can read external predictions without that layer.
        assert certify_files(pp, cp, layer='counts').badge == 'FAIL (Non-Integer Matrix)'
        with pytest.raises(KeyError):
            certify_files(pp, cp, ctrl_layer='counts', pred_layer='missing')
        p = ad.read_h5ad(pp); p.layers['pred_counts'] = x; p.write_h5ad(pp)
        r = ad.read_h5ad(cp); r.layers['reference'] = x; r.write_h5ad(tmp_path/'ref.h5ad')
        assert certify_files(pp, cp, ref_path=tmp_path/'ref.h5ad', ctrl_layer='counts',
                             pred_layer='pred_counts', ref_layer='reference').badge == 'PASS'
        with pytest.raises(KeyError):
            certify_files(pp, cp, layer='missing')
