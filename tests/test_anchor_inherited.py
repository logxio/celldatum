"""Anchor invariants, overlap probes, and per-component TabPFN interface tests."""
import numpy as np
import pytest
from celldatum._core import anchor as anchor_mod


def fixture_data(n=15, g=9):
    rng = np.random.default_rng(34)
    genes = [f'G{i}' for i in range(g)]
    targets = [f'T{i}' for i in range(n)]
    y = rng.normal(size=(n, g))
    names = targets + ['TEST']
    fm = {t: rng.normal(size=12) for t in names}
    xctx = {t: rng.normal(size=g) for t in names}
    counts = rng.poisson(3, (30, g))
    return targets, y, np.asarray(targets), genes, fm, xctx, counts


class FakeRegressor:
    records = []
    def __init__(self, **options):
        self.options = options
    def fit(self, x, y):
        self.width = x.shape[1]
        self.value = float(np.mean(y))
        self.records.append((dict(self.options), np.asarray(x).copy(), np.asarray(y).copy()))
        return self
    def predict(self, x):
        assert x.shape[1] == self.width
        return np.full(len(x), self.value)


def test_official_bilinear_normal_equations_and_dual():
    rng = np.random.default_rng(1)
    y, a = rng.normal(size=(8, 5)), rng.normal(size=(8, 3))
    for width in [2, 20]:
        b = rng.normal(size=(width, 5))
        k, c = anchor_mod.solve_y_axb(y, a, b)
        np.testing.assert_allclose((a.T@a+.1*np.eye(3))@k@(b@b.T+.1*np.eye(width)),
                                   a.T@(y-c)@b.T, atol=1e-10)


def test_simplex_contains_best_single_and_has_valid_weights():
    rng = np.random.default_rng(2)
    y = rng.normal(size=(10, 6))
    a = np.stack([y, rng.normal(size=y.shape)], axis=-1)
    w = anchor_mod.simplex_gate(a, y)
    assert np.all(w >= 0) and abs(w.sum()-1) < 1e-12
    assert np.mean((a@w-y)**2) < 1e-10


def test_mask_removes_composite_targets_and_response_family_columns_without_mutation():
    original = {'A+B': np.array([1., 2., 3.]), 'C': np.array([4., 5., 6.])}
    masked = anchor_mod.mask_cross_context(original, {'B'}, ['A', 'B', 'C'])
    np.testing.assert_array_equal(masked['A+B'], [0, 0, 0])
    np.testing.assert_array_equal(masked['C'], [4, 0, 6])
    np.testing.assert_array_equal(original['C'], [4, 5, 6])
    with pytest.raises(ValueError, match='axis mismatch'):
        anchor_mod.mask_cross_context(original, {'B'}, ['A'])


def test_connected_families_and_shared_double_components():
    families = {'A': ['f1'], 'B': ['f1', 'f2'], 'C': ['f2'], 'D': ['f3']}
    groups = anchor_mod.connected_family_groups(['A', 'C', 'D', 'D+E', 'E', 'F'], families)
    assert groups[0] == groups[1]
    assert groups[2] == groups[3] == groups[4]
    assert len(set(groups)) == 3
    assert anchor_mod.family_closure({'A'}, families) == {'A', 'B', 'C'}


def test_fold_rejects_false_group_split_of_shared_gene():
    y = np.arange(24).reshape(6, 4)
    with pytest.raises(ValueError, match='split shared genes'):
        anchor_mod.fold_anchors(['A', 'A+B', 'C', 'D', 'E', 'F'], y, np.arange(6), list('ABCD'))


def test_all_anchor_penalties_and_exact_observed_additive():
    y = np.array([[1., 2., 3.], [4., 5., 6.], [2., 1., 4.]])
    emb = dict(zip('ABC', np.eye(3)))
    model = anchor_mod.Anchors(list('ABC'), emb, emb, emb, include_additive=True).fit(list('ABC'), y)
    p, names = model.predict(['A+B'])
    np.testing.assert_array_equal(p[0, :, names.index('additive')], y[0]+y[1])
    for name in ['lpm_self', 'lpm_fm', 'xctx']:
        assert all(f'{name}:{penalty}' in names for penalty in [.1, 1., 10.])
    assert 'gears_coexpr:1.0' in names and 'gears_coexpr:10.0' in names


def test_single_predictor_uses_zero_and_coexpression_not_training_label_additive():
    targets, y, groups, genes, fm, xctx, counts = fixture_data()
    control = anchor_mod.ControlFeatures(counts, genes, genes, fm)
    m = anchor_mod.Anchors(genes, fm, xctx, control.coexpr).fit(targets, y)
    p, names = m.predict(['TEST'])
    assert 'additive' not in names and 'zero_baseline' in names
    np.testing.assert_array_equal(p[:, :, names.index('zero_baseline')], 0)


def test_control_coexpression_factor_matches_exact_pearson_profile_kernel():
    rng = np.random.default_rng(5)
    x = rng.poisson(3, (25, 8)).astype(float)
    genes = list('ABCDEFGH')
    c = anchor_mod.ControlFeatures(x, genes, genes[:5])
    v = x-x.mean(0)
    v /= np.linalg.norm(v, axis=0)
    profiles = v.T@v[:, :5]
    factor = np.stack([c.coexpr[g] for g in genes])
    np.testing.assert_allclose(factor@factor.T, profiles@profiles.T, atol=1e-12)
    expected_hub = np.linalg.norm(v.T@v, axis=1)
    np.testing.assert_allclose([c.stats[g][3] for g in genes], expected_hub)


def test_physical_saturation_uses_only_fold_training_singles():
    y = np.array([[1., 0., 2.], [0., 2., 1.], [2., 1., 0.]])
    emb = dict(zip('ABC', np.eye(3)))
    model = anchor_mod.Anchors(list('ABC'), emb).fit(list('ABC'), y)
    control = anchor_mod.ControlFeatures(np.array([[1, 0, 2], [2, 1, 3], [0, 0, 1]]), list('ABC'), list('ABC'), emb)
    feat = control.features(['A+B'], model)
    a, b = y[:2]
    expected = [np.linalg.norm(a)+np.linalg.norm(b), abs(np.linalg.norm(a)-np.linalg.norm(b)),
                np.linalg.norm(a+b), a@b/(np.linalg.norm(a)*np.linalg.norm(b)),
                np.linalg.norm(a*b), np.max(abs(a+b)), 2]
    np.testing.assert_allclose(feat[0, 15:22], expected)
    model.single.pop('B')
    assert control.features(['A+B'], model)[0, 21] == 1


def test_per_component_tabpfn_never_stacks_rows_and_has_five_gbdt_bags():
    FakeRegressor.records = []
    rng = np.random.default_rng(7)
    x, r = rng.normal(size=(1100, 7)), rng.normal(size=(1100, 19))
    model = anchor_mod.Residuals(tabpfn_factory=FakeRegressor, gbdt_factory=FakeRegressor).fit(x, r)
    a, b = model.predict(x[:3])
    teachers = [record for record in FakeRegressor.records if record[0].get('device') == model.device]
    assert len(teachers) == 16 and len(model.models) == 5
    rows=512 if model.device=='cpu' else 1100
    assert all(item[1].shape == (rows, 7) and item[2].shape == (rows,) for item in teachers)
    assert all(item[0].get('ignore_pretraining_limits',False)==(rows>1000) for item in teachers)
    assert all(item[0]['fit_mode'] == 'low_memory' for item in teachers)
    assert a.shape == b.shape == (3, 19)
    assert model.audit['tabpfn_component_fits'] == 16


def test_tabpfn_training_subsample_is_bounded_and_deterministic():
    rng = np.random.default_rng(8)
    x, r = rng.normal(size=(2100, 4)), rng.normal(size=(2100, 3))
    models = [anchor_mod.Residuals(tabpfn_factory=FakeRegressor, gbdt_factory=FakeRegressor).fit(x, r) for _ in range(2)]
    assert models[0].tabpfn_x.shape == (512 if models[0].device=='cpu' else 2048, 4)
    np.testing.assert_array_equal(models[0].tabpfn_x, models[1].tabpfn_x)


def test_heldout_labels_cannot_affect_own_fold_predictions_or_physical_features():
    targets, y, groups, genes, fm, xctx, counts = fixture_data()
    controls = anchor_mod.ControlFeatures(counts, genes, genes, fm)
    kwargs = dict(controls=controls, xctx_response_genes=genes, return_features=True)
    first = anchor_mod.fold_anchors(targets, y, groups, genes, fm, xctx, **kwargs)
    tr, va, _ = next(anchor_mod._splits(targets, y, groups))
    changed = y.copy()
    changed[va] += 1000
    second = anchor_mod.fold_anchors(targets, changed, groups, genes, fm, xctx, **kwargs)
    np.testing.assert_array_equal(first[0][va], second[0][va])
    np.testing.assert_array_equal(first[2][va], second[2][va])


def test_nested_residual_pipeline_and_masking_receipts():
    targets, y, groups, genes, fm, xctx, counts = fixture_data()
    families = {t: [t] for t in targets+['TEST']}
    pred, audit, components = anchor_mod.fit_predict(targets, y, groups, ['TEST'], genes, fm, xctx,
        residuals=True, ntc_counts=counts, ntc_genes=genes, family_by_gene=families,
        xctx_response_genes=genes, residual_options={'tabpfn_factory': FakeRegressor,
        'gbdt_factory': FakeRegressor, 'max_components': 3})
    assert pred.shape == (1, len(genes))
    assert components.shape[-1] == len(audit['weights'])
    assert audit['anchor_names'][-2:] == ['TabPFN2_res', 'GBDT_res']
    assert len(audit['residual_fits']) == 6 and len(audit['inner_folds']) == 25
    assert all('TEST' in fold['masked_genes'] for fold in audit['inner_folds'])
    assert audit['full_four_anchor'] and audit['physical_features_fold_local']
    assert all(fit['tabpfn_component_fits'] == 3 for fit in audit['residual_fits'])
    np.testing.assert_allclose(pred, components @ np.array(audit['weights']))


def test_overlap_rejected_except_explicit_distinct_context_transfer():
    targets, y, groups, genes, fm, xctx, _ = fixture_data()
    with pytest.raises(ValueError, match='target overlap'):
        anchor_mod.fit_predict(targets, y, groups, [targets[0]], genes, fm, xctx)
    with pytest.raises(ValueError, match='distinct context'):
        anchor_mod.fit_predict(targets, y, groups, [targets[0]], genes, fm, xctx,
                        allow_cross_context_target_overlap=True)
    with pytest.raises(ValueError, match='distinct context'):
        anchor_mod.fit_predict(targets, y, groups, [targets[0]], genes, fm, xctx,
            allow_cross_context_target_overlap=True, training_context=['jurkat', 'rpe1'], test_context='jurkat')
    _, audit, _ = anchor_mod.fit_predict(targets, y, groups, [targets[0]], genes, fm, xctx,
        allow_cross_context_target_overlap=True, training_context=['k562', 'rpe1'], test_context='jurkat')
    assert audit['train_test_target_overlap'] == 1 and audit['context_transfer']
    assert audit['masked_test_genes'] == []


def test_family_mask_requires_response_axis():
    targets, y, groups, genes, fm, xctx, _ = fixture_data()
    with pytest.raises(ValueError, match='response gene axis'):
        anchor_mod.fit_predict(targets, y, groups, ['TEST'], genes, fm, xctx, family_by_gene={})


def test_cis_trans_orthogonal_decomposition_preserves_offdiag_and_beats_single():
    rng = np.random.default_rng(42)
    n, g = 60, 120
    genes = [f'G{i}' for i in range(g)]
    targets = genes[:n]
    mu = rng.lognormal(0.6, 0.8, size=g)
    ntc = rng.poisson(mu[None, :], size=(120, g)).astype(float)
    b0 = np.log1p(ntc / ntc.sum(1, keepdims=True) * 1e4).mean(0)
    z = rng.normal(size=(n, 4))
    v = rng.normal(scale=0.05, size=(4, g))
    y = z @ v + rng.normal(scale=0.015, size=(n, g))
    for i in range(n):
        y[i, i] = np.log1p(0.2 * np.expm1(b0[i])) - b0[i]
    fm = {genes[i]: np.r_[z[i], rng.normal(scale=0.2, size=4)] if i < n else rng.normal(size=8) for i in range(g)}
    tr_t, te_t = targets[:45], targets[45:]
    pred, audit, comps = anchor_mod.fit_predict(
        tr_t, y[:45], np.array(tr_t), te_t, genes, fm=fm, xctx=None,
        residuals=False, ntc_counts=ntc, ntc_genes=genes)
    diag_te = anchor_mod._diag_mask(te_t, genes)
    offdiag_te = ~diag_te
    trans_only = comps @ np.array(audit['weights'])
    # Off-diagonal trans network entries must match pure trans simplex exactly (zero shrinkage distortion).
    np.testing.assert_allclose(pred[offdiag_te], trans_only[offdiag_te], atol=1e-12)
    assert audit['cis_trans_orthogonal'] and audit['cis_alpha_prior'] > 0.5
    mse_orth = float(np.mean((pred - y[45:]) ** 2))
    mse_trans = float(np.mean((trans_only - y[45:]) ** 2))
    best_single = min(float(np.mean((comps[:, :, k] - y[45:]) ** 2)) for k in range(comps.shape[-1]))
    assert mse_orth < mse_trans * 0.5
    assert mse_orth < best_single


def test_zeroshot_stratified_cis_operator_separates_seen_and_unseen():
    rng = np.random.default_rng(99)
    g = 80
    genes = [f'G{i}' for i in range(g)]
    all_targets = genes[:50]
    shared = all_targets[:25]
    unseen_a, unseen_b, unseen_c = all_targets[25:33], all_targets[33:41], all_targets[41:50]
    trans_truth = {t: rng.normal(scale=0.04, size=g) for t in all_targets}
    states = []
    for ctx_targets, scale_b in [(shared + unseen_a, 1.0), (shared + unseen_b, 1.2), (shared + unseen_c, 0.9)]:
        ntc = rng.poisson(rng.lognormal(0.5, 0.7, size=g)[None, :] * scale_b, size=(60, g)).astype(float)
        logged = np.log1p(ntc / ntc.sum(1, keepdims=True) * 1e4)
        b0 = logged.mean(0)
        real = {'': b0}
        for t in ctx_targets:
            col = genes.index(t)
            delta = trans_truth[t].copy()
            delta[col] = np.log1p(0.2 * np.expm1(b0[col])) - b0[col]
            real[t] = np.maximum(b0 + delta, 0.0)
        states.append({'genes': genes, 'control_rows': logged, 'real': real})
    test_targets = shared[:10] + unseen_c
    pred, pred_lin, anc, receipt = anchor_mod.fit_predict_zeroshot_context(
        states[:2], states[2]['control_rows'], genes, test_targets, fm=None, residuals=False)
    y_te = np.array([states[2]['real'][t] - states[2]['real'][''] for t in test_targets])
    diag_te = anchor_mod._diag_mask(test_targets, genes)
    # Both seen and unseen test targets must accurately recover cis diagonal knockdown.
    unseen_diag = diag_te[10:]
    assert float(np.mean((pred[10:][unseen_diag] - y_te[10:][unseen_diag]) ** 2)) < 0.05
    assert float(np.mean((pred - y_te) ** 2)) < float(np.mean((anc[:, :, receipt['best_single_anchor_index']] - y_te) ** 2))
