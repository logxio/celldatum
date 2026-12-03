"""Optional H5AD integration tests; array tests remain collectable without AnnData."""
import json
import numpy as np
import pytest
ad = pytest.importorskip('anndata')
pd = pytest.importorskip('pandas')
from celldatum import realize_counts
from celldatum.adapters import wrap_state_predictions
from celldatum.certify import certify, REALIZE_HINT
from celldatum.cli import main
from test_certify_and_h5ad import counts, logn, noisy_sparse_cloud

GENES = [f'g{i}' for i in range(40)]

def make_h5ad(path, x, labels, genes, layer=None):
    obs = pd.DataFrame({'perturbation': labels}, index=[f'c{i}' for i in range(len(x))])
    adata = ad.AnnData(X=x.astype(np.float32), obs=obs, var=pd.DataFrame(index=genes))
    if layer:
        adata.layers[layer] = x.astype(np.float32)
        adata.X = np.zeros_like(x, dtype=np.float32)
    adata.write_h5ad(path)


def test_cli_certify_h5ad_pass(tmp_path):
    x = counts(n=60, g=40)
    make_h5ad(tmp_path / 'ctrl.h5ad', x, ['control'] * 60, GENES)
    make_h5ad(tmp_path / 'pred.h5ad', x, ['control'] * 60, GENES)
    code = main(['certify', str(tmp_path / 'pred.h5ad'), '--ctrl', str(tmp_path / 'ctrl.h5ad'),
                 '-o', str(tmp_path / 'r.md'), '--json', str(tmp_path / 'r.json')])
    assert code == 0
    assert json.loads((tmp_path / 'r.json').read_text())['badge'] == 'PASS'
    assert (tmp_path / 'r.md').read_text().startswith('# CellDatum certify: PASS')


def test_cli_certify_h5ad_non_integer_exit_one(tmp_path, capsys):
    x = counts(n=60, g=40)
    make_h5ad(tmp_path / 'ctrl.h5ad', x, ['control'] * 60, GENES)
    make_h5ad(tmp_path / 'pred.h5ad', logn(x), ['control'] * 60, GENES)
    assert main(['certify', str(tmp_path / 'pred.h5ad'), '--ctrl', str(tmp_path / 'ctrl.h5ad')]) == 1
    out = capsys.readouterr().out
    assert 'FAIL (Non-Integer Matrix)' in out and 'celldatum realize' in out


def test_cli_certify_reads_layer(tmp_path):
    x = counts(n=60, g=40)
    make_h5ad(tmp_path / 'ctrl.h5ad', x, ['control'] * 60, GENES, layer='counts')
    make_h5ad(tmp_path / 'pred.h5ad', x, ['control'] * 60, GENES, layer='counts')
    assert main(['certify', str(tmp_path / 'pred.h5ad'), '--ctrl', str(tmp_path / 'ctrl.h5ad'),
                 '--layer', 'counts']) == 0


def test_cli_certify_missing_ctrl_label_raises(tmp_path):
    x = counts(n=60, g=40)
    make_h5ad(tmp_path / 'ctrl.h5ad', x, ['other'] * 60, GENES)
    make_h5ad(tmp_path / 'pred.h5ad', x, ['A'] * 60, GENES)
    with pytest.raises(ValueError):
        main(['certify', str(tmp_path / 'pred.h5ad'), '--ctrl', str(tmp_path / 'ctrl.h5ad')])


def test_cli_realize_h5ad_groups_and_certifies(tmp_path):
    x = counts(n=60, g=40)
    log = logn(x)
    pred = np.vstack([log[:20] + np.r_[np.full(4, .5), np.zeros(36)], log[:25]])
    labels = ['KO1'] * 20 + ['KO2'] * 25
    make_h5ad(tmp_path / 'ctrl.h5ad', x, ['control'] * 60, GENES)
    make_h5ad(tmp_path / 'pred.h5ad', pred, labels, GENES)
    assert main(['realize', str(tmp_path / 'ctrl.h5ad'), str(tmp_path / 'pred.h5ad'), str(tmp_path / 'out.h5ad')]) == 0
    out = ad.read_h5ad(tmp_path / 'out.h5ad')
    assert out.shape == (120, 40)
    assert set(out.obs['perturbation']) == {'KO1', 'KO2'}
    assert out.uns['celldatum']['row_depth_max_err'] == 0 and out.uns['celldatum']['col_sum_max_err'] == 0
    dense_x = out.X.toarray()
    assert np.array_equal(dense_x, np.rint(dense_x))
    block = dense_x[out.obs['perturbation'].values == 'KO1']
    assert np.array_equal(np.sort(block.sum(1)), np.sort(x.sum(1)))
    assert main(['certify', str(tmp_path / 'out.h5ad'), '--ctrl', str(tmp_path / 'ctrl.h5ad')]) == 0


def test_cli_realize_h5ad_preserve_cell_structure(tmp_path):
    x = counts(n=50, g=40)
    log = logn(x)
    pred = np.clip(log + np.random.default_rng(2).normal(0, .1, log.shape), 0, None)
    make_h5ad(tmp_path / 'ctrl.h5ad', x, ['control'] * 50, GENES)
    make_h5ad(tmp_path / 'pred.h5ad', pred, ['KO'] * 50, GENES)
    assert main(['realize', str(tmp_path / 'ctrl.h5ad'), str(tmp_path / 'pred.h5ad'),
                 str(tmp_path / 'out.h5ad'), '--preserve-cell-structure']) == 0
    out = ad.read_h5ad(tmp_path / 'out.h5ad')
    assert out.uns['celldatum']['coupling'] == 'reference_cloud_rank'


def test_cli_realize_h5ad_gene_alignment(tmp_path):
    x = counts(n=50, g=40)
    log = logn(x)
    make_h5ad(tmp_path / 'ctrl.h5ad', x, ['control'] * 50, GENES)
    make_h5ad(tmp_path / 'pred.h5ad', log[:, 3:], ['KO'] * 50, GENES[3:])
    main(['realize', str(tmp_path / 'ctrl.h5ad'), str(tmp_path / 'pred.h5ad'), str(tmp_path / 'out.h5ad'), '--allow-gene-intersection'])
    out = ad.read_h5ad(tmp_path / 'out.h5ad')
    assert out.shape[1] == 37 and out.uns['celldatum']['gene_alignment']['only_first'] == 3


def test_cli_ranked_noisy_null_passes_certification(tmp_path):
    x = counts(n=400, g=200, seed=12)
    rng = np.random.default_rng(8)
    cloud = logn(x).mean(0) + .2 * rng.normal(size=(len(x), 1)) @ rng.normal(size=(1, x.shape[1]))
    cloud -= cloud.mean(0) - logn(x).mean(0)
    cloud[:, :3] += .04
    genes = [f'g{i}' for i in range(x.shape[1])]
    make_h5ad(tmp_path / 'ctrl.h5ad', x, ['control'] * len(x), genes)
    make_h5ad(tmp_path / 'cloud.h5ad', cloud, ['control'] * len(cloud), genes)
    assert main(['realize', str(tmp_path / 'ctrl.h5ad'), str(tmp_path / 'cloud.h5ad'), str(tmp_path / 'out.h5ad'),
                 '--preserve-cell-structure']) == 0
    assert main(['certify', str(tmp_path / 'out.h5ad'), '--ctrl', str(tmp_path / 'ctrl.h5ad'),
                 '--json', str(tmp_path / 'cert.json')]) == 0
    cert = json.loads((tmp_path / 'cert.json').read_text())
    assert cert['badge'] == 'PASS'
    assert cert['gates']['jensen_and_dispersion']['jensen_abs_median'] < .02
    assert .85 < cert['gates']['jensen_and_dispersion']['dispersion_ratio_median'] < 1.15
    out = ad.read_h5ad(tmp_path / 'out.h5ad')
    block = json.loads(out.uns['celldatum']['certificate_json'])['control']
    assert not block['diagnostics']['null_identity']


@pytest.mark.parametrize('obs_flag,ctrl_flag', [('--obs-key', '--control-label'),
                                               ('--pert-key', '--ctrl-label')])
def test_cli_custom_condition_control_label_and_layers(tmp_path, obs_flag, ctrl_flag):
    """STATE/CellFlow-style labels round-trip using a raw count layer, not normalized X."""
    x = counts(n=12, g=8)
    genes = [f'g{i}' for i in range(x.shape[1])]
    ctrl_path, pred_path, out_path = [tmp_path / name for name in ['ctrl.h5ad', 'pred.h5ad', 'out.h5ad']]
    ctrl = ad.AnnData(X=np.log1p(x), obs=pd.DataFrame({'condition': ['NTC'] * len(x)},
                        index=[f'c{i}' for i in range(len(x))]), var=pd.DataFrame(index=genes))
    ctrl.layers['raw_umi'] = x
    ctrl.write_h5ad(ctrl_path)
    pred = ad.AnnData(X=logn(x).mean(0)[None, ::-1],
                       obs=pd.DataFrame({'condition': ['NTC']}, index=['mean']),
                       var=pd.DataFrame(index=genes[::-1]))
    pred.write_h5ad(pred_path)
    flags = [obs_flag, 'condition', ctrl_flag, 'NTC']
    assert main(['realize', str(ctrl_path), str(pred_path), str(out_path), '--layer', 'raw_umi', *flags]) == 0
    out = ad.read_h5ad(out_path)
    np.testing.assert_array_equal(out.X.toarray(), x)
    assert list(out.obs['condition']) == ['NTC'] * len(x)
    # certify's selected layer applies to every file, unlike realize's control-only layer.
    with pytest.raises(ValueError, match='control matrix must hold nonnegative integer counts'):
        main(['certify', str(out_path), '--ctrl', str(ctrl_path), *flags,
              '--json', str(tmp_path / 'cert.json')])
    ctrl.layers['counts'] = x
    ctrl.write_h5ad(ctrl_path)
    assert main(['certify', str(out_path), '--ctrl', str(ctrl_path), '--layer', 'counts', *flags,
                 '--json', str(tmp_path / 'cert.json')]) == 0
    report = json.loads((tmp_path / 'cert.json').read_text())
    assert report['gates']['null_fp_burden']['null_discoveries'] == 0
    assert report['gates']['margin_error']['row_l1_total'] == 0


def sparse_control(tmp_path, n=300, g=40):
    from scipy import sparse
    x = sparse.csr_matrix(counts(n=n, g=g))
    obs = pd.DataFrame({'perturbation': ['control'] * n}, index=[f'c{i}' for i in range(n)])
    ad.AnnData(X=x.astype(np.float32), obs=obs, var=pd.DataFrame(index=GENES)).write_h5ad(tmp_path / 'ctrl.h5ad')
    return x.toarray()


def test_template_cells_subsample_is_seeded_and_recorded(tmp_path):
    x = sparse_control(tmp_path)
    make_h5ad(tmp_path / 'pred.h5ad', logn(x[:10]), ['KO'] * 10, GENES)
    runs = {}
    for name, seed in [('a', 3), ('b', 3), ('c', 4)]:
        args = ['realize', str(tmp_path / 'ctrl.h5ad'), str(tmp_path / 'pred.h5ad'), str(tmp_path / f'{name}.h5ad'),
                '--template-cells', '50', '--template-seed', str(seed)]
        assert main(args) == 0
        runs[name] = ad.read_h5ad(tmp_path / f'{name}.h5ad')
    a, b, c = runs['a'], runs['b'], runs['c']
    assert a.shape[0] == 50 and a.uns['celldatum']['template_cells_used'] == 50 and a.uns['celldatum']['template_seed'] == 3
    assert list(a.obs['celldatum_template']) == list(b.obs['celldatum_template'])
    assert len(set(a.obs['celldatum_template'])) == 50
    assert list(a.obs['celldatum_template']) != list(c.obs['celldatum_template'])
    assert np.array_equal(a.X.toarray(), b.X.toarray())
    assert a.uns['celldatum']['row_depth_max_err'] == 0 and a.uns['celldatum']['col_sum_max_err'] == 0


def test_template_cells_default_and_oversize_keep_every_control(tmp_path):
    from celldatum import realize_h5ad
    x = sparse_control(tmp_path, n=60)
    make_h5ad(tmp_path / 'pred.h5ad', logn(x[:5]), ['KO'] * 5, GENES)
    full = realize_h5ad(tmp_path / 'ctrl.h5ad', tmp_path / 'pred.h5ad', tmp_path / 'f.h5ad')
    big = realize_h5ad(tmp_path / 'ctrl.h5ad', tmp_path / 'pred.h5ad', tmp_path / 'g.h5ad', template_cells=1000)
    assert full.shape[0] == big.shape[0] == 60
    assert np.array_equal(full.X.toarray(), big.X.toarray())


@pytest.mark.parametrize('bad', [0, -3, True, 2.5, '5'])
def test_template_cells_rejects_invalid_values(tmp_path, bad):
    from celldatum import realize_h5ad
    x = sparse_control(tmp_path, n=20)
    make_h5ad(tmp_path / 'pred.h5ad', logn(x[:5]), ['KO'] * 5, GENES)
    with pytest.raises(ValueError, match='template_cells'):
        realize_h5ad(tmp_path / 'ctrl.h5ad', tmp_path / 'pred.h5ad', tmp_path / 'o.h5ad', template_cells=bad)


def test_certify_warns_when_templates_are_reference_cells(tmp_path):
    x = sparse_control(tmp_path, n=60)
    make_h5ad(tmp_path / 'pred.h5ad', logn(x[:5]), ['KO'] * 5, GENES)
    assert main(['realize', str(tmp_path / 'ctrl.h5ad'), str(tmp_path / 'pred.h5ad'), str(tmp_path / 'out.h5ad')]) == 0
    make_h5ad(tmp_path / 'ref.h5ad', x, ['KO'] * 60, GENES)
    from celldatum.certify import certify_files
    overlapped = certify_files(tmp_path / 'out.h5ad', tmp_path / 'ctrl.h5ad', ref_path=tmp_path / 'ref.h5ad')
    assert overlapped.protocol['template_reference_overlap_count'] == 60
    assert 'template_reference_overlap_warning' in overlapped.protocol
    obs = pd.DataFrame({'perturbation': ['KO'] * 60}, index=[f'r{i}' for i in range(60)])
    ad.AnnData(X=x.astype(np.float32), obs=obs, var=pd.DataFrame(index=GENES)).write_h5ad(tmp_path / 'ref2.h5ad')
    clean = certify_files(tmp_path / 'out.h5ad', tmp_path / 'ctrl.h5ad', ref_path=tmp_path / 'ref2.h5ad')
    assert clean.protocol['template_reference_overlap_count'] == 0
    assert 'template_reference_overlap_warning' not in clean.protocol
    assert overlapped.badge == clean.badge


def test_h5ad_sparse_cloud_background(tmp_path):
    from test_certify_and_h5ad import test_unclipped_sparse_cloud_mean_has_no_background_rectification
    test_unclipped_sparse_cloud_mean_has_no_background_rectification('h5ad', tmp_path)
