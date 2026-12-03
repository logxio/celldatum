import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from celldatum.cli import main


def test_cli_all_commands(tmp_path, capsys):
    x = np.arange(1, 25).reshape(6, 4)
    np.save(tmp_path/'control.npy', x)
    np.save(tmp_path/'prediction.npy', np.log1p(x/x.sum(1)[:, None]*1e4).mean(0))
    output = tmp_path/'result.npz'
    assert main(['realize', str(tmp_path/'control.npy'), str(tmp_path/'prediction.npy'), str(output)]) == 0
    with np.load(output) as z:
        np.testing.assert_array_equal(z['counts'], x)
    report = tmp_path/'report.json'
    assert main(['audit', str(tmp_path/'control.npy'), str(tmp_path/'control.npy'), str(report), '-n']) == 0
    assert json.loads(report.read_text())['status'] == 'PASS'
    for name, value in [('train', ['A']), ('test', ['B']), ('family', {'A': 'F', 'B': 'F'})]:
        (tmp_path/f'{name}.json').write_text(json.dumps(value))
    assert main(['check-overlap']+[str(tmp_path/f'{name}.json') for name in ['train','test','family']]) == 1


def test_module_entrypoint_and_no_framework_imports():
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root/'src'), os.environ.get('PYTHONPATH', '')]))
    run = subprocess.run([sys.executable, '-m', 'celldatum', '-h'], env=env, capture_output=True, text=True)
    assert run.returncode == 0 and 'check-overlap' in run.stdout
    code = 'import celldatum,sys; assert "torch" not in sys.modules; assert "jax" not in sys.modules; assert "anndata" not in sys.modules'
    run = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_import_has_zero_blas_environment_side_effects():
    root = Path(__file__).resolve().parents[1]
    base = {k: v for k, v in os.environ.items() if k not in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}
    code = 'import celldatum,os; print(os.environ.get("OPENBLAS_NUM_THREADS"), os.environ.get("OMP_NUM_THREADS"), os.environ.get("MKL_NUM_THREADS"))'
    env = dict(base, PYTHONPATH=os.pathsep.join([str(root/'src'), os.environ.get('PYTHONPATH', '')]), OPENBLAS_NUM_THREADS='3', OMP_NUM_THREADS='5')
    run = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == ['3', '5', 'None']

    run = subprocess.run([sys.executable, '-c', code], env=dict(base, PYTHONPATH=os.pathsep.join([str(root/'src'), os.environ.get('PYTHONPATH', '')])), capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == ['None', 'None', 'None']


import pytest

@pytest.mark.parametrize('flag', ['--layer', '--ctrl-layer', '--pred-layer'])
def test_realize_rejects_layers_for_array_inputs(tmp_path, flag):
    with pytest.raises(SystemExit) as e:
        main(['realize', 'ctrl.npy', 'pred.npy', str(tmp_path/'out.npz'), flag, 'counts'])
    assert e.value.code == 2


def test_realize_rejects_conflicting_control_layers(tmp_path):
    with pytest.raises(SystemExit) as e:
        main(['realize', 'ctrl.h5ad', 'pred.h5ad', str(tmp_path/'out.h5ad'),
              '--layer', 'one', '--ctrl-layer', 'two'])
    assert e.value.code == 2


import importlib.util
if importlib.util.find_spec('anndata') is not None:
    def test_cli_independent_layers_fail_then_pass(tmp_path, capsys):
        from test_certify_and_h5ad import layer_archives
        import anndata as ad
        x, cp, pp = layer_archives(tmp_path)
        assert main(['certify', str(pp), '--ctrl', str(cp), '--ctrl-layer', 'counts']) == 1
        assert 'FAIL (Non-Integer Matrix)' in capsys.readouterr().out
        p = ad.read_h5ad(pp); p.layers['model'] = p.X.copy(); p.X[:] = 0; p.write_h5ad(pp)
        op = tmp_path/'out.h5ad'
        assert main(['realize', str(cp), str(pp), str(op), '--ctrl-layer', 'counts',
                     '--pred-layer', 'model']) == 0
        np.testing.assert_array_equal(ad.read_h5ad(op).X.toarray(), x)
        assert main(['certify', str(op), '--ctrl', str(cp), '--ctrl-layer', 'counts']) == 0
        assert 'PASS' in capsys.readouterr().out
