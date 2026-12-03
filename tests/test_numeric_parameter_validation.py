"""Public parameter boundaries must fail before statistics or file I/O."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from celldatum.certify import certify, certify_files
from celldatum.cli import main
from celldatum.h5ad import realize_h5ad


PARAMETERS = {
    'normalization': ('-s', [0, -1]),
    'fdr': ('--fdr', [0, -1, 1, 1.01]),
    'max_null_rate': ('--max-null-rate', [-1, 1.01]),
    'max_jensen': ('--max-jensen', [0, -1]),
    'min_dispersion': ('--min-dispersion', [-1]),
    'max_bridge_drift': ('--max-bridge-drift', [-1]),
}
COMMON_BAD = [np.nan, np.inf, -np.inf, True, False, np.bool_(True), '0.05', None, 1j]
BAD_CASES = [(name, value) for name, (_, extra) in PARAMETERS.items()
             for value in COMMON_BAD + extra]


@pytest.mark.parametrize('name,value', BAD_CASES)
@pytest.mark.parametrize('entry', ['array', 'files'])
def test_invalid_certification_parameters_raise_valueerror_before_io(name, value, entry):
    with pytest.raises(ValueError, match=rf'{name} must be a finite non-boolean real number'):
        if entry == 'array':
            # Deliberately unusable arrays prove validation precedes all statistics.
            certify(None, None, **{name: value})
        else:
            certify_files('missing_prediction.h5ad', 'missing_control.h5ad', **{name: value})


@pytest.mark.parametrize('value', COMMON_BAD + [0, -1])
def test_h5ad_realization_checks_normalization_before_io(tmp_path, value):
    output = tmp_path / 'must_not_exist.h5ad'
    with pytest.raises(ValueError, match='normalization must be a finite non-boolean real number'):
        realize_h5ad('missing_control.h5ad', 'missing_prediction.h5ad', output, normalization=value)
    assert not output.exists()


CLI_CASES = [(name, option, str(value)) for name, (option, extra) in PARAMETERS.items()
             for value in [float('nan'), float('inf'), float('-inf')] + extra]


@pytest.mark.parametrize('name,option,value', CLI_CASES)
def test_cli_numeric_boundaries_reject_before_reading_or_writing(tmp_path, capsys, name, option, value):
    output = tmp_path / 'must_not_exist.json'
    with pytest.raises(ValueError, match=rf'{name} must be a finite non-boolean real number'):
        main(['certify', 'missing_prediction.h5ad', '--ctrl', 'missing_control.h5ad',
              f'{option}={value}', '--json', str(output)])
    assert not output.exists()
    assert 'PASS' not in capsys.readouterr().out


@pytest.mark.parametrize('name,option', [(k, v[0]) for k, v in PARAMETERS.items()])
@pytest.mark.parametrize('value', ['True', 'False'])
def test_cli_boolean_tokens_are_not_numbers(name, option, value, capsys):
    with pytest.raises(SystemExit) as error:
        main(['certify', 'missing.npy', '--ctrl', 'missing.npy', f'{option}={value}'])
    assert error.value.code == 2
    assert 'invalid float value' in capsys.readouterr().err


@pytest.mark.parametrize('command', ['realize', 'audit'])
@pytest.mark.parametrize('value', ['nan', 'inf', '-inf', '0', '-1'])
def test_other_cli_normalization_passthrough_is_checked(command, value):
    with pytest.raises(ValueError, match='normalization'):
        main([command, 'missing.npy', 'missing.npy', 'output.npy', f'-s={value}'])


@pytest.mark.parametrize('kwargs', [
    dict(normalization=np.float64(1e4), fdr=np.float64(.05)),
    dict(max_null_rate=0, min_dispersion=0, max_bridge_drift=0),
    dict(max_null_rate=1),
    dict(fdr=np.nextafter(0., 1.)),
    dict(fdr=np.nextafter(1., 0.)),
    dict(max_jensen=np.nextafter(0., 1.)),
])
def test_valid_inclusive_and_open_boundaries_preserve_identity(kwargs):
    x = np.arange(1, 25).reshape(6, 4)
    report = certify(x, x, pred_labels=['control'] * len(x), **kwargs)
    assert report.passed
    assert report.gates['margin_error']['row_l1_total'] == 0
    assert report.gates['margin_error']['null_col_l1_total'] == 0
    assert report.gates['null_fp_burden']['null_discoveries'] == 0
    json.loads(report.to_json())


@pytest.mark.parametrize('option,value', [('-s', 'nan'), ('--fdr', 'nan'), ('--fdr', '-1')])
def test_process_entrypoint_cannot_print_pass_for_invalid_configuration(tmp_path, option, value):
    root = Path(__file__).resolve().parents[1]
    x = tmp_path / 'control.npy'
    np.save(x, np.arange(1, 25).reshape(6, 4))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root / 'src'), os.environ.get('PYTHONPATH', '')]))
    result = subprocess.run([sys.executable, '-m', 'celldatum', 'certify', str(x), '--ctrl', str(x),
                             f'{option}={value}'], capture_output=True, text=True, env=env)
    assert result.returncode != 0
    assert 'ValueError' in result.stderr
    assert 'PASS' not in result.stdout
