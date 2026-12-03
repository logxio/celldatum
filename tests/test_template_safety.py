"""Deterministic result-level regressions for the S54 concurrency findings."""
import importlib
import os
from pathlib import Path
import subprocess
import sys
import threading
import numpy as np
import pytest
from celldatum import clear_template_cache, realize_counts, realize_anndata
from celldatum._core.nb import NBDCDOT, expected_counts


@pytest.mark.parametrize('interloper', ['plain', 'other_template', 'other_normalization', 'other_cloud'])
def test_two_event_concurrency_is_elementwise_serial(monkeypatch, interloper):
    x = np.random.default_rng(23).poisson(4, (40, 12))
    target = np.arange(1., 13.)
    cloud = np.random.default_rng(25).uniform(1, 5, x.shape)
    a_kwargs = dict(target_cpm=target, reference_cloud=cloud)
    plain = realize_counts(x, target_cpm=target).counts
    expected_a = realize_counts(x, **a_kwargs).counts
    assert np.count_nonzero(plain != expected_a) == 382
    b_x = x
    b_kwargs = dict(target_cpm=target)
    if interloper == 'other_template':
        b_x = np.random.default_rng(51).poisson(6, (31, 7))
        b_kwargs = dict(target_cpm=np.arange(1., 8.))
    if interloper == 'other_normalization':
        b_kwargs = dict(target_log_mean=np.log1p(x / x.sum(1)[:, None] * 100).mean(0) * .98,
                        normalization=100)
    if interloper == 'other_cloud':
        b_kwargs['reference_cloud'] = cloud[::-1].copy()
    expected_b = realize_counts(b_x, **b_kwargs).counts
    ready, resume = threading.Event(), threading.Event()
    original = NBDCDOT.emit
    out = {}
    def paused(self, *args, **kwargs):
        if threading.current_thread().name == 'template-A':
            ready.set()
            if not resume.wait(10):
                raise RuntimeError('second event timeout')
        return original(self, *args, **kwargs)
    def worker():
        try:
            out['a'] = realize_counts(x, **a_kwargs).counts
        except BaseException as exc:
            out['error'] = exc
    monkeypatch.setattr(NBDCDOT, 'emit', paused)
    thread = threading.Thread(target=worker, name='template-A')
    thread.start()
    try:
        assert ready.wait(10)
        actual_b = realize_counts(b_x, **b_kwargs).counts
    finally:
        resume.set()
        thread.join(10)
    assert not thread.is_alive()
    assert 'error' not in out, out.get('error')
    np.testing.assert_array_equal(actual_b, expected_b)
    np.testing.assert_array_equal(out['a'], expected_a)
    assert np.count_nonzero(out['a'] != expected_a) == 0


def test_immutable_template_bounded_lru_clear_and_reuse(monkeypatch):
    module = importlib.import_module('celldatum.realize')
    clear_template_cache()
    x = np.random.default_rng(23).poisson(4, (40, 12))
    calls = []
    original = NBDCDOT.__init__
    def fitted(self, *args, **kwargs):
        calls.append(1)
        original(self, *args, **kwargs)
    monkeypatch.setattr(NBDCDOT, '__init__', fitted)
    expected = realize_counts(x, target_cpm=np.arange(1., 13.)).counts
    model = module._TEMPLATE['model']
    for scale in range(1, 31):
        np.testing.assert_array_equal(realize_counts(x, target_cpm=np.arange(1., 13.),
                                                     normalization=scale).counts, expected)
    assert len(calls) == 1
    cache = module._TEMPLATE['normalizations']
    assert len(cache) == 8 and list(cache) == list(map(float, range(23, 31)))
    realize_counts(x, target_cpm=np.arange(1., 13.), normalization=23)
    assert list(cache)[-1] == 23.
    with pytest.raises(AttributeError, match='immutable'):
        model.u = model.u.copy()
    with pytest.raises(ValueError):
        model.u[0, 0] = .5
    clear_template_cache()
    assert module._TEMPLATE == {}
    np.testing.assert_array_equal(model.emit(np.array([x.sum()] + [0] * 11)).sum(1), x.sum(1))


def test_large_counts_float_likelihood_exact_integer_margins():
    x = np.full((2, 3), 10**10, np.int64)
    model = NBDCDOT(x)
    np.testing.assert_array_equal(expected_counts(model.rows, model.cols), x.astype(float))
    target = np.array([3 * 10**10, 2 * 10**10, 10**10], np.int64)
    result = realize_counts(x, column_totals=target)
    assert np.isfinite(result.counts).all() and np.all(result.counts >= 0)
    np.testing.assert_array_equal(result.counts.sum(0), target)
    np.testing.assert_array_equal(result.counts.sum(1), x.sum(1))


def test_conservation_check_survives_python_optimized():
    source = Path(__file__).resolve().parents[1] / 'src'
    code = '''
import numpy as np
import celldatum._core.nb as nb
x = np.arange(1, 25).reshape(6, 4)
model = nb.NBDCDOT(x)
def corrupt(y, *args):
    y[0, 0] += 1
    return y, 0
nb.balance_nb = corrupt
try:
    model.emit(np.array([100, 80, 70, 50]))
except ArithmeticError:
    print('PASS: optimized conservation')
else:
    raise SystemExit('Conservation not checked under -O')
'''
    run = subprocess.run([sys.executable, '-O', '-c', code],
                         env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(source), os.environ.get('PYTHONPATH', '')])),
                         capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stdout + run.stderr
    assert 'PASS: optimized conservation' in run.stdout


@pytest.mark.parametrize('bad', [True, False, '10000', float('nan'), float('inf'), 0, -1])
def test_realize_normalization_rejects_non_real_or_nonpositive(bad):
    with pytest.raises(ValueError, match='normalization'):
        realize_counts(np.ones((4, 3), int), target_cpm=np.ones(3), normalization=bad)


def test_real_anndata_counts_layer_and_selected_output_layer():
    ad = pytest.importorskip('anndata')
    x = np.arange(1, 25).reshape(6, 4)
    obj = ad.AnnData(X=x, layers={'counts': x.copy(), 'untouched': x.copy()})
    out = realize_anndata(obj, target_cpm=[4, 3, 2, 1], count_layer='realized')
    assert not np.array_equal(out.X, x)
    np.testing.assert_array_equal(out.X, out.layers['counts'])
    np.testing.assert_array_equal(out.X, out.layers['realized'])
    np.testing.assert_array_equal(out.layers['untouched'], x)
    np.testing.assert_array_equal(obj.layers['counts'], x)


def test_nb_emit_rejects_wrapping_integer_column_sum():
    x = np.full((2, 3), 3, np.int64)
    total = int(x.sum())
    wrapped = np.array([2**63-1, 2**63-1, total+2], np.int64)
    assert wrapped.sum() == total
    with pytest.raises(ValueError, match='Integer columns'):
        NBDCDOT(x).emit(wrapped)
