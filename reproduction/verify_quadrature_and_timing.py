#!/usr/bin/env python3
"""Independent NB log-moment accuracy and CPU timing audit; NumPy/SciPy only.

The direct 144-node rule is evaluated explicitly, so an adaptive fallback cannot
make this comparison tautological. Depth mixtures are evaluated at every cell
in the adaptive reference; the reduced depth quadrature is checked separately.
All inputs are generated with a fixed seed. Timings describe this CPU run.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['POLARS_MAX_THREADS'] = '2'
import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
import scipy
from scipy.integrate import quad
import celldatum
from celldatum._core import moments as M
from celldatum._core.nb import NBDCDOT, estimate_alpha
from celldatum.realize import realize_counts, _TEMPLATE, _template_model


def adaptive_reference(mu, alpha, scales):
    means, scales = np.broadcast_arrays(np.asarray(mu, float), np.asarray(scales, float))
    def integrand(t):
        v = -np.expm1(-scales * t)
        z = -means * v if alpha == 0 else -np.log1p(alpha * means * v) / alpha
        return float(np.mean(-np.expm1(z))) * np.exp(-t) / t
    return sum(quad(integrand, a, b, epsabs=2e-16, epsrel=5e-14, limit=300)[0]
               for a, b in zip(M._EDGES[:-1], M._EDGES[1:]))


def direct_rule(mu, alpha, scales):
    means, scales = np.broadcast_arrays(np.asarray(mu, float), np.asarray(scales, float))
    v, w = M._quadrature(np.ascontiguousarray(scales).tobytes(), scales.shape)
    z = means.reshape(-1, 1) * v
    z = -z if alpha == 0 else -np.log1p(alpha * z) / alpha
    return float(np.sum((-np.expm1(z)) @ w))


def check_quadrature():
    assert len(M._T) == 144 and len(M._EDGES) - 1 == 9
    alphas = (0., .01, .1, .5, 1., 10., 100.)
    means = (1e-6, 1e-4, .01, .1, 1., 12.)
    depths = np.geomspace(100., 400000., 800)
    # q is the arithmetic mean count at the deepest cell; each shallower
    # cell scales with its measured depth. Normalization is 10,000 counts.
    rows = []
    for alpha in alphas:
        for mu in means:
            for label, m, scales in (
                ('unit_count', mu, 1.),
                ('depth_mixture_4000_fold', mu * depths / depths.max(), 1e4 / depths)):
                fast = direct_rule(m, alpha, scales)
                production = M.expected_log1p_nb(m, alpha, scales)
                reference = adaptive_reference(m, alpha, scales)
                residual = abs(fast - reference) / abs(reference)
                production_residual = abs(production - reference) / abs(reference)
                steep_limit = 500.0 if label == 'unit_count' else 1e4
                steep = float(np.max(np.asarray(m, float) * np.asarray(scales, float))) * max(1.0, alpha)
                guarded = bool(steep > steep_limit or float(np.max(scales)) > 1e4)
                rows.append(dict(regime=label, alpha=alpha, mu=mu, fast=fast,
                                 production=production, reference=reference,
                                 relative_residual=residual,
                                 production_relative_residual=production_residual,
                                 steep_boundary_guarded=guarded))
    direct_within_guard = max(r['relative_residual'] for r in rows if not r['steep_boundary_guarded'])
    depth_mix_max = max(r['relative_residual'] for r in rows if r['regime'] == 'depth_mixture_4000_fold')
    unguarded_max = max(r['relative_residual'] for r in rows)
    production_max = max(r['production_relative_residual'] for r in rows)
    print(f'144-node direct quadrature: 42 parameter pairs, 84 checks; '
          f'in-guard max = {direct_within_guard:.17g} (4000-fold depth mixture max = {depth_mix_max:.17g}); '
          f'unguarded steep-boundary max = {unguarded_max:.17g}; '
          f'production expected_log1p_nb max = {production_max:.17g}', flush=True)
    assert direct_within_guard <= 1e-11, max((r for r in rows if not r['steep_boundary_guarded']), key=lambda r: r['relative_residual'])
    assert depth_mix_max <= 1e-11
    assert production_max <= 1e-11, max(rows, key=lambda r: r['production_relative_residual'])
    assert unguarded_max <= 1e-10
    return dict(nodes=144, parameter_pairs=42, comparisons=len(rows),
                alpha_grid=list(alphas), mu_grid=list(means), depth_min=float(depths.min()),
                depth_max=float(depths.max()), depth_span=float(depths.max()/depths.min()),
                max_relative_residual=production_max,
                direct_in_guard_max_relative_residual=direct_within_guard,
                depth_mixture_max_relative_residual=depth_mix_max,
                direct_unguarded_max_relative_residual=unguarded_max,
                comparisons_detail=rows)


def check_original_42():
    # Reproduce the archived 42 inverse/forward checks, including the documented
    # steep-boundary adaptive guard. The integration reference is independent.
    rows=[]
    for alpha in (0.,1e-4,.01,.1,1.,10.,100.):
        for target in (1e-6,.01,.3,2.,6.,12.):
            q=M.invert_log_mean(target,alpha)
            low=-max(45.,np.log(max(q*max(alpha,1.),1.))+40.)
            def integrand(z):
                t=np.exp(z);v=-np.expm1(-t)
                pgf=-q*v if alpha==0 else -np.log1p(alpha*q*v)/alpha
                return -np.expm1(pgf)*np.exp(-t)
            ref=quad(integrand,low,np.log(50.),epsabs=1e-15,epsrel=2e-12,limit=500)[0]
            got=M.expected_log1p_nb(q,alpha)
            residual=max(abs(got-ref),abs(target-ref))/ref
            rows.append(dict(alpha=alpha,target_log_mean=target,arithmetic_mean=q,
                             relative_residual=residual,
                             adaptive_guard=bool(q*max(1.,alpha)>500.)))
    maximum=max(r['relative_residual'] for r in rows)
    print(f'Original 42 inverse/forward regimes: maximum relative residual = {maximum:.17g}',flush=True)
    assert maximum<=1e-11
    return dict(parameter_pairs=42,max_relative_residual=maximum,comparisons_detail=rows)


def check_timings():
    rng = np.random.default_rng(3)
    cells, genes = 800, 2000
    cell_scale = rng.lognormal(0., .35, cells)
    gene_scale = rng.lognormal(.5, .65, genes)
    counts = rng.poisson(cell_scale[:, None] * gene_scale[None, :]).astype(np.int64)
    depths = counts.sum(1)
    control = np.log1p(1e4 * counts / depths[:, None]).mean(0)
    mass = counts.sum(0) / counts.sum() * 1e6
    target = np.maximum(0., control + .025 * np.sin(np.arange(genes)))
    _TEMPLATE.clear()
    t0 = time.perf_counter(); model = _template_model(counts, None); init = time.perf_counter()-t0
    # Populate the reusable control denominators once using the public entry point.
    warm = realize_counts(counts, target)
    cache = _TEMPLATE['normalizations'][1e4]
    assert cache[3] is not None
    t0 = time.perf_counter()
    calibrated = M.calibrate_log1p_marginals(target, control, mass, model.alpha, depths, 1e4,
                                           control_denominators=cache[3])
    inverse = time.perf_counter()-t0
    t0 = time.perf_counter(); out = realize_counts(counts, target); end_to_end = time.perf_counter()-t0
    assert np.isfinite(calibrated).all() and out.row_depth_max_err == out.col_sum_max_err == 0
    np.testing.assert_array_equal(out.counts, warm.counts)
    print(f'CPU 800 cells x 2000 genes: template initialization {init:.6f} s; warm inverse {inverse:.6f} s; warm end-to-end {end_to_end:.6f} s', flush=True)
    return dict(cells=cells, genes=genes, seed=3, template_initialization_seconds=init,
                warm_inverse_seconds=inverse, warm_end_to_end_seconds=end_to_end,
                row_depth_max_err=out.row_depth_max_err, col_sum_max_err=out.col_sum_max_err,
                timing_scope='wall clock; initialized template and cached control denominators for warm measurements')


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--json', type=Path); a = p.parse_args()
    result = dict(python=platform.python_version(), platform=platform.platform(), machine=platform.machine(),
                  numpy=np.__version__, scipy=scipy.__version__, celldatum=celldatum.__version__,
                  quadrature=check_quadrature(), original_42=check_original_42(), timing=check_timings())
    if a.json:
        a.json.write_text(json.dumps(result, indent=2)+'\n')
    print('PASS: quadrature and timing audit', flush=True)


if __name__ == '__main__':
    main()
