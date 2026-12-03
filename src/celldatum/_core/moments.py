"""NB model based inverse of expected log expression with explicit units."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.linalg import eigh_tridiagonal
from functools import lru_cache
from .._validation import finite_real


def calibrate_log1p_marginals(y, control_log, control_cpm, alpha,
                            depths=None, normalization=1.0, control_denominators=None):
    """Map log means to control-calibrated arithmetic intensities.

    Inputs broadcast gene-wise. With frozen control depths the output is CPM;
    otherwise it is a count mean. Control intensities and log means must use
    that same convention. Exact control predictions return exact control mass.
    An unexpressed control gene uses the NB inverse directly, whose derivative
    at zero is the reciprocal NB log-moment slope. No pseudocount is inserted.
    This function does not change the default transport entry point.
    """
    finite_real('normalization', normalization, min_inclusive=False)
    for name, value in (('y', y), ('control_log', control_log),
                        ('control_cpm', control_cpm), ('alpha', alpha)):
        if np.isscalar(value):
            finite_real(name, value)
    y, baseline, mass, dispersion = np.broadcast_arrays(
        *[np.asarray(v, dtype=float) for v in (y, control_log, control_cpm, alpha)])
    if any(not np.isfinite(v).all() or np.any(v < 0)
           for v in (y, baseline, mass, dispersion)):
        raise ValueError('Expected finite nonnegative gene parameters')
    if np.any((baseline == 0) != (mass == 0)):
        raise ValueError('Control log and arithmetic zero support must agree')
    # Validate the observation model even for an all-identity request.
    invert_log_mean(0., 0., depths, normalization)
    observation = _prepare_observation(depths, normalization)
    if control_denominators is not None:
        control_denominators = np.broadcast_to(np.asarray(control_denominators, float), y.shape)
        if not np.isfinite(control_denominators).all() or np.any(control_denominators < 0):
            raise ValueError('Expected finite nonnegative control denominators')
    result = mass.copy()
    for index in np.ndindex(y.shape):
        if y[index] == baseline[index]:
            continue
        numerator = _invert_prepared(y[index], dispersion[index], observation)
        if mass[index] == 0:
            result[index] = numerator
        else:
            denominator = (_invert_prepared(baseline[index], dispersion[index], observation)
                           if control_denominators is None else control_denominators[index])
            result[index] = mass[index] * (numerator / denominator)
    if not np.isfinite(result).all():
        raise ArithmeticError('Calibrated intensity exceeds numeric range')
    return result


_EDGES = np.array([0.0, 1e-4, 1e-3, 1e-2, .1, .7, 3.0, 10.0, 22.0, 40.0])
_GX, _GW = np.polynomial.legendre.leggauss(16)
_T = ((_EDGES[1:] + _EDGES[:-1])[:, None] / 2
      + np.diff(_EDGES)[:, None] * _GX / 2).ravel()
_W = (np.diff(_EDGES)[:, None] * _GW / 2).ravel() * np.exp(-_T) / _T


@lru_cache(maxsize=4)
def _quadrature(scale_bytes, shape):
    scale = np.frombuffer(scale_bytes, dtype=np.float64).reshape(shape)
    return -np.expm1(-scale.reshape(-1, 1) * _T), _W / scale.size


def _quad_reference(mu, alpha, scale):
    """Adaptive integration for exceptionally steep observation models."""
    def integrand(t):
        v = -np.expm1(-scale * t)
        z = -mu * v if alpha == 0 else -np.log1p(alpha * mu * v) / alpha
        return float(np.mean(-np.expm1(z))) * np.exp(-t) / t
    # A logarithmic variable resolves boundary layers spanning many decades.
    steep = float(np.max(mu * scale)) * max(1.0, alpha)
    if steep > 1e4 or np.max(scale) > 1e4:
        lo = -max(40.0, np.log(max(steep, 1.0)) + 36.0)
        def log_integrand(z):
            t = np.exp(z)
            return integrand(t) * t
        edges = np.linspace(lo, np.log(40.0), max(2, int((np.log(40.0) - lo) / 4) + 1))
        return sum(quad(log_integrand, a, b, epsabs=2e-15, epsrel=2e-12, limit=100)[0]
                   for a, b in zip(edges, edges[1:]))
    return sum(quad(integrand, a, b, epsabs=2e-15, epsrel=2e-12, limit=200)[0]
               for a, b in zip(_EDGES, _EDGES[1:]))


def expected_log1p_nb(mu, alpha, scale=1.0):
    """NB log moment using cached composite Gauss-Legendre integration."""
    finite_real('alpha', alpha)
    if np.isscalar(mu):
        finite_real('mu', mu)
    if np.isscalar(scale):
        finite_real('scale', scale, min_inclusive=False)
    mu, scale = np.broadcast_arrays(np.asarray(mu, float), np.asarray(scale, float))
    if (not mu.size or not np.isfinite(mu).all() or np.any(mu < 0) or not np.isfinite(scale).all()
            or np.any(scale <= 0) or not np.isfinite(alpha) or alpha < 0):
        raise ValueError('Invalid mean, scale or dispersion')
    # Scalar count models need a stricter boundary-layer guard than depth mixtures.
    steep_limit = 500.0 if mu.size == 1 else 1e4
    if float(np.max(mu * scale)) * max(1.0, alpha) > steep_limit or np.max(scale) > 1e4:
        return _quad_reference(mu, alpha, scale)
    v, w = _quadrature(np.ascontiguousarray(scale).tobytes(), scale.shape)
    z = mu.reshape(-1, 1) * v
    z = -z if alpha == 0 else -np.log1p(alpha * z) / alpha
    return float(np.sum((-np.expm1(z)) @ w))


@lru_cache(maxsize=4)
def _depth_quadrature(depth_bytes, normalization):
    depths = np.frombuffer(depth_bytes, dtype=np.float64)
    factor, scale = depths / 1e6, normalization / depths
    v, w = _quadrature(np.ascontiguousarray(scale).tobytes(), scale.shape)
    # Partition outlying depths into ratio-four bands before Gaussian
    # quadrature. Each analytic band is resolved independently to roundoff.
    # This avoids losing the speedup when a few cells have very high depth.
    if len(depths) > 32:
        bands = np.floor(np.log(depths / depths.min()) / np.log(4.0)).astype(int)
        all_nodes, all_weights = [], []
        for label in np.unique(bands):
            group = depths[bands == label]
            if len(group) <= 16 or group.max() == group.min():
                points, weights = np.unique(group, return_counts=True)
                weights = weights / len(depths)
            else:
                center = (group.max() + group.min()) / 2
                radius = (group.max() - group.min()) / 2
                x = (group - center) / radius
                q = np.full(len(x), 1 / np.sqrt(len(x)))
                prev, beta, diag, off, basis = np.zeros_like(q), 0.0, [], [], []
                for i in range(16):
                    basis.append(q.copy())
                    z = x * q - beta * prev
                    a = float(q @ z)
                    z -= a * q
                    for old in basis:
                        z -= (old @ z) * old
                    diag.append(a)
                    next_beta = float(np.linalg.norm(z))
                    if next_beta < 1e-14 or i == 15:
                        break
                    off.append(next_beta)
                    prev, q, beta = q, z / next_beta, next_beta
                points, vectors = eigh_tridiagonal(np.array(diag), np.array(off))
                points = center + radius * points
                weights = vectors[0] ** 2 * len(group) / len(depths)
            all_nodes.extend(points)
            all_weights.extend(weights)
        reduced = np.array(all_nodes)
        weights = np.array(all_weights)
        bv = (reduced[:, None] / 1e6) * (-np.expm1(-normalization / reduced[:, None] * _T))
        return factor, scale, bv, weights[:, None] * _W
    return factor, scale, factor[:, None] * v, np.broadcast_to(w, v.shape)


def invert_log_mean(y, alpha, depths=None, normalization=1.0):
    """Invert an NB log moment with cached depths and safeguarded Newton steps."""
    finite_real('y', y)
    finite_real('alpha', alpha)
    finite_real('normalization', normalization, min_inclusive=False)
    return _invert_prepared(y, alpha, _prepare_observation(depths, normalization))


def _prepare_observation(depths, normalization):
    """Validate and prepare the frozen observation model once per gene block."""
    if depths is None:
        factor, scale = np.array([1.0]), np.array([normalization], dtype=np.float64)
        v, w = _quadrature(scale.tobytes(), scale.shape)
        b = v
        w = w[None, :]
    else:
        depths = np.asarray(depths, float)
        if depths.ndim != 1 or not depths.size or not np.isfinite(depths).all() or np.any(depths <= 0):
            raise ValueError('Expected positive frozen control depths')
        factor, scale, b, w = _depth_quadrature(np.ascontiguousarray(depths).tobytes(), float(normalization))
    steep_limit = 500.0 if factor.size == 1 else 1e4
    factor_scale = factor * scale
    max_factor_scale = float(np.max(factor_scale))
    max_scale = float(np.max(scale))
    return factor, scale, b, w, steep_limit, factor_scale, max_factor_scale, max_scale


def _invert_prepared(y, alpha, observation):
    """Invert a gene using an already validated frozen observation model."""
    if y == 0:
        return 0.0
    factor, scale, b, w, steep_limit, factor_scale, max_factor_scale, max_scale = observation
    alpha_factor = max(1.0, alpha)
    cached_q = cached_z = cached_value = None
    def moment(q):
        nonlocal cached_q, cached_z, cached_value
        if q * max_factor_scale * alpha_factor > steep_limit or max_scale > 1e4:
            cached_q = None
            return expected_log1p_nb(q * factor, alpha, scale)
        cached_z = -q * b if alpha == 0 else -np.log1p(alpha * q * b) / alpha
        cached_q = q
        cached_value = float(np.sum(-np.expm1(cached_z) * w))
        return cached_value
    upper = max(1.0, float(np.expm1(y) / np.mean(factor_scale)))
    if not np.isfinite(upper):
        raise ValueError('Log mean exceeds numeric range')
    for _ in range(512):
        if moment(upper) >= y:
            break
        upper *= 2
    else:
        raise ArithmeticError('NB inverse could not bracket the requested moment')
    if upper * max_factor_scale * alpha_factor > steep_limit or max_scale > 1e4:
        return float(brentq(lambda q: moment(q) - y, 0, upper, xtol=1e-12, rtol=2e-13))
    lower, q = 0.0, upper
    for _ in range(60):
        if q == cached_q:
            z, value = cached_z, cached_value
        else:
            z = -q * b if alpha == 0 else -np.log1p(alpha * q * b) / alpha
            value = float(np.sum((-np.expm1(z)) * w))
        if abs(value - y) <= max(2e-15, abs(y) * 2e-13):
            return float(q)
        den = 1.0 + alpha * q * b
        e = np.exp(z)
        derivative = float(np.sum((e * b / den) * w))
        if value > y:
            upper = q
        else:
            lower = q
        candidate = q - (value - y) / derivative if derivative > 0 else np.nan
        q = candidate if lower < candidate < upper else (lower + upper) / 2
    return float(brentq(lambda q: moment(q) - y, lower, upper, xtol=1e-12, rtol=2e-13))
