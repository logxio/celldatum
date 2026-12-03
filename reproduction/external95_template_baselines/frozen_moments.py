"""NB model based inverse of expected log expression with explicit units."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def calibrate_log1p_marginals(y, control_log, control_cpm, alpha,
                            depths=None, normalization=1.0):
    """Map log means to control-calibrated arithmetic intensities.

    Inputs broadcast gene-wise. With frozen control depths the output is CPM;
    otherwise it is a count mean. Control intensities and log means must use
    that same convention. Exact control predictions return exact control mass.
    An unexpressed control gene uses the NB inverse directly, whose derivative
    at zero is the reciprocal NB log-moment slope. No pseudocount is inserted.
    This function does not change the default transport entry point.
    """
    y, baseline, mass, dispersion = np.broadcast_arrays(
        *[np.asarray(v, dtype=float) for v in (y, control_log, control_cpm, alpha)])
    if any(not np.isfinite(v).all() or np.any(v < 0)
           for v in (y, baseline, mass, dispersion)):
        raise ValueError('Expected finite nonnegative gene parameters')
    if np.any((baseline == 0) != (mass == 0)):
        raise ValueError('Control log and arithmetic zero support must agree')
    # Validate the observation model even for an all-identity request.
    invert_log_mean(0., 0., depths, normalization)
    result = mass.copy()
    for index in np.ndindex(y.shape):
        if y[index] == baseline[index]:
            continue
        numerator = invert_log_mean(y[index], dispersion[index], depths, normalization)
        if mass[index] == 0:
            result[index] = numerator
        else:
            denominator = invert_log_mean(baseline[index], dispersion[index], depths, normalization)
            result[index] = mass[index] * (numerator / denominator)
    if not np.isfinite(result).all():
        raise ArithmeticError('Calibrated intensity exceeds numeric range')
    return result


def expected_log1p_nb(mu, alpha, scale=1.0):
    """Integrate the NB probability generating function, including Poisson.

    Uses log(1+s*x) = integral exp(-t)*(1-exp(-s*x*t))/t dt.
    mu and scale may describe a frozen control depth mixture.
    """
    mu, scale = np.broadcast_arrays(np.asarray(mu, float), np.asarray(scale, float))
    if not np.isfinite(mu).all() or np.any(mu < 0) or not np.isfinite(scale).all() or np.any(scale <= 0) or not np.isfinite(alpha) or alpha < 0:
        raise ValueError('Invalid mean, scale or dispersion')
    def integrand(t):
        v = -np.expm1(-scale*t)
        log_pgf = -mu*v if alpha == 0 else -np.log1p(alpha*mu*v)/alpha
        return float(np.mean(-np.expm1(log_pgf))) * np.exp(-t) / t
    value, error = quad(integrand, 0, np.inf, epsabs=1e-9, epsrel=1e-9, limit=200)
    if error > 1e-7*max(1, abs(value)):
        raise ArithmeticError('NB log moment integration tolerance exceeded')
    return value


def invert_log_mean(y, alpha, depths=None, normalization=1.0):
    """Return arithmetic intensity under a specified NB observation model.

    With depths, output is CPM, and y is mean log1p(normalization*X/depth).
    Without depths, output is the NB count mean and normalization is count scale.
    Estimated dispersion gives a model based estimate, not general unbiasedness.
    Negative upstream predictions require an explicit upstream model decision.
    """
    if not np.isfinite(y) or y < 0 or not np.isfinite(normalization) or normalization <= 0:
        raise ValueError('Expected finite nonnegative log mean and positive normalization')
    if depths is None:
        factor, scale = 1.0, normalization
    else:
        depths = np.asarray(depths, float)
        if depths.ndim != 1 or not depths.size or not np.isfinite(depths).all() or np.any(depths <= 0):
            raise ValueError('Expected positive frozen control depths')
        factor, scale = depths/1e6, normalization/depths
    def moment(q):
        return expected_log1p_nb(q*factor, alpha, scale)
    if y == 0:
        moment(0)
        return 0.0
    upper = max(1., float(np.expm1(y)/np.mean(factor*scale)))
    if not np.isfinite(upper):
        raise ValueError('Log mean exceeds numeric range')
    for _ in range(100):
        if moment(upper) >= y:
            return float(brentq(lambda q: moment(q)-y, 0, upper, xtol=1e-9, rtol=1e-10))
        upper *= 2
    raise ArithmeticError('NB inverse could not bracket the requested moment')
