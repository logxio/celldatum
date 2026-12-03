"""Control-fitted NB quantile transport with exact integer margins.

Conditional NB quantiles are a proposal, not an exact NB law after conditioning
on both margins. No test expression, DE statistic, or random seed enters fit.
"""
import heapq
import math
import numpy as np
from scipy.stats import nbinom, poisson


def counts(x):
    x = np.asarray(x)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all() or np.any(x < 0) or np.any(x != np.floor(x)):
        raise ValueError('Expected finite nonnegative integer counts')
    if x.max() * float(x.size) > 2**52:
        raise ValueError('Exact arithmetic budget exceeded')
    return x.astype(np.int64)


def expected_counts(rows, columns):
    """Float likelihood moments, with exact margins retained as int64 elsewhere."""
    mu = np.asarray(rows, dtype=np.float64)[:, None] * np.asarray(columns, dtype=np.float64)[None, :] / np.sum(rows)
    if not np.isfinite(mu).all() or np.any(mu < 0):
        raise ValueError('Expected counts must be finite and nonnegative')
    return mu


def hamilton(w, total):
    w = np.asarray(w, float)
    if np.any(w < 0) or not np.isfinite(w).all() or int(total) != total or total < 0:
        raise ValueError('Invalid mass')
    if total == 0:
        return np.zeros(w.shape, np.int64)
    if w.sum() == 0:
        raise ValueError('Positive mass requires support')
    q = w / w.sum() * int(total)
    y = np.floor(q).astype(np.int64)
    left = int(total) - int(y.sum())
    y[np.argsort(-(q-y), kind='stable')[:left]] += 1
    return y


def estimate_alpha(x):
    """Depth-adjusted factorial moments and data-size-determined local smoothing."""
    x = counts(x)
    r = x.sum(1).astype(float)
    R = r.sum()
    if R <= 0:
        raise ValueError('Positive total depth required')
    mu = r[:, None] * x.sum(0)[None, :] / R
    den = np.square(mu).sum(0)
    raw = np.maximum(np.divide(((x-mu)**2-x).sum(0), den,
                              out=np.zeros(x.shape[1]), where=den>0), 0)
    expressed = np.flatnonzero(x.sum(0)>0)
    order = expressed[np.argsort(x[:, expressed].mean(0), kind='stable')]
    width = max(1, int(np.ceil(np.sqrt(len(order)))))
    smooth = np.zeros_like(raw)
    for j, g in enumerate(order):
        ix = order[max(0,j-width//2):min(len(order),j+width//2+1)]
        smooth[g] = np.median(raw[ix])
    # No labels are available for all-zero genes; use the low-expression curve.
    smooth[x.sum(0)==0] = np.median(raw[order[:width]]) if len(order) else 0
    return smooth


def cdf(x, mu, alpha):
    a = np.broadcast_to(alpha, mu.shape)
    out = np.empty_like(mu)
    nb = a > 1e-10
    out[nb] = nbinom.cdf(x[nb], 1/a[nb], 1/(1+a[nb]*mu[nb]))
    out[~nb] = poisson.cdf(x[~nb], mu[~nb])
    return out


def quantiles(u, mu, alpha):
    a = np.broadcast_to(alpha, mu.shape)
    out = np.zeros_like(mu)
    active = mu>0
    nb = active & (a>1e-10)
    pois = active & ~nb
    out[nb] = nbinom.ppf(u[nb], 1/a[nb], 1/(1+a[nb]*mu[nb]))
    out[pois] = poisson.ppf(u[pois], mu[pois])
    if not np.isfinite(out).all():
        raise FloatingPointError('Nonfinite NB quantile')
    return out


def column_project(q, columns, mu):
    return np.column_stack([hamilton(q[:,g] if q[:,g].sum() else mu[:,g], int(c))
                            for g,c in enumerate(columns)])



class NBDCDOT:
    def __init__(self, ntc_counts, reservoir_mask=None):
        self.x=counts(ntc_counts)
        self.rows=self.x.sum(1)
        self.cols=self.x.sum(0)
        self.reservoir = np.zeros(self.x.shape[1], bool) if reservoir_mask is None else np.array(reservoir_mask, dtype=bool, copy=True)
        if self.reservoir.shape != self.cols.shape:
            raise ValueError('Invalid reservoir mask')
        if np.any(self.rows<=0):
            raise ValueError('Template needs positive cell depths')
        n,g=self.x.shape
        self.alpha=estimate_alpha(self.x)
        mu=expected_counts(self.rows, self.cols)
        norm=self.x/ self.rows[:,None]
        # Gene-specific coexpression neighbourhood, learned only from NTC cells.
        centered=norm-norm.mean(0)
        sd=np.linalg.norm(centered,axis=0)
        standardized=centered/np.maximum(sd,1e-15)
        neighbourhood=max(1,int(np.sqrt(g)))
        block_size=64
        u=np.empty((n,g))
        idx=np.arange(n)
        for k in range(g):
            if k % block_size == 0:
                correlations=standardized[:,k:k+block_size].T@standardized
            cor=correlations[k % block_size].copy()
            cor[k]=0
            magnitude=np.abs(cor)
            threshold=np.partition(magnitude,g-neighbourhood)[g-neighbourhood]
            strict=np.flatnonzero(magnitude>threshold)
            tied=np.flatnonzero(magnitude==threshold)[:neighbourhood-len(strict)]
            neighbours=np.r_[strict,tied]
            neighbours=neighbours[np.lexsort((neighbours,-magnitude[neighbours]))]
            score=standardized[:,neighbours]@cor[neighbours]
            # Conditional distributional transform: every observed integer is
            # mapped into its own NB CDF atom. Exact null follows mathematically.
            order=np.lexsort((idx,self.rows,score,norm[:,k]))
            within=np.empty(n)
            for value in np.unique(self.x[:,k]):
                tied=order[self.x[order,k]==value]
                within[tied]=(np.arange(len(tied))+.5)/len(tied)
            lo=cdf((self.x[:,k]-1)[:,None],mu[:,k,None],self.alpha[k])[...,0]
            hi=cdf(self.x[:,k,None],mu[:,k,None],self.alpha[k])[...,0]
            u[:,k]=lo+(hi-lo)*within
            zero=self.cols[k]==0
            if zero:
                u[:,k]=within
        self.u=np.clip(u,np.finfo(float).eps,1-np.finfo(float).eps)

        for value in (self.x, self.rows, self.cols, self.reservoir, self.alpha, self.u):
            value.flags.writeable = False
        self._fitted = True

    def __setattr__(self, name, value):
        if getattr(self, '_fitted', False):
            raise AttributeError('Fitted NB templates are immutable; pass u to emit')
        object.__setattr__(self, name, value)

    def emit(self, columns, return_diagnostics=False, *, u=None):
        u = self.u if u is None else np.asarray(u, dtype=float)
        if u.shape != self.u.shape or not np.isfinite(u).all() or np.any((u <= 0) | (u >= 1)):
            raise ValueError('u must be a finite open-unit PIT matrix on the template axes')
        c=np.asarray(columns)
        total = int(self.rows.sum())
        if (c.shape != self.cols.shape or not np.isfinite(c).all() or np.any(c < 0)
                or np.any(c != np.floor(c)) or np.any(c > total)
                or sum(int(value) for value in c) != total):
            raise ValueError('Integer columns must equal template total mass')
        c=c.astype(np.int64)
        if np.array_equal(c,self.cols):
            y=self.x.copy()
            moves=0
            distortion=0.
        else:
            mu=expected_counts(self.rows, c)
            q=quantiles(u,mu,self.alpha)
            variance=mu+self.alpha*mu**2
            y=column_project(q,c,mu)
            y,moves=balance_nb(y,self.rows,mu,self.alpha,self.reservoir)
            distortion=float(np.mean((y-q)**2/np.maximum(variance,1)))
        diag=dict(row_l1=int(abs(y.sum(1)-self.rows).sum()),col_l1=int(abs(y.sum(0)-c).sum()),
                  moved_umis=moves,weighted_projection_distortion=distortion,
                  null_identity=bool(np.array_equal(y,self.x)))
        if diag['row_l1'] != 0 or diag['col_l1'] != 0:
            raise ArithmeticError('NB transport failed exact row/column conservation')
        return (y,diag) if return_diagnostics else y


def nll_increment(k, mu, alpha):
    """Exact log P(k) / P(k+1), including the Poisson limit.

    NB negative log likelihood is discrete convex only for alpha <= 1.
    The transport uses these exact costs also outside that convex regime.
    """
    k, mu, alpha = np.broadcast_arrays(np.asarray(k, float), mu, alpha)
    out = np.full(k.shape, np.inf)
    ok = mu > 0
    out[ok] = (np.log(k[ok]+1) - np.log(mu[ok])
               + np.log1p(alpha[ok]*mu[ok]) - np.log1p(alpha[ok]*k[ok]))
    return out


def balance_nb(y, rows, mu, alpha, reservoir_mask):
    """Reservoir first, then exact NB incremental greedy pair transfers.

    Each step keeps the column sum. Each completed pair closes at least one
    row. Lexicographic ties provide deterministic output. Global optimality
    over alternative donor and receiver pairings is a separate problem.
    """
    y = counts(y)
    rows = np.asarray(rows, np.int64)
    if rows.shape != (len(y),) or np.any(rows < 0):
        raise ValueError('Invalid row margins')
    mu = np.asarray(mu, float)
    alpha = np.broadcast_to(np.asarray(alpha, float), y.shape)
    reservoir = np.asarray(reservoir_mask, bool)
    if mu.shape != y.shape or reservoir.shape != (y.shape[1],):
        raise ValueError('Invalid likelihood or reservoir shape')
    if np.any(mu < 0) or np.any(alpha < 0) or not np.isfinite(mu).all() or not np.isfinite(alpha).all():
        raise ValueError('Invalid NB parameters')
    d = rows - y.sum(1)
    if d.sum():
        raise ValueError('Incompatible margins')
    order = np.argsort(rows, kind='stable')
    donors = order[d[order] < 0]
    receivers = order[d[order] > 0]
    i = j = moves = 0
    from .margins import _capacity_share
    while i < len(donors) and j < len(receivers):
        a, b = donors[i], receivers[j]
        amount = int(min(-d[a], d[b]))
        gs = np.flatnonzero(reservoir)
        take = min(amount, int(y[a, gs].sum()))
        if take:
            transfer = _capacity_share(y[a, gs], take)
            y[a, gs] -= transfer
            y[b, gs] += transfer
        remaining = amount - take
        if remaining:
            gs = np.flatnonzero((~reservoir) & (y[a] > 0))
            costs = nll_increment(y[b, gs],mu[b, gs],alpha[b, gs]) - nll_increment(y[a, gs]-1,mu[a, gs],alpha[a, gs])
            heap = [(float(cost), int(g)) for cost,g in zip(costs,gs)]
            heapq.heapify(heap)
            for _ in range(remaining):
                cost, g = heapq.heappop(heap)
                if not np.isfinite(cost):
                    raise ValueError('Transfer requires positive NB support')
                y[a,g] -= 1
                y[b,g] += 1
                if y[a,g]:
                    ka, kb = int(y[a,g]-1), int(y[b,g])
                    aa, ab = float(alpha[a,g]), float(alpha[b,g])
                    ma, mb = float(mu[a,g]), float(mu[b,g])
                    cost = (math.log(kb+1)-math.log(mb)+math.log1p(ab*mb)-math.log1p(ab*kb)
                            -math.log(ka+1)+math.log(ma)-math.log1p(aa*ma)+math.log1p(aa*ka))
                    heapq.heappush(heap,(cost,g))
        d[a] += amount
        d[b] -= amount
        moves += amount
        i += d[a] == 0
        j += d[b] == 0
    if np.any(d):
        raise RuntimeError('NB row balancing failed')
    return y, moves
