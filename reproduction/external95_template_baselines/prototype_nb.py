"""Control-fitted NB quantile transport with exact integer margins.

Conditional NB quantiles are a proposal, not an exact NB law after conditioning
on both margins. No test expression, DE statistic, or random seed enters fit.
"""
import os
for _k, _v in dict(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', POLARS_MAX_THREADS='2').items():
    if os.environ.get(_k) != _v:
        raise RuntimeError('Set thread limits explicitly before Python startup')
import numpy as np
from scipy.stats import nbinom, poisson, rankdata


def counts(x):
    x = np.asarray(x)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all() or np.any(x < 0) or np.any(x != np.floor(x)):
        raise ValueError('Expected finite nonnegative integer counts')
    if x.max() * float(x.size) > 2**52:
        raise ValueError('Exact arithmetic budget exceeded')
    return x.astype(np.int64)


def hamilton(w, total):
    w = np.asarray(w, float)
    if np.any(w < 0) or not np.isfinite(w).all() or int(total) != total or total < 0:
        raise ValueError('Invalid mass')
    if total == 0: return np.zeros(w.shape, np.int64)
    if w.sum() == 0: raise ValueError('Positive mass requires support')
    q = w / w.sum() * int(total)
    y = np.floor(q).astype(np.int64)
    left = int(total) - int(y.sum())
    y[np.argsort(-(q-y), kind='stable')[:left]] += 1
    return y


def estimate_alpha(x):
    """Depth-adjusted factorial moments and data-size-determined local smoothing."""
    x = counts(x); r = x.sum(1).astype(float); R = r.sum()
    if R <= 0: raise ValueError('Positive total depth required')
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
    a = np.broadcast_to(alpha, mu.shape); out = np.empty_like(mu)
    nb = a > 1e-10
    out[nb] = nbinom.cdf(x[nb], 1/a[nb], 1/(1+a[nb]*mu[nb]))
    out[~nb] = poisson.cdf(x[~nb], mu[~nb])
    return out


def quantiles(u, mu, alpha):
    a = np.broadcast_to(alpha, mu.shape); out = np.zeros_like(mu)
    active = mu>0; nb = active & (a>1e-10); pois = active & ~nb
    out[nb] = nbinom.ppf(u[nb], 1/a[nb], 1/(1+a[nb]*mu[nb]))
    out[pois] = poisson.ppf(u[pois], mu[pois])
    if not np.isfinite(out).all(): raise FloatingPointError('Nonfinite NB quantile')
    return out


def column_project(q, columns, mu):
    return np.column_stack([hamilton(q[:,g] if q[:,g].sum() else mu[:,g], int(c))
                            for g,c in enumerate(columns)])


def balance(y, rows, proposal, variance):
    """Feasible pairwise convex-cost transfers; columns stay exact at every move.

    Solves each donor/receiver allocation by water filling. This is a greedy
    feasible projection, with no claim of globally optimal transport cost.
    """
    y = counts(y); rows = np.asarray(rows, np.int64)
    d = rows-y.sum(1)
    if d.sum(): raise ValueError('Incompatible margins')
    donors = np.flatnonzero(d<0); recvs = np.flatnonzero(d>0)
    i=j=0; moves=0
    variance=np.maximum(variance,1.)
    while i<len(donors) and j<len(recvs):
        a,b=donors[i],recvs[j]; amount=int(min(-d[a],d[b])); cap=y[a].copy()
        slope=1/variance[a]+1/variance[b]
        linear=(y[b]-proposal[b])/variance[b]-(y[a]-proposal[a])/variance[a]
        low=float(linear.min()); high=float((linear+slope*cap).max()+1)
        for _ in range(45):
            mid=(low+high)/2
            z=np.clip((mid-linear)/slope,0,cap)
            if z.sum()<amount: low=mid
            else: high=mid
        z=np.clip((low-linear)/slope,0,cap); t=np.floor(z).astype(np.int64)
        left=amount-int(t.sum()); eligible=np.flatnonzero(t<cap)
        costs=linear[eligible]+slope[eligible]*(t[eligible]+.5)
        t[eligible[np.argsort(costs,kind='stable')[:left]]] += 1
        if t.sum()!=amount: raise RuntimeError('Water filling failed')
        y[a]-=t; y[b]+=t; d[a]+=amount; d[b]-=amount; moves+=amount
        i+=d[a]==0; j+=d[b]==0
    if np.any(d): raise RuntimeError('Row balancing failed')
    return y,moves


class NBDCDOT:
    def __init__(self, ntc_counts):
        self.x=counts(ntc_counts); self.rows=self.x.sum(1); self.cols=self.x.sum(0)
        if np.any(self.rows<=0): raise ValueError('Template needs positive cell depths')
        n,g=self.x.shape; self.alpha=estimate_alpha(self.x)
        mu=self.rows[:,None]*self.cols[None,:]/self.rows.sum()
        norm=self.x/ self.rows[:,None]
        # Gene-specific coexpression neighbourhood, learned only from NTC cells.
        centered=norm-norm.mean(0); sd=np.linalg.norm(centered,axis=0)
        standardized=centered/np.maximum(sd,1e-15)
        u=np.empty((n,g)); idx=np.arange(n)
        for k in range(g):
            cor=standardized[:,k]@standardized
            cor[k]=0; neighbours=np.argsort(-abs(cor),kind='stable')[:max(1,int(np.sqrt(g))) ]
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
            if zero: u[:,k]=within
        self.u=np.clip(u,np.finfo(float).eps,1-np.finfo(float).eps)

    def emit(self, columns, return_diagnostics=False):
        c=np.asarray(columns)
        if c.shape!=self.cols.shape or np.any(c<0) or np.any(c!=np.floor(c)) or c.sum()!=self.rows.sum():
            raise ValueError('Integer columns must equal template total mass')
        c=c.astype(np.int64)
        if np.array_equal(c,self.cols):
            y=self.x.copy(); moves=0; distortion=0.
        else:
            mu=self.rows[:,None]*c[None,:]/self.rows.sum()
            q=quantiles(self.u,mu,self.alpha); variance=mu+self.alpha*mu**2
            y=column_project(q,c,mu); y,moves=balance(y,self.rows,q,variance)
            distortion=float(np.mean((y-q)**2/np.maximum(variance,1)))
        diag=dict(row_l1=int(abs(y.sum(1)-self.rows).sum()),col_l1=int(abs(y.sum(0)-c).sum()),
                  moved_umis=moves,weighted_projection_distortion=distortion,
                  null_identity=bool(np.array_equal(y,self.x)))
        assert diag['row_l1']==diag['col_l1']==0
        return (y,diag) if return_diagnostics else y
