"""Explicit metric estimators for count operator experiments."""
import numpy as np
from scipy.spatial.distance import cdist,pdist
from scipy.special import logsumexp
from scipy.stats import mannwhitneyu


def sinkhorn_regularized(a,b):
    c=cdist(a,b,'sqeuclidean')
    epsilon=.05*float(c.std())
    if epsilon==0:return float(c.mean()),0.
    kernel=-c/epsilon;la=np.full(len(a),-np.log(len(a)));lb=np.full(len(b),-np.log(len(b)))
    u=np.zeros(len(a));v=np.zeros(len(b));error=np.inf
    for step in range(2000):
        u=la-logsumexp(kernel+v[None,:],axis=1)
        v=lb-logsumexp(kernel+u[:,None],axis=0)
        if step%10==0:
            log_t=kernel+u[:,None]+v[None,:]
            error=max(float(abs(np.exp(logsumexp(log_t,axis=1))-np.exp(la)).sum()),float(abs(np.exp(logsumexp(log_t,axis=0))-np.exp(lb)).sum()))
            if error<1e-3:break
    if error>=1e-3:return None,error
    t=np.exp(log_t)
    cost=float((t*c).sum()+epsilon*(t*(log_t-la[:,None]-lb[None,:])).sum())
    return cost,error


def extra_metrics(x,truth,ctrl,basis,logc,corr,skip_sinkhorn=False):
    a=logc(x)[:,:-1];b=logc(truth)[:,:-1];z=logc(ctrl)[:,:-1]
    aa=cdist(a,a);bb=cdist(b,b);ab=cdist(a,b)
    energy=float(2*ab.mean()-aa.mean()-bb.mean())
    u=a@basis;v=b@basis;ref=z@basis
    scale=max(float(np.median(pdist(ref))),1e-8)
    da=cdist(u,u,'sqeuclidean');db=cdist(v,v,'sqeuclidean');dc=cdist(u,v,'sqeuclidean')
    mmd=float(np.mean([np.exp(-da/(2*(scale*w)**2)).mean()+np.exp(-db/(2*(scale*w)**2)).mean()-2*np.exp(-dc/(2*(scale*w)**2)).mean() for w in [.5,1.,2.]]))
    p=mannwhitneyu(b,z,axis=0,method='asymptotic',alternative='two-sided').pvalue
    order=np.argsort(p,kind='stable');delta_a=a.mean(0)-z.mean(0);delta_b=b.mean(0)-z.mean(0)
    cost,error=(None,float("inf")) if skip_sinkhorn else sinkhorn_regularized(u,v)
    return dict(energy_hvg=energy,mmd_rbf_v=mmd,sinkhorn_regularized=cost,sinkhorn_marginal_error=error,sinkhorn_converged=bool(error<1e-3),pearson_top20=corr(delta_a[order[:20]],delta_b[order[:20]]),pearson_top100=corr(delta_a[order[:100]],delta_b[order[:100]]))
