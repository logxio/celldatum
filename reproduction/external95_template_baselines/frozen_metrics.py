"""Frozen numerical scorer, extracted without experiment or dataset side effects."""
import numpy as np
from scipy import sparse
from scipy.stats import norm,rankdata,mannwhitneyu,false_discovery_control,wasserstein_distance
from scipy.spatial.distance import cdist,pdist
from prototype_nb import NBDCDOT,hamilton,quantiles,column_project,balance
from celldatum._core.api import dcdot_emit
def logc(x):return np.log1p(x/np.maximum(x.sum(1,keepdims=True),1)*1e6)

def de(x,ctrl):
    a,b=logc(x)[:,:-1],logc(ctrl)[:,:-1]
    p=mannwhitneyu(a,b,axis=0,alternative='two-sided',method='asymptotic').pvalue
    q=false_discovery_control(np.nan_to_num(p,nan=1.))
    effect=(x/np.maximum(x.sum(1,keepdims=True),1)).mean(0)[:-1]-(ctrl/np.maximum(ctrl.sum(1,keepdims=True),1)).mean(0)[:-1]
    return q<.05,np.sign(effect)

def corr(a,b):
    a=a-a.mean();b=b-b.mean(); den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den else None

def metrics(x,truth,ctrl,basis):
    a=logc(x)[:,:-1]; b=logc(truth)[:,:-1]
    u=a@basis;v=b@basis;ab=cdist(u,v);aa=cdist(u,u);bb=cdist(v,v)
    ed=2*ab.mean()-aa.mean()-bb.mean()
    scale=max(float(np.median(pdist(logc(ctrl)[:,:-1]@basis))),1e-8)
    mmd=[]
    for bw in [.5,1.,2.]:
        ka=np.exp(-aa**2/(2*(scale*bw)**2));kb=np.exp(-bb**2/(2*(scale*bw)**2));kc=np.exp(-ab**2/(2*(scale*bw)**2))
        mmd.append((ka.sum()-len(a))/(len(a)*(len(a)-1))+(kb.sum()-len(b))/(len(b)*(len(b)-1))-2*kc.mean())
    # U-statistic / leave-one-out unbiased squared distance of mean log expression.
    mse=float(np.mean((a.mean(0)-b.mean(0))**2-a.var(0,ddof=1)/len(a)-b.var(0,ddof=1)/len(b)))
    sa,da=de(x,ctrl);sb,db=de(truth,ctrl); union=(sa|sb).sum()
    control=logc(ctrl)[:,:-1].mean(0)
    return dict(energy_distance=float(ed),wasserstein=float(np.mean([wasserstein_distance(a[:,g],b[:,g]) for g in range(a.shape[1])])),mmd=float(np.mean(mmd)),mse_loo=mse,pearson_delta=corr(a.mean(0)-control,b.mean(0)-control),jaccard=float((sa&sb).sum()/union) if union else 1.,fidelity=float((sa&sb&(da==db)).sum()/max(sa.sum(),sb.sum(),1)))

class Operators:
    def __init__(self,x):
        self.x=x; self.model=NBDCDOT(x); self.r=x.sum(1);self.alpha=self.model.alpha
        z=np.column_stack([norm.ppf((rankdata(x[:,g]/self.r)-.5)/len(x)) for g in range(x.shape[1])])
        covariance=np.cov(z,rowvar=False); vals,vecs=np.linalg.eigh(covariance)
        self.factor=vecs*np.sqrt(np.maximum(vals,0))[None,:]
        mu=self.r[:,None]*x.sum(0)[None,:]/x.sum()
        from prototype_nb import cdf
        expected=cdf(np.zeros_like(x),mu,self.alpha).mean(0)
        self.dropout=np.clip(((x==0).mean(0)-expected)/np.maximum(1-expected,1e-12),0,.95)
    def emit(self,op,c,seed):
        rng=np.random.default_rng(seed);p=c/c.sum();mu=self.r[:,None]*p; n,g=mu.shape
        if op=='nb_dcdot':return self.model.emit(c)
        if op=='poisson':return rng.poisson(mu)
        if op=='multinomial':return np.array([rng.multinomial(int(r),p) for r in self.r])
        if op=='dirichlet_multinomial':
            rho=float(np.median((self.alpha*p/(1+self.alpha*p))[p>0])); concentration=1/max(rho,1e-8)-1
            result=[];active=p>0
            for r in self.r:
                prob=np.zeros(g);prob[active]=rng.dirichlet(np.maximum(p[active]*concentration,1e-10));result.append(rng.multinomial(int(r),prob))
            return np.array(result)
        if op in ['nb','zinb_style']:
            mean=mu if op=='nb' else mu/(1-self.dropout)
            lam=mean.copy();active=self.alpha>1e-10
            lam[:,active]=rng.gamma(1/self.alpha[active],mean[:,active]*self.alpha[active])
            y=rng.poisson(lam)
            if op=='zinb_style':y*=rng.random(y.shape)>self.dropout
            return y
        if op=='gaussian_copula_nb_style':
            zz=rng.normal(size=(n,g))@self.factor.T
            diag=np.sqrt(np.square(self.factor).sum(1));zz/=np.maximum(diag,1e-12)
            return quantiles(np.clip(norm.cdf(zz),1e-12,1-1e-12),mu,self.alpha).astype(np.int64)
        if op=='sinkhorn_integer':
            # Entropic row-cell to gene coupling, cost from control log intensity.
            cost=-np.log(self.x+.5); eps=max(float(np.std(cost)),1e-8)
            kernel=np.exp(-(cost-cost.min())/eps);v=np.ones(g)
            for _ in range(1000):
                u=self.r/np.maximum(kernel@v,1e-300);v=c/np.maximum(kernel.T@u,1e-300)
                if np.max(abs(u*(kernel@v)-self.r))<1e-7:break
            q=u[:,None]*kernel*v; y=column_project(q,c,mu)
            return balance(y,self.r,q,np.maximum(q,1))[0]
        if op=='dcdot_copula':return dcdot_emit(self.x,p,column_totals=c,polish=False)
        if op=='dcdot_rank':
            old=(self.x/self.r[:,None]*1e6);target=p*1e6;mean=old.mean(0)
            spread=np.sqrt(np.maximum(old.var(0)*(1+(target/np.maximum(mean,1e-9))**2),1e-12))
            z=np.sqrt(12*n*n/(2*n+1))*(norm.cdf((target-mean)/spread)-.5)
            return dcdot_emit(self.x,p,z,column_totals=c,polish=False)
        raise ValueError(op)

def compact(x,genes):
    y=np.asarray(x[:,genes].toarray() if sparse.issparse(x) else x[:,genes],np.int64)
    depth=np.asarray(x.sum(1)).ravel().astype(np.int64)
    return np.column_stack([y,depth-y.sum(1)])

def basis_for(ctrl):
    a=logc(ctrl)[:,:-1];a-=a.mean(0)
    return np.linalg.svd(a,full_matrices=False)[2][:20].T
