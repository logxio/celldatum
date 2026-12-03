import os
for k,v in {'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}.items():
    os.environ[k]=v
import sys,json,time,hashlib,resource,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse,stats
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_info,threadpool_limits
threadpool_limits(1)
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PAPER=HERE.parent/'figure_inputs'
ENV=ROOT/'.venv_pydeseq2'
START=time.time()

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x

def save(name,x):
    p=HERE/name
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(clean(x),indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def receipt():
    import importlib.metadata as md,celldatum
    def version(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None
    return dict(seconds=time.time()-START,peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**30 if sys.platform=='darwin' else 2**20),
                executable=sys.executable,prefix=sys.prefix,base_prefix=sys.base_prefix,
                versions={k:version(k) for k in ['pydeseq2','anndata','celldatum','numpy','scipy','pandas']},
                celldatum_import=celldatum.__file__,threadpools=threadpool_info(),
                environment={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE']})

def logmat(x):return np.log1p(x/np.maximum(x.sum(1,keepdims=True),1)*1e4)

def quant(x):
    a=np.asarray(x,float);a=a[np.isfinite(a)]
    return dict(n=len(a),q05=np.quantile(a,.05),q25=np.quantile(a,.25),median=np.median(a),q75=np.quantile(a,.75),q95=np.quantile(a,.95),mean=np.mean(a)) if len(a) else dict(n=0)

def pb(x,rng,k=4):
    return np.stack([x[ix].sum(0,dtype=np.int64) for ix in np.array_split(rng.permutation(len(x)),k)])

def deseq(a,b,name):
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats
    counts=np.vstack([a,b]); assert np.all(counts>=0) and np.all(counts==np.floor(counts))
    idx=[f'c{i}' for i in range(len(a))]+[f't{i}' for i in range(len(b))]
    frame=pd.DataFrame(counts,index=idx,columns=[f'g{i}' for i in range(counts.shape[1])])
    meta=pd.DataFrame({'condition':['control']*len(a)+['treated']*len(b)},index=idx)
    t=time.time()
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter('always')
        dds=DeseqDataSet(counts=frame,metadata=meta,design='~condition',n_cpus=1,quiet=True,refit_cooks=True)
        dds.deseq2()
        ds=DeseqStats(dds,contrast=['condition','treated','control'],alpha=.05,n_cpus=1,quiet=True)
        ds.summary()
    res=ds.results_df.copy()
    for c in ['dispersions','genewise_dispersions','fitted_dispersions','MAP_dispersions']:
        if c in dds.var:res[c]=dds.var[c].to_numpy()
    res.to_csv(HERE/f'{name}_genes.csv.gz',index_label='gene_index')
    np.save(HERE/f'{name}_pseudobulk.npy',counts)
    q=res['padj'].to_numpy(float)
    alpha=res['dispersions'].to_numpy(float)
    genealpha=res['genewise_dispersions'].to_numpy(float)
    summary=dict(name=name,false_or_called_deg=int(np.sum(q<.05)),tested_genes=int(np.isfinite(q).sum()),genes=len(q),
                 alpha_MAP=quant(alpha),alpha_genewise=quant(genealpha),seconds=time.time()-t,
                 warnings=sorted(set(str(w.message) for w in ws)))
    print(name,summary['false_or_called_deg'],round(summary['seconds'],2),'sec',flush=True)
    return summary,q,alpha,genealpha

def random_routes(x,target,rng,calibrated_columns=None):
    from celldatum._core.nb import estimate_alpha
    rows=x.sum(1);alpha=estimate_alpha(x)
    rate=np.expm1(target);p=rate/rate.sum();mu=rows[:,None]*rate[None,:]/1e4
    a=np.maximum(alpha,1e-3)[None,:]
    out={'multinomial':np.stack([rng.multinomial(int(r),p) for r in rows]),
         'poisson':rng.poisson(mu),'nb':rng.poisson(rng.gamma(1/a,mu*a+1e-12))}
    if calibrated_columns is not None:
        p=calibrated_columns/calibrated_columns.sum();mu=rows[:,None]*p[None,:]
        out.update({'calibrated_multinomial':np.stack([rng.multinomial(int(r),p) for r in rows]),
                    'calibrated_poisson':rng.poisson(mu),'calibrated_nb':rng.poisson(rng.gamma(1/a,mu*a+1e-12))})
    return out

def h1():
    p=HERE/'h1_control_axis.npz'
    with np.load(p) as d:
        x=d['counts'].astype(np.int64); genes=d['genes']; ix=d['source_indices']
    return x,genes,dict(path=p.name,sha256=sha(p),selected_indices=ix,
                        rule='Frozen control-only 2000-gene axis supplied with this package')

def setscore(q,truth):
    p=np.asarray(q)<.05;t=np.asarray(truth)<.05
    tp=int(np.sum(p&t));fp=int(np.sum(p&~t));fn=int(np.sum(~p&t))
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,truth_deg=int(t.sum()))

def ratio(a,b):
    ok=np.isfinite(a)&np.isfinite(b)&(b>0)
    return dict(ratio_of_medians=float(np.median(a[ok])/np.median(b[ok])),paired_ratios=quant(a[ok]/b[ok]),
                fraction_below_half=float(np.mean(a[ok]/b[ok]<.5)),fraction_at_or_below_1e8=float(np.mean(a[ok]<=1.01e-8)))
