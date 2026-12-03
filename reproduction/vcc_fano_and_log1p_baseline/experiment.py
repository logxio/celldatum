"""Read-only empirical audit; writes confined to this new directory. No model training."""
import os
for k,v in dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',POLARS_MAX_THREADS='2',PYTHONDONTWRITEBYTECODE='1').items(): os.environ[k]=v
import sys
sys.dont_write_bytecode=True
import json,csv,time,hashlib,resource,gc,importlib.util
from pathlib import Path
O=Path(__file__).resolve().parent; R=O.parents[1]; P=Path(os.environ.get('CELLDATUM_FIGURE_INPUTS', R.parent/'Supplementary_Data_CellDatum_0.2.0/figure_inputs'))
BIODEC=P/'biological_decisions'; S21=P/'generator_benchmarks'
sys.path.insert(0,str(R/'reproduction')); sys.path.insert(0,str(BIODEC/'_deps'));sys.path.insert(0,str(R/'src' if (R/'src').is_dir() else R/'celldatum/src'))
import numpy as np,scipy,h5py
from scipy import sparse,stats
import run_bio_decision_validation as b
# These imported modules have definitions only; do not invoke helpers that write to old directories.
from celldatum._core.nb import NBDCDOT,estimate_alpha
from celldatum._core.margins import apportion
from celldatum.realize import inverse_control_calibrated
LIBS=['MSigDB_Hallmark_2020','Reactome_2022','GO_Biological_Process_2023']

def plain(x):
 if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [plain(v) for v in x]
 if isinstance(x,np.ndarray):return plain(x.tolist())
 if isinstance(x,np.generic):return plain(x.item())
 if isinstance(x,float) and not np.isfinite(x):return None
 return x

def save(p,x):
 p=O/p;p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(plain(x),indent=2,allow_nan=False)+'\n');t.replace(p)
def table(p,rows):
 if not rows:return
 with (O/p).open('w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(plain(rows))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for z in iter(lambda:f.read(8<<20),b''):h.update(z)
 return h.hexdigest()
def paths_base():
 return [BIODEC/'run_bio_decision_validation.py',(R/'REVIEWER_OFFLINE_INSTALL.md' if (R/'REVIEWER_OFFLINE_INSTALL.md').is_file() else R/'README.md')]+list(((R/'src/celldatum') if (R/'src/celldatum').is_dir() else (R/'celldatum/src/celldatum')).rglob('*.py'))+[BIODEC/'gmt'/f'{l}.gmt' for l in LIBS]
def protect(paths):return {str(p):sha(p) for p in sorted(set(paths))}
def verify(before):
 after=protect([Path(p) for p in before]);assert before==after,'INPUT MUTATION DETECTED';return after

def libraries(genes):
 lookup={g.upper():i for i,g in enumerate(genes)};out={}
 for lib in LIBS:
  names=[];rr=[];cc=[];sizes=[]
  for line in (BIODEC/'gmt'/f'{lib}.gmt').read_text().splitlines():
   f=line.split('\t');ix=sorted({lookup[g.strip().upper()] for g in f[2:] if g.strip().upper() in lookup})
   if len(ix)>=5:
    rr.extend([len(names)]*len(ix));cc.extend(ix);names.append(f[0]);sizes.append(len(ix))
  out[lib]=(names,sparse.csr_matrix((np.ones(len(rr),np.int32),(rr,cc)),shape=(len(names),len(genes))),np.array(sizes))
 return out

def enrich(called,libs):
 out={};n=int(called.sum());G=len(called)
 for lib,(names,mat,K) in libs.items():
  hit=mat@called.astype(np.int32);p=stats.hypergeom.sf(hit-1,G,K,n) if n else np.ones(len(K))
  out[lib]=stats.false_discovery_control(p)<.05
 return out

def metrics(called,truth):
 tp=int((called&truth).sum());fp=int((called&~truth).sum());fn=int((~called&truth).sum());den=2*tp+fp+fn
 return dict(tp=tp,fp=fp,fn=fn,f1=2*tp/den if den else None)
def evalrow(ds,cond,method,logs,ref,truth,truthpaths,libs):
 de=b.de(logs,ref);called=de['q']<.05;dp=enrich(called,libs)
 r=dict(dataset=ds,condition=cond,method=method,cells=len(logs),genes=logs.shape[1],called_deg=int(called.sum()),**{'deg_'+k:v for k,v in metrics(called,truth).items()})
 for lib in LIBS:
  short={'MSigDB_Hallmark_2020':'hallmark','Reactome_2022':'reactome','GO_Biological_Process_2023':'gobp'}[lib]
  r.update({short+'_'+k:v for k,v in metrics(dp[lib],truthpaths[lib]).items()});r[short+'_called']=int(dp[lib].sum())
 return r

def fit_restore(template):
 fit=NBDCDOT.__new__(NBDCDOT);fit.x=template.copy();fit.rows=template.sum(1);fit.cols=template.sum(0);fit.reservoir=np.zeros(template.shape[1],bool)
 with np.load(BIODEC/'adamson_control_fit.npz') as z:fit.alpha=z['alpha'];fit.u=z['u']
 return fit

def naive(mean,rows,alpha,seed,mode='s17',cloud=None):
 # s17 uses expm1(mean) renormalized to a probability vector; retain exactly.
 if cloud is None:
  rate=np.expm1(mean);p=rate/rate.sum();mu=rows[:,None]*p if mode=='s17' else rows[:,None]*rate[None,:]/1e4
 else:rate=np.expm1(np.clip(cloud,0,np.log1p(1e4)));p=rate/np.maximum(rate.sum(1,keepdims=True),1e-300);mu=rate*rows[:,None]/1e4
 rng=np.random.default_rng(seed)
 yield 'poisson',rng.poisson(mu)
 rng=np.random.default_rng(seed)
 yield 'multinomial',np.array([rng.multinomial(int(d),p if p.ndim==1 else p[i]) for i,d in enumerate(rows)])
 rng=np.random.default_rng(seed)
 if mode=='s17':
  x=rng.poisson(mu);active=alpha>1e-10;x[:,active]=rng.negative_binomial(1/alpha[active],1/(1+alpha[active]*mu[:,active]))
 else:
  a=np.maximum(alpha,1e-3)[None,:];x=rng.poisson(rng.gamma(1/a,mu*a+1e-12))
 yield 'nb',x

def fstat(x):
 x=np.asarray(x,float);m=x.mean(0);v=x.var(0,ddof=1);return np.divide(v,m,out=np.full_like(m,np.nan),where=m>0)
def collect_counts(store,method,condition,x):
 assert np.isfinite(x).all() and (x>=0).all() and (x==np.floor(x)).all()
 store.setdefault(method,[]).append((condition,x.sum(0).astype(float),fstat(x)))

def fano_finish(ds,store,genes):
 out=[]
 for method,arr in store.items():
  conditions=[z[0] for z in arr];sums=np.stack([z[1] for z in arr]);within=np.stack([z[2] for z in arr]);tot=sums.sum(1);z=sums*(np.median(tot)/tot)[:,None]
  m=z.mean(0);ff=fstat(z);keep=m>=10;assert keep.any();w=within[:,keep];finite=w[np.isfinite(w)]
  # Equal-exposure Poisson null at each eligible gene's across-condition mean.
  baseline=np.random.default_rng(20261127).poisson(m[keep],size=(len(arr),int(keep.sum())));pf=fstat(baseline)
  # A second Poisson reference preserves condition-specific expected sums and the actual exposure normalization.
  condpo=np.random.default_rng(20261128).poisson(sums);ct=condpo.sum(1);cf=fstat(condpo*(np.median(ct)/ct)[:,None])
  r=dict(dataset=ds,method=method,conditions=len(arr),genes=len(genes),eligible_genes=int(keep.sum()),median_total_umi=float(np.median(tot)),fano_median=float(np.median(ff[keep])),below_0_5_genes=int((ff[keep]<.5).sum()),below_0_6_genes=int((ff[keep]<.6).sum()),below_0_5_fraction=float(np.mean(ff[keep]<.5)),below_0_6_fraction=float(np.mean(ff[keep]<.6)),missing_poisson_lower_bound_fraction=float(np.maximum(1-ff[keep],0).mean()),signed_one_minus_mean_fano=float(1-ff[keep].mean()),poisson_constant_mean_below_0_5=float(np.mean(pf<.5)),poisson_constant_mean_below_0_6=float(np.mean(pf<.6)),conditional_poisson_below_0_5=float(np.mean(cf[keep]<.5)),conditional_poisson_below_0_6=float(np.mean(cf[keep]<.6)),ddof0_below_0_5=float(np.mean(ff[keep]*(len(arr)-1)/len(arr)<.5)),within_fano_median=float(np.median(finite)),within_over_1_fraction=float(np.mean(finite>1)),within_over_1_5_fraction=float(np.mean(finite>1.5)),within_finite_pairs=len(finite))
  out.append(r)
  np.savez_compressed(O/f'fano_{ds}_{method}.npz',genes=genes,conditions=np.array(conditions),raw_sums=sums,scaled_sums=z,mean=m,fano=ff,eligible=keep,within_fano=within,constant_mean_poisson_fano=pf,conditional_poisson_fano=cf)
  table(f'within_{ds}_{method}.csv',[dict(condition=c,positive_mean_genes=int(np.isfinite(wi).sum()),median_fano=float(np.nanmedian(wi)),over1_fraction=float(np.mean(wi[np.isfinite(wi)]>1))) for c,wi in zip(conditions,w)])
 return out

def adamson(probe=False):
 start=time.time();common=np.load(BIODEC/'adamson_common.npz');template=common['template'];reference=common['reference'][:64];genes=common['genes'];assert template.shape==(64,23374)
 protocol=json.loads((BIODEC/'adamson_protocol.json').read_text());targets=[r['target'] for r in protocol['target_info'] if r['n_test']>=64];assert len(targets)==84
 if probe:targets=targets[:1]
 paths=paths_base()+[BIODEC/'adamson_common.npz',BIODEC/'adamson_control_fit.npz',BIODEC/'adamson_protocol.json',BIODEC/'adamson_2016_upr_perturb_seq.h5ad']
 for t in targets:paths += [BIODEC/f'adamson_jobs/{t}_input.npz',BIODEC/f'adamson_jobs/{t}_heldout_mean_bridge.npy']
 before=protect(paths);save('adamson_probe_inputs.json' if probe else 'adamson_inputs_before.json',before)
 raw=b.BackedCounts(BIODEC/'adamson_2016_upr_perturb_seq.h5ad');libs=libraries(genes);fit=fit_restore(template);store={};rows=[]
 # Read all requested real rows once, bounded float32 matrix, then release the CSC handle.
 jobs={t:dict(np.load(BIODEC/f'adamson_jobs/{t}_input.npz')) for t in targets}
 selected=np.unique(np.concatenate([np.r_[j['test_rows'][:64],j['train_rows'][:64]] for j in jobs.values()]))
 mat=raw.read(selected);raw.h.close();lookup={int(v):i for i,v in enumerate(selected)}
 for t in targets:
  cp=O/f'checkpoints/adamson_{t}.json';fp=O/f'checkpoints/adamson_{t}_fano.npz'
  if cp.exists() and fp.exists():
   rows+=json.loads(cp.read_text())
   with np.load(fp) as z:
    for method in z['methods'].astype(str):store.setdefault(method,[]).append((t,z[method+'_sum'],z[method+'_within']))
   continue
  t0=time.time();j=jobs[t];tc=mat[[lookup[int(v)] for v in j['test_rows'][:64]]];tr=mat[[lookup[int(v)] for v in j['train_rows'][:64]]]
  assert len(set(j['train_rows'])&set(j['test_rows']))==0
  truthde=b.de(b.log_matrix(tc),reference);truth=truthde['q']<.05;truthpaths=enrich(truth,libs);local=[];localstore={}
  for name,logs in [('constant_log1p',np.broadcast_to(j['heldout_mean'],template.shape)),('real_train_log1p_cloud',b.log_matrix(tr))]:
   local.append(evalrow('adamson',t,name,logs,reference,truth,truthpaths,libs))
  collect_counts(localstore,'real_heldout',t,tc)
  y=j['heldout_mean'];seed=20261121+int.from_bytes(hashlib.sha256(t.encode()).digest()[:4],'little')
  for name,x in naive(y,fit.rows,fit.alpha,seed):
   collect_counts(localstore,name,t,x);local.append(evalrow('adamson',t,name,b.log_matrix(x),reference,truth,truthpaths,libs))
  columns=apportion(np.load(BIODEC/f'adamson_jobs/{t}_heldout_mean_bridge.npy'),int(fit.rows.sum()))
  x,diag=fit.emit(columns,return_diagnostics=True);assert np.array_equal(x.sum(1),fit.rows) and np.array_equal(x.sum(0),columns)
  collect_counts(localstore,'celldatum',t,x);local.append(evalrow('adamson',t,'celldatum',b.log_matrix(x),reference,truth,truthpaths,libs))
  save(str(cp.relative_to(O)),local);dd={'methods':np.array(list(localstore))}
  for name,a in localstore.items():
   store.setdefault(name,[]).extend(a);dd[name+'_sum']=a[0][1];dd[name+'_within']=a[0][2]
  np.savez_compressed(fp,**dd);rows+=local
  print('Adamson',t,'seconds',round(time.time()-t0,2),'RSS GiB',round(b.rss()/2**30,3),flush=True)
 del mat;gc.collect()
 fano=[] if probe else fano_finish('adamson',store,genes)
 suffix='adamson_probe' if probe else 'adamson'
 table(suffix+'_decisions.csv',rows);table(suffix+'_fano.csv',fano)
 verify(before);save(suffix+'_run.json',dict(seconds=time.time()-start,targets=targets,input_hashes=before,input_hashes_unchanged=True,peak_rss_bytes=b.rss(),environment={k:os.environ[k] for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','POLARS_MAX_THREADS','PYTHONDONTWRITEBYTECODE']}))

class Compiler:
 def __init__(self,x):
  self.x=x.astype(np.int64);self.rows=self.x.sum(1);self.cols=self.x.sum(0);self.model=NBDCDOT(self.x);self.alpha=self.model.alpha;self.control=b.log_matrix(x).mean(0);self.den=None
 def emit(self,y):
  if np.array_equal(y,self.control):cols=self.cols
  else:
   from celldatum._core.moments import invert_log_mean
   if self.den is None:self.den=np.array([invert_log_mean(v,a,self.rows,1e4) for v,a in zip(self.control,self.alpha)])
   mass=inverse_control_calibrated(y,self.control,self.cols/self.cols.sum()*1e6,self.alpha,self.rows,1e4,control_denominators=self.den)
   cols=apportion(mass,int(self.rows.sum()))
  x,diag=self.model.emit(cols,return_diagnostics=True);assert np.array_equal(x.sum(0),cols) and np.array_equal(x.sum(1),self.rows);return x

def sciplex(probe=False):
 start=time.time();inp=S21/'generative_inputs/gen_sciplex.npz';predpaths=[S21/f'generative_predictions/sciplex_fold{f}_scgen.npz' for f in range(5)]
 before=protect(paths_base()+[inp,S21/'generative_training_log_sciplex.json',S21/'s3_02_generate.py',S21/'gen_models.py',S21/'s2_01_prep_sciplex.py']+predpaths);save('sciplex_inputs_before.json',before)
 z=np.load(inp);genes=z['genes'];template=z['template'].astype(np.int64);ref=z['reference'].astype(np.int64);libs=libraries(genes)
 pool=np.concatenate([template,ref]);ids=np.r_[z['template_indices'],z['reference_indices']];assert len(np.unique(ids))==len(ids)==1600
 rows=[]
 for s in range(1 if probe else 16):
  t0=time.time();perm=np.random.default_rng(1000+s).permutation(1600);tmpl=pool[perm[:800]];rr=pool[perm[800:]];comp=Compiler(tmpl);lg=b.log_matrix(tmpl);reference=b.log_matrix(rr);truth=np.zeros(len(genes),bool);tp={l:np.zeros(len(v[0]),bool) for l,v in libs.items()};mean=lg.mean(0)
  for name,logs in [('constant_log1p',np.broadcast_to(mean,lg.shape)),('real_log1p_cloud',lg)]:rows.append(evalrow('sciplex_null',str(s),name,logs,reference,truth,tp,libs))
  for name,x in naive(mean,comp.rows,comp.alpha,1000+s,mode='s21'):rows.append(evalrow('sciplex_null',str(s),name,b.log_matrix(x),reference,truth,tp,libs))
  x=comp.emit(mean);assert np.array_equal(x,tmpl);rows.append(evalrow('sciplex_null',str(s),'celldatum',b.log_matrix(x),reference,truth,tp,libs))
  print('sciPlex null',s,round(time.time()-t0,2),flush=True)
 table('sciplex_null_decisions.csv',rows)
 cells=z['cells'];cc=z['cell_cond'];names=z['cond_names'];fold=z['fold'];comp=Compiler(template[:64]);reference=b.log_matrix(ref[:64]);store={};decisions=[]
 for i,name in enumerate(names[:1] if probe else names):
  t0=time.time()
  with np.load(predpaths[int(fold[i])]) as d:cloud=d[str(name)][:64].astype(float)
  true=cells[cc==i][:64];collect_counts(store,'real_heldout',str(name),true);truth=b.de(b.log_matrix(true),reference)['q']<.05;tp=enrich(truth,libs)
  for method,logs in [('constant_log1p',np.broadcast_to(cloud.mean(0),cloud.shape)),('predicted_log1p_cloud',cloud)]:decisions.append(evalrow('sciplex_scgen',str(name),method,logs,reference,truth,tp,libs))
  # Frozen scGen cloud is used cell-wise for stochastic routes; CellDatum uses its log1p mean.
  for method,x in naive(cloud.mean(0),comp.rows,comp.alpha,2000+i,mode='s21',cloud=cloud):
   collect_counts(store,method,str(name),x);decisions.append(evalrow('sciplex_scgen',str(name),method,b.log_matrix(x),reference,truth,tp,libs))
  x=comp.emit(np.clip(cloud.mean(0),0,np.log1p(1e4)));collect_counts(store,'celldatum',str(name),x);decisions.append(evalrow('sciplex_scgen',str(name),'celldatum',b.log_matrix(x),reference,truth,tp,libs))
  print('sciPlex scGen',name,round(time.time()-t0,2),flush=True)
 if not probe:table('sciplex_scgen_fano.csv',fano_finish('sciplex_scgen',store,genes))
 table('sciplex_scgen_decisions.csv',decisions);verify(before)
 save('sciplex_run.json',dict(seconds=time.time()-start,input_hashes=before,input_hashes_unchanged=True,peak_rss_bytes=b.rss(),dmso_pool_cells=1600,split_template_cells=800,split_reference_cells=800,seeds=1 if probe else 16,model='frozen scGen VAE latent arithmetic',conditions=1 if probe else 28,fano_cells=64,null_split_indices=[np.random.default_rng(1000+s).permutation(1600).tolist() for s in range(1 if probe else 16)]))

if __name__=='__main__':
 (O/'checkpoints').mkdir(exist_ok=True)
 if sys.argv[1]=='adamson':adamson('--probe' in sys.argv)
 elif sys.argv[1]=='sciplex':sciplex('--probe' in sys.argv)
