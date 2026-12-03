#!/usr/bin/env python3
"""Offline four-operator external-pair replay and archived result verification.

Use --verify-archived for a cache-free audit, or --run --panel-bundle with the
original upstream panel cache. All numerical kernels and seeds are frozen.
"""
import os
for _k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE']:
    os.environ[_k]='1'
os.environ.update(POLARS_MAX_THREADS='2',CUDA_VISIBLE_DEVICES='')
import argparse,ast,csv,gc,gzip,hashlib,importlib.util,json,resource,subprocess,sys,tarfile,time,types
from pathlib import Path
HERE=Path(__file__).resolve().parent
S12=HERE/'s12_reference'
EXCLUDE={'AnchorBoost_TabPFN2','AnchorBoost_Linear','Best_Single_Anchor'}
DATASETS=['Norman','Adamson','K562','RPE1','Jurkat']
THREAD_KEYS=['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']
sys.dont_write_bytecode=True

def confined(path):
    p=Path(path).resolve()
    if p!=HERE and HERE not in p.parents:raise ValueError('Write outside output directory: '+str(p))
    return p

def dump(path,value):
    p=confined(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def pairs_and_references():
    table=S12/'s13_complete_baseline/tableB_all_sota_orthog_gain_5datasets.csv'
    with table.open() as f:rows=list(csv.DictReader(f))
    pairs=sorted({(r['dataset'],r['track'],r['model']) for r in rows if r['model'] not in EXCLUDE})
    assert len(pairs)==95 and len({p[2] for p in pairs})==11
    refs={}
    for ds in DATASETS:
        path=S12/'s13_complete_baseline/raw_outputs'/ds.lower()/'results/raw_scores.csv.gz'
        with gzip.open(path,'rt') as f:
            for r in csv.DictReader(f):
                if (r['dataset'],r['track'],r['model']) not in pairs:continue
                if r['bridge']=='inverse_control_calibrated' and r['decoder']=='nb_dcdot_v2':
                    key=tuple(r[k] for k in ['dataset','track','fold','target','model'])
                    if key in refs:raise ValueError('Duplicate frozen row '+str(key))
                    refs[key]=r
    return pairs,refs,rows

def prepare_assets():
    dest=confined(HERE/'s12_assets');dest.mkdir(exist_ok=True)
    manifest=json.loads((S12/'dataset_stage/asset_manifest.json').read_text())
    archive=S12/'dataset_stage/s12_assets.tar.gz'
    with tarfile.open(archive) as t:
        for member in t:
            if not member.isfile():continue
            name=member.name
            target=confined(dest/name)
            if target.exists() and name in manifest and sha(target)==manifest[name]['sha256']:continue
            target.parent.mkdir(parents=True,exist_ok=True)
            with t.extractfile(member) as f:target.write_bytes(f.read())
    for name,info in manifest.items():
        if sha(dest/name)!=info['sha256']:raise ValueError('Frozen asset hash mismatch: '+name)
    return dest

def load_benchmark(assets):
    # Archived S12 source and cell-transport version, never the later CellDatum package.
    sys.path[:0]=[str(assets),str(assets/'cell-transport/src')]
    proto_source=assets/'nb_dcdot_prototype.py'
    proto_tree=ast.parse(proto_source.read_text())
    proto=types.ModuleType('nb_dcdot_prototype');proto.__file__=str(proto_source)
    proto_nodes=[n for n in proto_tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef))]
    exec(compile(ast.Module(body=proto_nodes,type_ignores=[]),str(proto_source),'exec'),proto.__dict__)
    sys.modules['nb_dcdot_prototype']=proto
    # old has a historical POLARS=2 assertion at import. Load its imports and
    # function/class definitions only; no top-level experiment or directory writes.
    source=assets/'run_8baselines_probe.py'
    tree=ast.parse(source.read_text())
    selected=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef))]
    old=types.ModuleType('run_8baselines_probe');old.__file__=str(source)
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(source),'exec'),old.__dict__)
    sys.modules['run_8baselines_probe']=old
    path=assets/'s12_benchmark.py'
    spec=importlib.util.spec_from_file_location('external95_frozen_s12',path)
    bm=importlib.util.module_from_spec(spec);spec.loader.exec_module(bm)
    os.environ['POLARS_MAX_THREADS']='2'
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    return bm

def seqgendiff(x,c,rng):
    # Literal frozen s49_common.py:113-124 bidirectional law.
    import numpy as np
    T=np.asarray(x,np.int64);s,r=T.sum(0),T.sum(1);R=r.sum();out=T.copy()
    down,up=c<s,c>s
    if down.any():out[:,down]=rng.binomial(T[:,down],(c[down]/s[down])[None,:])
    if up.any():out[:,up]=T[:,up]+rng.poisson(np.outer(r,(c[up]-s[up]))/R)
    return out

def seed_for(dataset,fold,target,model):
    # Exclude track: STATE shared companions reuse the same predictions/counts.
    text='|'.join(map(str,[dataset,fold,target,model]))
    return int.from_bytes(hashlib.sha256(('s55|'+text).encode()).digest()[:8],'little')

def setup_panel(bm,raw,genes,scale):
    import numpy as np
    shared=[(i,raw.index[g]) for i,g in enumerate(genes) if g in raw.index]
    full=raw.ntc
    variance=(full[:,[j for _,j in shared]]/full.sum(1,keepdims=True)).var(0)
    chosen=np.argsort(-variance,kind='stable')[:128]
    predix=np.array([shared[j][0] for j in chosen]);rawix=np.array([shared[j][1] for j in chosen])
    x=bm.old.compact(full[:200],rawix);ctrl=bm.old.compact(full[200:400],rawix)
    rowtot=(full[:200,[raw.index[g] for g in genes]].sum(1) if getattr(raw,'normalization_denominator','all_genes')=='hvg2000' else x.sum(1))
    alpha=bm.estimate_alpha(x)[:-1]
    control_log=np.log1p(x[:,:-1]/rowtot[:,None]*scale).mean(0)
    mass=x[:,:-1].sum(0)/x.sum()*1e6;reservoir=x[:,-1].sum()/x.sum()*1e6
    basis=bm.old.basis_for(ctrl)
    nb=bm.NBDCDOT(x,np.arange(x.shape[1])==x.shape[1]-1)
    return dict(x=x,ctrl=ctrl,basis=basis,alpha=alpha,control_log=control_log,mass=mass,
                reservoir=reservoir,rowtot=rowtot,scale=scale,nb=nb,predix=predix,rawix=rawix)

def calibrate_with_control_fit(bm,setup,prediction):
    # The denominator is a fitted control-panel constant. Compute it once per
    # panel/worker with the original inverse; no prediction or truth is cached.
    namespace=bm.calibrate_log1p_marginals.__globals__
    original=namespace['invert_log_mean']
    if '_control_inverse' not in setup:
        setup['_control_inverse']={(float(y),float(a)):original(float(y),float(a),setup['rowtot'],setup['scale'])
            for y,a in zip(setup['control_log'],setup['alpha'])}
    fitted=setup['_control_inverse']
    def inverse(y,alpha,depths=None,normalization=1.0):
        if depths is setup['rowtot'] and normalization==setup['scale']:
            key=(float(y),float(alpha))
            if key in fitted:return fitted[key]
        return original(y,alpha,depths,normalization)
    namespace['invert_log_mean']=inverse
    try:
        return bm.calibrate_log1p_marginals(prediction,setup['control_log'],setup['mass'],setup['alpha'],setup['rowtot'],normalization=setup['scale'])
    finally:namespace['invert_log_mean']=original

def score_target(bm,setup,prediction,truth,identity):
    import numpy as np
    x=setup['x'];prediction=np.maximum(prediction,0)
    calibrated=calibrate_with_control_fit(bm,setup,prediction)
    columns=bm.hamilton(np.r_[calibrated,setup['reservoir']],int(x.sum()))
    seed=seed_for(identity['dataset'],identity['fold'],identity['target'],identity['model'])
    outputs={'control_copy':x.copy(),'seqgendiff_thinning':seqgendiff(x,columns,np.random.default_rng(seed)),
             'nb_dcdot_v2':setup['nb'].emit(columns)}
    naive=np.expm1(prediction)/setup['scale']*1e6*(setup['rowtot'].sum()/x.sum())
    naive_columns=bm.hamilton(np.r_[naive,setup['reservoir']],int(x.sum()))
    if 'ops' not in setup:setup['ops']=bm.old.Operators(x)
    outputs['uncalibrated_nb']=setup['ops'].emit('nb',naive_columns,0)
    rows=[]
    for name,Y in outputs.items():
        row_l1=int(abs(Y.sum(1)-x.sum(1)).sum());col_l1=int(abs(Y.sum(0)-(naive_columns if name=='uncalibrated_nb' else columns)).sum())
        if name=='control_copy':assert np.array_equal(Y,x)
        if name=='nb_dcdot_v2':assert row_l1==0 and col_l1==0
        metrics=bm.old.metrics(Y,truth,setup['ctrl'],setup['basis'])
        extra=bm.extra_metrics(Y,truth,setup['ctrl'],setup['basis'],bm.old.logc,bm.old.corr,skip_sinkhorn=True)
        extra={k:v for k,v in extra.items() if not k.startswith('sinkhorn')}
        # SWD is additional to frozen S12 metrics: 128 fixed unit directions in
        # log-CPM response space, shared across targets, models and operators.
        from scipy.stats import wasserstein_distance
        a=bm.old.logc(Y)[:,:-1];b=bm.old.logc(truth)[:,:-1]
        if 'swd_directions' not in setup:
            directions=np.random.default_rng(20261130).normal(size=(a.shape[1],128))
            setup['swd_directions']=directions/np.linalg.norm(directions,axis=0)
        u=a@setup['swd_directions'];v=b@setup['swd_directions']
        extra['swd']=float(np.mean([wasserstein_distance(u[:,j],v[:,j]) for j in range(128)]))
        sa,da=bm.old.de(Y,setup['ctrl']);sb,db=bm.old.de(truth,setup['ctrl'])
        tp=int((sa&sb).sum());fp=int((sa&~sb).sum());fn=int((~sa&sb).sum())
        extra.update(de_tp=tp,de_fp=fp,de_fn=fn,de_f1=2*tp/max(2*tp+fp+fn,1),
            directional_de_f1=2*int((sa&sb&(da==db)).sum())/max(int(sa.sum()+sb.sum()),1))
        rows.append(dict(**identity,bridge='naive' if name=='uncalibrated_nb' else 'inverse_control_calibrated',decoder=name,seed=str(seed),
                         row_l1=row_l1,col_l1=col_l1,**metrics,**extra))
    return rows

def inventory():
    from collections import Counter
    pairs,refs,table=pairs_and_references()
    out=HERE/'external95';out.mkdir(exist_ok=True)
    with (out/'external95_pairs.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['dataset','track','model']);w.writerows(pairs)
    counts=[]
    for ds in DATASETS:
        rs=[r for k,r in refs.items() if k[0]==ds]
        counts.append(dict(dataset=ds,pairs=sum(p[0]==ds for p in pairs),target_model_rows=len(rs),
            distinct_fold_targets=len({(r['track'],r['fold'],r['target']) for r in rs}),
            old_full_training_seconds=json.loads((S12/'s13_complete_baseline/raw_outputs'/ds.lower()/'results/execution_receipt.json').read_text())['seconds']))
    dump(out/'inventory.json',dict(pairs=95,models=sorted({p[2] for p in pairs}),datasets=counts,
        frozen_nb_rows=len(refs),prediction_vectors_in_original_score_csv=False,
        all_predictions_archived=False,source_table_sha256=sha(S12/'s13_complete_baseline/tableB_all_sota_orthog_gain_5datasets.csv')))
    print(json.dumps(counts,indent=2))

def install_cpu_predictors(bm):
    """Replay the external components of S12, omitting all residual/GPU learners.

    The CPU linear component bank is necessary because the original experiment
    saved scores rather than predicted mean vectors. Its external components are
    selected using the exact original training-only OOF errors. No TabPFN call.
    """
    import numpy as np
    def neural(*args,**kw):
        import torch
        torch.set_num_threads(1)
        # Original neural function requests <=4 threads on Linux. Override that
        # single resource setting in memory, retaining its model/seed/training code.
        original=torch.set_num_threads
        torch.set_num_threads=lambda n:original(1)
        try:return bm.neural_predict(*args,**kw)
        finally:torch.set_num_threads=original
    def fit(train,y,groups,test,genes,fm,xctx,raw,families,response_genes,context=None,scale=1e4):
        needed=set(genes)|{g for t in list(train)+list(test) for g in bm.ab.members(t)}
        fm={g:fm[g] for g in needed if g in fm}
        options=dict(fm=fm,xctx=xctx,ntc_counts=raw.ntc[:200],ntc_genes=raw.genes,
            family_by_gene=families,xctx_response_genes=response_genes,normalization=scale,
            denominator=getattr(raw,'normalization_denominator','all_genes'))
        if context:options.update(allow_cross_context_target_overlap=True,training_context=context['training_context'],test_context=context['test_context'])
        _,receipt,components=bm.ab.fit_predict(train,y,groups,test,genes,residuals=False,**options)
        names=receipt['anchor_names'];errors=np.array(receipt['single_oof_mse'])
        models={'Mean':np.repeat(y.mean(0)[None,:],len(test),axis=0)}
        for prefix,name in [('lpm_self','LPM_SelfTrained'),('lpm_fm','LPM_SE600M'),('xctx','LPM_CrossContext'),('gears_coexpr','GEARS_coexpr'),('additive','Additive')]:
            eligible=[i for i,n in enumerate(names) if n.split(':')[0]==prefix]
            if eligible:models[name]=components[:,:,min(eligible,key=lambda i:errors[i])]
        forbidden={g for t in test for g in bm.ab.members(t)} if not context else set()
        held={families.get(g,'singleton:'+g) for g in forbidden}
        forbidden|={g for g,f in families.items() if f in held}
        masked=bm.ab.mask_cross_context(xctx,forbidden,response_genes)
        for kind in ['fMLP_SE600M','CPA_style']:models[kind]=neural(train,y,groups,test,fm,masked,kind,families,response_genes)
        receipt['external95_external_only']=True
        return models,receipt
    def zero(state,cell,train,y,groups,test,genes,fm,xctx,raw,families,response_genes):
        needed=set(genes)|{g for t in list(train)+list(test) for g in bm.ab.members(t)}
        fm={g:fm[g] for g in needed if g in fm}
        _,_,components,receipt=bm.ab.fit_predict_zeroshot_context([s for c,s in state.items() if c!=cell],state[cell]['control_rows'],genes,test,fm=fm,residuals=False)
        names=receipt['linear_anchor_names'];errors=np.array(receipt['single_oof_mse'])
        models={'Mean':np.repeat(y.mean(0)[None,:],len(test),axis=0)}
        if 'xctx_raw' in names:models['LPM_CrossContext']=components[:,:,names.index('xctx_raw')]
        ix=[i for i,n in enumerate(names) if n.startswith('lpm_fm_capacity')]
        if ix:models['LPM_SE600M']=components[:,:,min(ix,key=lambda i:errors[i])]
        for kind in ['fMLP_SE600M','CPA_style']:models[kind]=neural(train,y,groups,test,fm,xctx,kind,families,response_genes)
        receipt['external95_external_only']=True
        return models,receipt
    bm.fit_models=fit;bm.fit_zeroshot_context_models=zero
    # Defensive prohibition at the actual residual learner, independent of CLI.
    class NoResiduals:
        def __init__(self,*a,**k):raise RuntimeError('EXTERNAL95 prohibits TabPFN/GBDT residual training')
    bm.ab.Residuals=NoResiduals

def replay_bundle(bm,args):
    """Primary lightweight path: exact compact panels and frozen model means.

    panels.json: {"panels": [{"file": "panel_001.npz"}]}; NPZ members:
    x (200,129), ctrl (200,129), truth (n,129), prediction (128,),
    rowtot (200,), scale (scalar), alpha (128,), control_log (128,),
    mass (128,), reservoir (scalar), identity_json (JSON scalar with
    dataset/track/fold/target/family/model). All are the actual S12 inputs.
    """
    import numpy as np
    pairs,refs,table=pairs_and_references();pairs=set(pairs)
    manifest=Path(args.panel_bundle).resolve();spec=json.loads(manifest.read_text())
    out=confined(HERE/'external95'/getattr(args,'output_label','replay_'+args.datasets[0].lower()));out.mkdir(parents=True,exist_ok=True)
    start=time.time();records=[];seen=set()
    for item in spec['panels']:
        path=(manifest.parent/item['file']).resolve()
        with np.load(path,allow_pickle=False) as z:
            ident=json.loads(str(z['identity_json'].item()))
            if ident['dataset'] not in args.datasets:continue
            if (ident['dataset'],ident['track'],ident['model']) not in pairs:raise ValueError('Unexpected external pair')
            setup={k:np.array(z[k]) for k in ['x','ctrl','rowtot','alpha','control_log','mass']}
            setup.update(scale=float(z['scale']),reservoir=float(z['reservoir']))
            if setup['x'].shape!=(200,129) or setup['ctrl'].shape!=(200,129):raise ValueError('S12 compact panel must be 200 x 129')
            if not np.all(setup['x']==np.floor(setup['x'])):raise ValueError('Noninteger template')
            setup['basis']=bm.old.basis_for(setup['ctrl'])
            setup['nb']=bm.NBDCDOT(setup['x'],np.arange(129)==128)
            rows=score_target(bm,setup,np.array(z['prediction']),np.array(z['truth']),ident)
        key=tuple(str(ident[k]) for k in ['dataset','track','fold','target','model'])
        if key in seen:raise ValueError('Duplicate prediction panel '+str(key))
        seen.add(key)
        if key not in refs:raise ValueError('Unrecognized frozen target '+str(key))
        delta=abs(rows[2]['energy_distance']-float(refs[key]['energy_distance']))
        if ident['model'] not in {'CPA_style','fMLP_SE600M','GEARS_coexpr'} and delta>=1e-5:raise AssertionError('Frozen target ED drift '+str(key)+' '+str(delta))
        records.extend(rows)
    if not records:raise ValueError('No matching panels')
    with gzip.open(out/'raw_scores.csv.gz','wt') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    finish(out,args.datasets,pairs,refs,table)
    dump(out/'execution_receipt.json',dict(status='complete',seconds=time.time()-start,training_calls=0,paid_calls=0,public_writes=0))

def run(bm,assets,args):
    import numpy as np
    pairs,refs,table=pairs_and_references();pairs=set(pairs)
    out=confined(HERE/'external95'/args.datasets[0].lower());out.mkdir(parents=True,exist_ok=True)
    cache=confined(HERE/'external95/raw');cache.mkdir(parents=True,exist_ok=True)
    os.environ.update(HF_HOME=str(cache/'huggingface'),TORCH_HOME=str(cache/'torch'))
    def download(url,name):
        path=confined(cache/name)
        if not path.exists():
            if not args.download:raise FileNotFoundError('Missing cached input '+str(path)+'; add --download for public input retrieval')
            raise FileNotFoundError('Provide the upstream dataset cache locally: '+str(path))
            Path(str(path)+'.part').replace(path)
        return path
    bm.download=download
    install_cpu_predictors(bm)
    # Remove original all-target dense cache/pool; read at most 400 cells/target.
    def emission(raw,genes,scale,targets,models,track,fold,families,scores,selected):
        setup=setup_panel(bm,raw,genes,scale)
        chosen=[t for t in targets if t in selected]
        if hasattr(raw,'a') and getattr(raw.a.X,'format',None)=='csc' and chosen:
            raw.cache_emission_panel(setup['rawix'],chosen)
        for i,target in enumerate(targets):
            if target not in selected:continue
            relevant={m:v for m,v in models.items() if (raw.name,track,m) in pairs}
            if not relevant:continue
            truth=(raw.panel_cache[target] if target in getattr(raw,'panel_cache',{}) else bm.old.compact(raw.read(np.flatnonzero(raw.labels==target)[:400]),setup['rawix']))
            for model,values in relevant.items():
                ident=dict(dataset=raw.name,track=track,fold=fold,target=target,family=str(bm.SCORE_FAMILIES[raw.name][target]),model=model)
                rows=score_target(bm,setup,values[i,setup['predix']],truth,ident)
                key=tuple(str(ident[k]) for k in ['dataset','track','fold','target','model'])
                if key not in refs:raise ValueError('Unexpected target identity '+str(key))
                delta=abs(rows[2]['energy_distance']-float(refs[key]['energy_distance']))
                if ident['model'] not in {'CPA_style','fMLP_SE600M','GEARS_coexpr'} and delta>=1e-5:
                    dump(out/'nb_drift_failure.json',dict(identity=ident,new=rows[2]['energy_distance'],frozen=float(refs[key]['energy_distance']),absolute_error=delta))
                    raise AssertionError('Frozen target Energy Distance drift: '+str(key))
                scores.raw.extend(rows)
            scores.flush()
            print('EXTERNAL95_TARGET',raw.name,track,fold,target,flush=True)
        gc.collect()
    bm.emission=emission
    before=time.time();sys.argv=['s12_benchmark.py','--assets',str(assets),'--out',str(out),'--datasets',*args.datasets]
    bm.main()
    # S12 writes a historical provider receipt. Replace this new output with the
    # actual current execution provenance; never label a local run as Kaggle.
    receipt=dict(status='parity_pending',datasets=args.datasets,provider='Kaggle CPU' if Path('/kaggle').exists() else 'local CPU',
        seconds=time.time()-before,cost_usd=0.,threads=1,processes=1,tabpfn_fits=0,anchorboost_gpu_fits=0)
    dump(out/'execution_receipt.json',receipt)
    finish(out,args.datasets,pairs,refs,table)
    receipt['status']='complete';dump(out/'execution_receipt.json',receipt)

METRICS={'energy':'energy_distance','w1':'wasserstein','mmd':'mmd','swd':'swd','corr':'pearson_delta',
 'de_jaccard':'jaccard','de_fidelity':'fidelity','de_f1':'de_f1','directional_de_f1':'directional_de_f1',
 'energy_hvg':'energy_hvg','mmd_rbf_v':'mmd_rbf_v','mse_loo':'mse_loo','corr_top20':'pearson_top20','corr_top100':'pearson_top100'}
ARMS={'celldatum':'nb_dcdot_v2','thinning':'seqgendiff_thinning','control_copy':'control_copy','uncalibrated_nb':'uncalibrated_nb'}
NEURAL={'CPA_style','fMLP_SE600M','GEARS_coexpr'}

def numerical_backend():
    import frozen_metrics as old
    from frozen_nb import NBDCDOT,estimate_alpha,hamilton
    from frozen_moments import calibrate_log1p_marginals
    from frozen_extra_metrics import extra_metrics
    return types.SimpleNamespace(old=old,NBDCDOT=NBDCDOT,estimate_alpha=estimate_alpha,
        hamilton=hamilton,calibrate_log1p_marginals=calibrate_log1p_marginals,extra_metrics=extra_metrics)

def smoke(bm=None):
    """Four genuine operators on a 128-response-gene plus reservoir panel."""
    import numpy as np
    from scipy.stats import wasserstein_distance
    bm=bm or numerical_backend();rng=np.random.default_rng(55)
    full=rng.poisson(rng.gamma(1.,2.,size=(400,2000))).astype(np.float32)
    raw=types.SimpleNamespace(ntc=full,index={f'g{i}':i for i in range(2000)})
    genes=list(raw.index);setup=setup_panel(bm,raw,genes,1e4)
    truth=bm.old.compact(rng.poisson(2.1,size=(86,2000)).astype(np.float32),setup['rawix'])
    pred=np.log1p(full/full.sum(1,keepdims=True)*1e4).mean(0)[setup['predix']]*.97
    ident=dict(dataset='Adamson',track='synthetic',fold=1,target='synthetic',family='synthetic',model='Mean')
    rows=score_target(bm,setup,pred,truth,ident)
    assert rows==score_target(bm,setup,pred,truth,ident)
    assert len(rows)==4 and len({r['decoder'] for r in rows})==4
    assert all(np.isfinite(r['swd']) and r['swd']>0 for r in rows)
    active=next(r for r in rows if r['decoder']=='nb_dcdot_v2')
    assert active['row_l1']==active['col_l1']==0
    calibrated=calibrate_with_control_fit(bm,setup,np.maximum(pred,0))
    c=bm.hamilton(np.r_[calibrated,setup['reservoir']],int(setup['x'].sum()))
    emitted=setup['nb'].emit(c)
    assert np.mean(emitted!=setup['x'])>0
    a=bm.old.logc(emitted)[:,:-1];b=bm.old.logc(truth)[:,:-1]
    dirs=np.random.default_rng(20261130).normal(size=(128,128));dirs/=np.linalg.norm(dirs,axis=0)
    independent=float(np.mean([wasserstein_distance((a@dirs)[:,j],(b@dirs)[:,j]) for j in range(128)]))
    assert independent==active['swd']
    # Invariance of the frozen SHA-256 domain and repeated thinning stream.
    expected=int.from_bytes(hashlib.sha256(b's55|Adamson|1|synthetic|Mean').digest()[:8],'little')
    assert seed_for('Adamson',1,'synthetic','Mean')==expected
    x=np.array([[0,1,5],[3,2,0],[1,0,2]],dtype=np.int64);columns=np.array([2,8,7])
    np.testing.assert_array_equal(seqgendiff(x,columns,np.random.default_rng(expected)),
                                 seqgendiff(x,columns,np.random.default_rng(expected)))
    return dict(status='PASS',template_shape=list(setup['x'].shape),truth_shape=list(truth.shape),
        operators=[r['decoder'] for r in rows],swd_projections=128,swd_seed=20261130,swd_order=1,
        deterministic_rerun_identical=True,cellDatum_row_l1=0,cellDatum_col_l1=0,
        activated_fraction=float(np.mean(emitted!=setup['x'])),swd_independent_max_error=abs(independent-active['swd']))

def read_csv(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))

def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def summarize(rows):
    import numpy as np
    answer=dict(pairs=len(rows),metrics={})
    for metric in METRICS:
        answer['metrics'][metric]={}
        for other in ['thinning','control_copy','uncalibrated_nb']:
            prefix=metric+'_vs_'+other+'_'
            gain=np.array([float(r[prefix+'net_gain']) for r in rows])
            den=np.array([abs(float(r[metric+'_'+other])) for r in rows]);relative=gain[den>1e-12]/den[den>1e-12]
            answer['metrics'][metric][other]=dict(wins=int((gain>1e-12).sum()),ties=int((abs(gain)<=1e-12).sum()),losses=int((gain< -1e-12).sum()),
                mean_net_gain=float(gain.mean()),median_net_gain=float(np.median(gain)),min_net_gain=float(gain.min()),max_net_gain=float(gain.max()),
                mean_relative_gain=float(relative.mean()) if len(relative) else None,median_relative_gain=float(np.median(relative)) if len(relative) else None,
                positive_ci_pairs=sum(float(r[prefix+'ci_low'])>0 for r in rows if r[prefix+'ci_low'] not in {'','None'}),
                negative_ci_pairs=sum(float(r[prefix+'ci_high'])<0 for r in rows if r[prefix+'ci_high'] not in {'','None'}),
                unidentifiable_ci_pairs=sum(str(r[prefix+'ci_identifiable']).lower() not in {'true','1'} for r in rows))
    return answer

def verify_archived(root):
    import numpy as np
    root=Path(root).resolve();d=root/'external95_template_baselines'
    primary=root/'Supplementary_Table_7_external95_template_baselines.csv'
    assert primary.read_bytes()==(d/'external95_cellDatum_vs_thinning_vs_controlCopy.csv').read_bytes()
    # Frozen release digest pins every column and byte, including stored CI precision.
    assert sha(primary)=='2792cf77648dff6b738c77529d3453f06f32638a4379103ccbb94c327c6ce248'
    rows=read_csv(primary);summary=json.loads((d/'external95_summary.json').read_text())
    assert len(rows)==95 and len(rows[0])==355 and len({tuple(r[k] for k in ['dataset','track','model']) for r in rows})==95
    assert len({r['model'] for r in rows})==11 and len({r['dataset'] for r in rows})==5
    assert sum(int(r['targets']) for r in rows)==summary['target_model_rows']==10203
    assert summary['operator_rows']==40812 and summary['swd']==dict(projections=128,seed=20261130,space='128 response genes log1p CPM',order=1)
    long=read_csv(d/'external95_comparisons_long.csv');assert len(long)==95*len(METRICS)*3
    lm={tuple(r[k] for k in ['dataset','track','model','metric','comparator']):r for r in long};assert len(lm)==len(long)
    checked=0
    for r in rows:
        for metric in METRICS:
            for other in ['thinning','control_copy','uncalibrated_nb']:
                l=lm[tuple(r[k] for k in ['dataset','track','model'])+(metric,other)]
                np.testing.assert_allclose(float(l['ours']),float(r[metric+'_celldatum']),rtol=2e-14,atol=3e-15)
                np.testing.assert_allclose(float(l['comparator_mean']),float(r[metric+'_'+other]),rtol=2e-14,atol=3e-15)
                sign=1 if metric in {'corr','corr_top20','corr_top100','de_jaccard','de_fidelity','de_f1','directional_de_f1'} else -1
                np.testing.assert_allclose(float(l['net_gain']),sign*(float(l['ours'])-float(l['comparator_mean'])),atol=3e-15,rtol=1e-12)
                for f in ['net_gain','ci_low','ci_high','ci_identifiable','wins','ties','losses']:
                    assert r[metric+'_vs_'+other+'_'+f]==l[f],(metric,other,f)
                checked+=1
    subsets={'all':rows,'STATE':[r for r in rows if r['model']=='STATE'],
        'scGPT_GEARS_Additive':[r for r in rows if r['model'] in {'scGPT','GEARS','Additive'}],
        **{m:[r for r in rows if r['model']==m] for m in ['scGPT','GEARS','Additive']},
        'deterministic':[r for r in rows if r['model'] not in NEURAL],
        'cpu_neural_reconstruction':[r for r in rows if r['model'] in NEURAL]}
    def check_tree(actual,expected):
        assert actual.keys()==expected.keys()
        for k,v in actual.items():
            if isinstance(v,dict):check_tree(v,expected[k])
            elif isinstance(v,float):np.testing.assert_allclose(v,expected[k],rtol=2e-12,atol=3e-15)
            else:assert v==expected[k],(k,v,expected[k])
    for name,sub in subsets.items():check_tree(summarize(sub),summary['subsets'][name])
    assert len(subsets['STATE'])==6
    for metric in ['w1','mmd','energy','swd','corr']:
        assert summarize(subsets['STATE'])['metrics'][metric]['thinning']['wins']==6
    parity=read_csv(d/'external95_parity_audit.csv');target=read_csv(d/'external95_target_parity_audit.csv')
    assert len(parity)==95 and len(target)==10203
    pm={tuple(r[k] for k in ['dataset','track','model']):r for r in parity}
    tm={}
    for r in target:
        key=tuple(r[k] for k in ['dataset','track','model']);tm.setdefault(key,[]).append(r)
        delta=float(r['cpu_energy_distance'])-float(r['frozen_energy_distance'])
        np.testing.assert_allclose(float(r['signed_difference']),delta,atol=2e-15,rtol=1e-12)
        assert float(r['absolute_difference'])==abs(float(r['signed_difference']))
    det=[];neural=[]
    for r in rows:
        key=tuple(r[k] for k in ['dataset','track','model']);p=pm[key];ts=tm[key]
        assert len(ts)==int(p['targets'])==int(r['targets'])
        np.testing.assert_allclose(np.mean([float(t['cpu_energy_distance']) for t in ts]),float(p['energy_cpu']),atol=4e-15)
        np.testing.assert_allclose(float(p['energy_cpu']),float(r['energy_celldatum']),atol=4e-15)
        np.testing.assert_allclose(max(float(t['absolute_difference']) for t in ts),float(p['max_target_energy_absolute_error']),atol=2e-15)
        for metric in METRICS:
            if metric in {'swd','de_f1','directional_de_f1'}:continue
            np.testing.assert_allclose(float(p[metric+'_signed_difference']),float(p[metric+'_cpu'])-float(p[metric+'_frozen_tableB']),atol=3e-15)
            np.testing.assert_allclose(float(p[metric+'_cpu']),float(r[metric+'_celldatum']),atol=3e-15)
            np.testing.assert_allclose(float(p[metric+'_cpu_uncalibrated_nb']),float(r[metric+'_uncalibrated_nb']),atol=3e-15)
        (neural if r['model'] in NEURAL else det).append(p)
    assert len(det)==59 and len(neural)==36
    mt=max(float(r['max_target_energy_absolute_error']) for r in det)
    mp=max(abs(float(r['energy_signed_difference'])) for r in det)
    mn=max(abs(float(r['energy_signed_difference'])) for r in neural)
    assert mt<1.07e-6 and mp<2.11e-8
    for value,key in [(mt,'max_deterministic_target_error'),(mp,'max_deterministic_tableB_error'),(mn,'max_neural_tableB_error')]:
        np.testing.assert_allclose(value,summary[key],atol=2e-15)
    assert summary['parity']['deterministic_pairs']==59 and summary['parity']['neural_pairs']==36
    np.testing.assert_allclose(max(float(r['max_target_energy_absolute_error']) for r in neural),summary['parity']['neural_max_target_ed_drift'],atol=2e-15)
    # Table S5.1 is checked from released wide columns, independently of JSON summaries.
    expected={'thinning':{'w1':(95,76,0,.00535,.00493),'mmd':(93,70,0,.00289,.00156),'energy':(87,66,3,.0475,.0325),'swd':(78,64,14,.00569,.00502),'corr':(77,64,4,.0207,.0209),'directional_de_f1':(11,1,32,-.00588,-.00442)},
      'control_copy':{'energy':(87,57,6,.273,.190),'mmd':(85,57,7,.00774,.00503),'swd':(84,54,10,.0205,.0164),'w1':(79,53,12,.0166,.0110),'corr':(92,84,1,.270,.219),'directional_de_f1':(91,89,0,.318,.286)},
      'uncalibrated_nb':{'energy':(95,95,0,.444,.420)}}
    allstats=summarize(rows)['metrics']
    for other,metrics in expected.items():
        for m,(wins,pos,neg,mean,median) in metrics.items():
            a=allstats[m][other];assert (a['wins'],a['positive_ci_pairs'],a['negative_ci_pairs'])==(wins,pos,neg)
            for val,rounded in [(a['mean_net_gain'],mean),(a['median_net_gain'],median)]:
                assert float(f'{val:.3g}')==float(f'{rounded:.3g}')
    assert allstats['de_f1']['control_copy']['wins']==91 and allstats['de_f1']['control_copy']['positive_ci_pairs']==89
    for metric in ['w1','mmd','swd']:assert allstats[metric]['uncalibrated_nb']['wins']==95
    assert allstats['corr']['uncalibrated_nb']['wins']==84
    state_stats=summarize(subsets['STATE'])['metrics']
    for metric,(mean,pos) in {'w1':(.00788,6),'mmd':(.00286,4),'energy':(.0725,4),'swd':(.00752,3),'corr':(.0255,3)}.items():
        a=state_stats[metric]['thinning']
        assert (a['wins'],a['positive_ci_pairs'],a['negative_ci_pairs'])==(6,pos,0)
        assert float(f"{a['mean_net_gain']:.3g}")==float(f'{mean:.3g}')
    for metric,other,value in [('de_f1','thinning',-.00833),('de_jaccard','thinning',-.00533),('de_f1','control_copy',.358)]:
        assert float(f"{allstats[metric][other]['mean_net_gain']:.3g}")==float(f'{value:.3g}')
    losses=[r for r in rows if float(r['energy_vs_control_copy_net_gain']) < -1e-12]
    assert len(losses)==8
    assert all(r['dataset'] in {'K562','Jurkat'} and (r['track']=='state_zeroshot' or r['model']=='STATE') for r in losses)
    synthetic=smoke()
    return dict(status='PASS',rows=95,columns=355,long_comparisons=checked,subsets_checked=len(subsets),
        target_parity_rows=len(target),deterministic_pairs=59,neural_pairs=36,max_deterministic_target_error=mt,
        max_deterministic_pair_mean_error=mp,max_neural_pair_mean_error=mn,table_s5_1_rows=13,
        display_rounding_reconciliation=dict(table='S5.1',subset='STATE',metric='MMD',comparator='thinning',
            exact_mean=state_stats['mmd']['thinning']['mean_net_gain'],si_display='0.00286',
            one_stage_3sig_display=format(state_stats['mmd']['thinning']['mean_net_gain'],'.3g'),
            status='exact_one_stage_3sig_match'),synthetic=synthetic)

def finish(out,datasets,pairs,refs,table):
    """Recreate the 355-column release schema with the frozen family bootstrap."""
    import numpy as np
    from frozen_bootstrap import paired
    with gzip.open(out/'raw_scores.csv.gz','rt') as f:records=list(csv.DictReader(f))
    wide=[];long=[]
    for ds,tr,model in sorted(pairs):
        if ds not in datasets:continue
        block=[r for r in records if (r['dataset'],r['track'],r['model'])==(ds,tr,model)]
        if not block:continue
        arms={arm:{(r['fold'],r['target']):r for r in block if r['decoder']==decoder} for arm,decoder in ARMS.items()}
        base=arms['celldatum'];expected={tuple(k[2:4]) for k in refs if (k[0],k[1],k[4])==(ds,tr,model)}
        assert all(set(a)==expected for a in arms.values())
        result=dict(dataset=ds,track=tr,model=model,targets=len(base),parity_class='cpu_neural_reconstruction' if model in NEURAL else 'deterministic_hard')
        for label,metric in METRICS.items():
            def values(arm):
                return {key:(float(r[metric]) if r[metric] not in {'','None','nan'} else 0.,r['family']) for key,r in arms[arm].items()}
            av=values('celldatum');result[label+'_celldatum']=float(np.mean([a[0] for a in av.values()]))
            higher=label in {'corr','corr_top20','corr_top100','de_jaccard','de_fidelity','de_f1','directional_de_f1'}
            for other in ['thinning','control_copy','uncalibrated_nb']:
                stat=paired(av,values(other),higher,draws=2000)
                comparison=dict(dataset=ds,track=tr,model=model,metric=label,**stat)
                comparison['comparator_mean']=comparison['comparator'];comparison['comparator']=other;long.append(comparison)
                result[label+'_'+other]=stat['comparator']
                for field in ['net_gain','ci_low','ci_high','ci_identifiable','wins','ties','losses']:result[label+'_vs_'+other+'_'+field]=stat[field]
        wide.append(result)
    assert wide
    write_csv(out/'external95_cellDatum_vs_thinning_vs_controlCopy.csv',wide)
    write_csv(out/'external95_comparisons_long.csv',long)
    dump(out/'completion.json',dict(status='complete',pairs=len(wide),target_model_rows=sum(r['targets'] for r in wide),operators=4))

def main():
    global S12
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--verify-archived',type=Path,metavar='DATA_ARCHIVE_ROOT')
    for flag in ['smoke','inventory','run']:mode.add_argument('--'+flag,action='store_true')
    p.add_argument('--s12-dir',type=Path,help='Upstream S12 cache root, supplied locally')
    p.add_argument('--panel-bundle',type=Path,help='Original panels.json and referenced NPZ files')
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=DATASETS)
    p.add_argument('--rebuild-external',action='store_true',help='Regenerate predictors from existing upstream caches, sequentially')
    args=p.parse_args();args.download=False
    if args.s12_dir:S12=args.s12_dir.resolve()
    if args.verify_archived:print(json.dumps(verify_archived(args.verify_archived),indent=2));return
    if args.smoke:print(json.dumps(smoke(),indent=2));return
    if args.inventory:inventory();return
    if args.panel_bundle:
        if not S12.is_dir():raise FileNotFoundError('--s12-dir is required for frozen identity/parity references')
        replay_bundle(numerical_backend(),args)
    elif args.rebuild_external:
        if len(args.datasets)!=1:raise ValueError('One dataset per sequential regeneration')
        assets=prepare_assets();run(load_benchmark(assets),assets,args)
    else:raise ValueError('Supply --panel-bundle or --rebuild-external with local --s12-dir')

def guarded_main():
    if os.environ.get('EXTERNAL95_RSS_GUARDED')=='1':
        main();return
    env=dict(os.environ,EXTERNAL95_RSS_GUARDED='1')
    child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),*sys.argv[1:]],env=env)
    peak=0;exceeded=False
    while child.poll() is None:
        ps=subprocess.run(['ps','-o','rss=','-p',str(child.pid)],capture_output=True,text=True)
        rss=int(ps.stdout.strip() or '0')*1024;peak=max(peak,rss)
        if rss>4*2**30:
            child.kill();child.wait();exceeded=True;break
        time.sleep(.25)
    dump(HERE/'external95/process_guard.json',dict(exit_code=child.returncode,peak_rss_bytes=peak,limit_bytes=4*2**30,exceeded=exceeded))
    if child.returncode:raise SystemExit(child.returncode)

if __name__=='__main__':guarded_main()
