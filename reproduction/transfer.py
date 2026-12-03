from common import *
import gzip
B=4000
rows=[];out=[];coverage=[];inputs=[]
for cell in ['k562','jurkat','rpe1']:
    src=HERE/'transfer_inputs'/cell/'results'
    ap=src/'split_audit.json.gz';sp=src/'pseudobulk_scores.csv.gz'
    inputs.extend([dict(path=str(p),sha256=sha(p)) for p in [ap,sp]])
    audits=json.load(gzip.open(ap,'rt'));a=[a for a in audits if a['track']=='state_zeroshot'][0]
    train=set(a['train_targets']);test=set(a['test_targets']);unseen=test-train
    coverage.append(dict(dataset=a['dataset'],all_targets=len(test),seen=len(test&train),unseen=len(unseen),unseen_fraction=len(unseen)/len(test),source_context=a['source_context'],strictly_unseen_targets=sorted(unseen)))
    d=pd.read_csv(sp);d=d[d.track=='state_zeroshot'].copy()
    assert not d[['target','model']].duplicated().any()
    assert set(d.target)==test
    d['subset']=np.where(d.target.isin(train),'Seen-in-source','Strictly-unseen-target')
    rows.append(d)
    for subset,g in d.groupby('subset'):
        for metric in ['mse','pearson_delta','pearson_top20']:
            wide=g.pivot(index='target',columns='model',values=metric).sort_index()
            family=g.drop_duplicates('target').set_index('target').loc[wide.index,'family'].to_numpy()
            labels=np.unique(family);ixs=[np.flatnonzero(family==f) for f in labels]
            sums=np.stack([wide.to_numpy()[ix].sum(0) for ix in ixs]);sizes=np.array([len(ix) for ix in ixs])
            rng=np.random.default_rng(4300)
            boots=np.empty((B,len(wide.columns)))
            for b in range(B):
                pick=rng.integers(len(labels),size=len(labels));boots[b]=sums[pick].sum(0)/sizes[pick].sum()
            for j,model in enumerate(wide.columns):
                out.append(dict(dataset=a['dataset'],subset=subset,model=model,metric=metric,targets=len(wide),family_clusters=len(labels),mean=wide[model].mean(),ci95=np.quantile(boots[:,j],[.025,.975])))
            for ours in ['AnchorBoost_Linear','AnchorBoost_TabPFN2']:
                i=list(wide.columns).index(ours)
                for j,comp in enumerate(wide.columns):
                    if comp==ours:continue
                    sign=-1 if metric=='mse' else 1
                    delta=sign*(wide[ours]-wide[comp])
                    out.append(dict(dataset=a['dataset'],subset=subset,model=ours,comparator=comp,metric=metric,targets=len(wide),paired_gain=delta.mean(),ci95=np.quantile(sign*(boots[:,i]-boots[:,j]),[.025,.975]),higher_gain_is_better=True))
pd.concat(rows).to_csv(HERE/'transfer_per_target_scores.csv.gz',index=False)
save('unseen_vs_seen_transfer_audit.json',dict(status='complete',protocol='Reaggregate existing held-context-out ST-HVG-Replogle 2000-gene scores; strict unseen iff target absent from union of supervised source-context train_targets',confidence_intervals='4000 paired family-cluster percentile bootstraps, seed=4300; target-weighted mean; no model retraining; interval excludes model-training uncertainty',bootstrap=B,coverage=coverage,results=out,inputs=inputs,runtime=receipt()))
print(coverage,flush=True)
