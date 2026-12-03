from common import *
from celldatum.realize import realize_counts
X=sparse.load_npz(HERE/'sciplex_g2000_counts.npz').tocsr();obs=pd.read_csv(HERE/'sciplex_obs.csv')
depth=np.asarray(X.sum(1)).ravel();vehicle=np.flatnonzero((obs.dose==0).to_numpy()&(depth>0))
vehicle=np.load(HERE/'sciplex_pool_indices.npz')['eval_vehicle_pool']
assert len(vehicle)==2000 and np.all(depth[vehicle]>0)
mode=sys.argv[1]

if mode=='null':
    results=[]
    for seed in range(8):
        rng=np.random.default_rng(43000+seed);v=rng.permutation(vehicle)
        template=X[v[:1000]].toarray().astype(np.int64);ref=X[v[1000:2000]].toarray().astype(np.int64)
        target=logmat(template).mean(0);r=realize_counts(template,target_log_mean=target)
        assert np.array_equal(r.counts,template)
        out=random_routes(template,target,rng,r.column_totals);out['celldatum']=r.counts
        ctrl=pb(ref,np.random.default_rng(44000+seed));partition=np.random.default_rng(45000+seed).permutation(1000)
        # Identical row partition for all methods, exactly 250 cells per pseudo-replicate.
        for method,y in out.items():
            treated=np.stack([y[ix].sum(0,dtype=np.int64) for ix in np.array_split(partition,4)])
            z,q,alpha,genealpha=deseq(ctrl,treated,f'null_s{seed}_{method}')
            z.update(seed=seed,method=method,template_cells=1000,reference_cells=1000,replicates_per_side=4,cells_per_replicate=250)
            results.append(z)
            save('pydeseq_null_progress.json',dict(results=results,runtime=receipt()))
        save(f'null_split_{seed}.json',dict(template_indices=v[:1000],reference_indices=v[1000:2000],results=[z for z in results if z['seed']==seed]))
    save('pydeseq_null.json',dict(status='complete',test='PyDESeq2 0.7.0 Wald test, BH padj<0.05; default independent filtering and Cooks filtering, design ~ condition; 4 disjoint random cell pseudobulks per side',
        caveat='Eight independently seeded random splits reuse the same 2000-cell held-out DMSO pool across seeds. The other 1901 controls selected the gene axis and never enter these tests. Pseudo-replicates are not independent biological replicates. CellDatum exact null equals real-template comparison, so those results are identical by construction.',
        results=results,runtime=receipt()))

elif mode=='perturbed':
    results=[];designs=[]
    # Conditions fixed by biological mechanism before measuring DE/F1.
    conds=[('Nutlin',10.0),('SAHA',10.0),('Dex',10.0)]
    N=256
    inventory=obs.groupby(['perturbation','dose']).size()
    for ci,(drug,dose) in enumerate(conds):
        idx=np.flatnonzero((obs.perturbation==drug).to_numpy()&(obs.dose==dose).to_numpy()&(depth>0))
        if len(idx)<2*N:raise ValueError(f'Predefined {drug} {dose} has {len(idx)} cells; need {2*N}')
        rng=np.random.default_rng(46000+ci);idx=rng.permutation(idx);v=rng.permutation(vehicle)
        fit=X[idx[:N]].toarray().astype(np.int64);hold=X[idx[N:2*N]].toarray().astype(np.int64)
        tmpl=X[v[:N]].toarray().astype(np.int64)
        independent=X[v[N:2*N]].toarray().astype(np.int64)
        reference=X[v[2*N:3*N]].toarray().astype(np.int64)
        truth_reference=X[v[3*N:4*N]].toarray().astype(np.int64)
        ctrl=pb(reference,np.random.default_rng(47000+ci));truth_ctrl=pb(truth_reference,np.random.default_rng(48000+ci))
        truth_stats,truth_q,truth_alpha,truth_genealpha=deseq(truth_ctrl,pb(hold,np.random.default_rng(49000+ci)),f'pert_{drug}_holdout_truth')
        real_stats,real_q,real_alpha,real_genealpha=deseq(ctrl,pb(fit,np.random.default_rng(50000+ci)),f'pert_{drug}_real_fit')
        target=logmat(fit).mean(0)
        r=realize_counts(tmpl,target_log_mean=target)
        out=random_routes(tmpl,target,rng,r.column_totals);out['celldatum_single_split']=r.counts
        # Compile four independent disjoint 64-cell control templates at the SAME fixed predicted profile.
        indep_pb=[];indep_diags=[]
        for part in np.array_split(np.arange(N),4):
            rr=realize_counts(independent[part],target_log_mean=target)
            indep_pb.append(rr.counts.sum(0));indep_diags.append(rr.to_dict())
        candidates={k:pb(y,np.random.default_rng(50000+ci)) for k,y in out.items()}
        candidates['celldatum_independent_templates']=np.stack(indep_pb)
        real_stats.update(condition=drug,dose=dose,method='real_fit',recovery=setscore(real_q,truth_q),dispersion_ratio_MAP=ratio(real_alpha,truth_alpha),dispersion_ratio_genewise=ratio(real_genealpha,truth_genealpha))
        results.append(real_stats)
        for method,counts in candidates.items():
            z,q,alpha,genealpha=deseq(ctrl,counts,f'pert_{drug}_{method}')
            z.update(condition=drug,dose=dose,method=method,recovery=setscore(q,truth_q),
                dispersion_ratio_MAP=ratio(alpha,truth_alpha),dispersion_ratio_genewise=ratio(genealpha,truth_genealpha),
                dispersion_ratio_to_real_fit_MAP=ratio(alpha,real_alpha),dispersion_ratio_to_real_fit_genewise=ratio(genealpha,real_genealpha))
            results.append(z);save('pydeseq_perturbed_progress.json',dict(results=results,runtime=receipt()))
        designs.append(dict(condition=drug,dose=dose,fit_cells=idx[:N],holdout_cells=idx[N:2*N],control_template=v[:N],independent_templates=v[N:2*N],method_reference=v[2*N:3*N],truth_reference=v[3*N:4*N],truth_statistics=truth_stats,independent_diagnostics=indep_diags))
    save('pydeseq_perturbed.json',dict(status='complete',results=results,designs=designs,
        design='3 predefined high-dose compounds (Nutlin/SAHA/Dex dose_value=10); 256 fit and 256 disjoint holdout treated cells; four 64-cell pseudobulks per side. Holdout truth has an independent control reference. All method counts use the same method-reference pseudobulks. Gene axis is frozen control-only v3.',
        caveat='Recovery measures count compilation from an oracle fit-half mean, not prospective prediction. Fixed target means contain no biological replicate uncertainty. Independent templates are distinct cells, not independent donors or experiments. Dispersions belong to joint control/treated design and are not per-condition variance estimates.',runtime=receipt()))
