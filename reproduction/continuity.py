from common import *
from celldatum.realize import realize_counts
from celldatum._core.moments import calibrate_log1p_marginals
from celldatum._core.nb import estimate_alpha
from celldatum._core.margins import apportion
x,genes,source=h1();base=logmat(x);s=base.mean(0);rows=x.sum(1);cols=x.sum(0);alpha=estimate_alpha(x)
np.savez_compressed(HERE/'h1_control_axis.npz',counts=x,genes=genes,source_indices=source['selected_indices'])
epss=[0,1e-7,1e-6,1e-5,1e-4,1e-3,5e-3,1e-2,2e-2,5e-2]
rowsout=[]
for noise in ['gaussian','uniform']:
    rng=np.random.default_rng(4311)
    direction=rng.normal(size=len(s)) if noise=='gaussian' else rng.uniform(-np.sqrt(3),np.sqrt(3),size=len(s))
    direction/=np.sqrt(np.mean(direction**2))
    for eps in epss:
        target=np.maximum(s+eps*direction,0)
        assert eps==0 or not np.array_equal(target,s)
        t=time.time();r=realize_counts(x,target_log_mean=target)
        mass=calibrate_log1p_marginals(target,s,cols/x.sum()*1e6,alpha,rows,1e4)
        out=random_routes(x,target,np.random.default_rng(4312),r.column_totals);out['celldatum']=r.counts
        records=[]
        for method,y in out.items():
            lg=logmat(y)
            # A paired-template distribution diagnostic, not an independent biological Type-I test.
            p=stats.mannwhitneyu(lg,base,axis=0,alternative='two-sided',method='asymptotic').pvalue
            q=stats.false_discovery_control(np.nan_to_num(p,nan=1))
            energy=2*cdist(lg,base).mean()-cdist(lg,lg).mean()-cdist(base,base).mean()
            row=dict(noise=noise,eps=eps,method=method,near_null_deg=int(np.sum(q<.05)),energy_distance=float(energy),
                     mean_log_L1_to_requested=float(np.abs(lg.mean(0)-target).mean()),mean_log_L1_to_null=float(np.abs(lg.mean(0)-s).mean()),
                     count_entry_mean_abs_delta=float(np.abs(y-x).mean()),count_changed_fraction=float(np.mean(y!=x)),
                     row_L1=int(np.abs(y.sum(1)-rows).sum()),column_L1=int(np.abs(y.sum(0)-r.column_totals).sum()),
                     requested_log_rms=float(np.sqrt(np.mean((target-s)**2))),input_exact_null=bool(np.array_equal(target,s)),
                     apportioned_columns_equal_null=bool(np.array_equal(r.column_totals,cols)),
                     continuous_mass_L1_to_null=float(np.abs(mass-mass.sum()*cols/cols.sum()).sum()/mass.sum()),
                     emitter_identity=bool(r.diagnostics['null_identity']) if method=='celldatum' else None)
            rowsout.append(row);records.append(row)
        save(f'continuity_{noise}_{eps:g}.json',dict(rows=records,compile_seconds=time.time()-t))
        print(noise,eps,'cd energy',records[-1]['energy_distance'],'cd count delta',records[-1]['count_entry_mean_abs_delta'],round(time.time()-t,2),flush=True)
pd.DataFrame(rowsout).to_csv(HERE/'continuity_rows.csv',index=False)
save('near_null_continuity_audit.json',dict(status='complete',source=source,template_shape=x.shape,normalization='log1p(1e4 counts / selected-2000-gene cell depth)',
    design='One real H1 400-cell control template; RMS-normalized fixed Gaussian/uniform directions; common RNG across epsilon; epsilon-positive input is never exactly s. Additional 1e-7..1e-5 values audit the integer-resolution limit.',
    test='two-sided Mann-Whitney U per gene, BH padj<0.05; generated vs original SAME template; diagnostic discovery counts, not calibrated independent biological false-positive rates',
    energy='V-statistic energy distance on normalized log-expression, Euclidean distance: 2 E||X-Y|| - E||X-Xprime|| - E||Y-Yprime||; includes diagonal',
    interpretation='Integer output is piecewise constant and cannot be literally smooth; continuous calibrated mass and finite-cell error scaling must be distinguished from integer quantization. Random samplers include both naive expm1 and matched calibrated intensity controls.',
    epsilons=epss,results=rowsout,runtime=receipt()))
