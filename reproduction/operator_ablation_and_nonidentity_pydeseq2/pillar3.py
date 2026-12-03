"""Pillar 3: Hamilton sign reversal / dead zone audit (all folds, scGen clouds) and alpha misspecification (fold 0)."""
from common import *
import celldatum._core.nb as nbmod
import celldatum.realize as rz
from celldatum._core.moments import calibrate_log1p_marginals, invert_log_mean
from celldatum._core.margins import apportion

NS = [64, 200, 400, 800]
SCALES = [0.0, 0.5, 1.0, 2.0]
N_EQ = 200
t0 = time.time()
orig_alpha = nbmod.estimate_alpha

# ------------------------------------------------------------------ 3.1 / 3.2 Hamilton audit
hrows, dz = [], []
for DS in ['adamson', 'sciplex']:
    z = np.load(P21 / f'generative_inputs/gen_{DS}.npz')
    names, fold = z['cond_names'], z['fold']
    T0 = z['template'].astype(np.int64)
    preds = {}
    for f in range(5):
        p = np.load(P21 / f'generative_predictions/{DS}_fold{f}_scgen.npz')
        for n, ff in zip(names, fold):
            if ff == f:
                preds[str(n)] = np.clip(p[str(n)].astype(np.float64).mean(0), 0.0, np.log1p(NORM))
    for N in NS:
        T = T0[:N]
        rows, cols = T.sum(1), T.sum(0)
        R = int(rows.sum())
        a = orig_alpha(T)
        ctrl_log = log_matrix(T).mean(0)
        cpm = cols / cols.sum() * 1e6
        den = np.array([invert_log_mean(y, aa, rows, NORM) for y, aa in zip(ctrl_log, a)])
        for key, target in preds.items():
            mass = calibrate_log1p_marginals(target, ctrl_log, cpm, a, rows, NORM, control_denominators=den)
            c = apportion(mass, R)
            ideal = mass / mass.sum() * R
            s = cols
            changed_mass = ~np.isclose(mass, cpm, rtol=1e-12, atol=0)
            dirA = np.sign(mass - cpm) * (changed_mass)        # direction of the calibrated continuous target (CPM scale)
            dirB = np.sign(ideal - s)                          # direction of the normalized Hamilton quota
            dirC = np.sign(target - ctrl_log)                  # direction of the predicted log1p mean
            dc = np.sign(c - s)
            flipA, flipB, flipC = (dirA * dc < 0), (dirB * dc < 0), (dirC * dc < 0)
            exp = s > 0
            rel = np.abs(ideal - s) / np.maximum(s, 1)
            snap = (c == s) & (np.abs(ideal - s) > 1e-9)
            hrows.append(dict(dataset=DS, condition=key, N=N, genes=len(s), expressed_genes=int(exp.sum()),
                              frac_flip_mass_direction=float(flipA.mean()), n_flip_mass_direction=int(flipA.sum()),
                              frac_flip_quota_direction=float(flipB.mean()), n_flip_quota_direction=int(flipB.sum()),
                              frac_flip_logmean_direction=float(flipC.mean()), n_flip_logmean_direction=int(flipC.sum()),
                              max_umi_flip_mass_direction=int(np.abs(c - s)[flipA].max()) if flipA.any() else 0,
                              max_umi_flip_quota_direction=int(np.abs(c - s)[flipB].max()) if flipB.any() else 0,
                              max_umi_flip_logmean_direction=int(np.abs(c - s)[flipC].max()) if flipC.any() else 0,
                              frac_c_equals_s=float((c == s).mean()), frac_deadzone_snap=float(snap.mean()),
                              frac_deadzone_snap_expressed=float(snap[exp].mean()), frac_deadzone_snap_expr_changed_target=float(snap[exp & (dirC != 0)].mean()),
                              max_abs_c_minus_ideal=float(np.abs(c - ideal).max()), total_abs_shift=int(np.abs(c - s).sum())))
            qs = np.quantile(s[exp], [.25, .5, .75])
            strata = np.digitize(s[exp], qs)  # 0 bottom25 ... 3 top25
            ge, ce, se, rele, snape, dir_e = ideal[exp], c[exp], s[exp], rel[exp], snap[exp], dirC[exp]
            for k, label in enumerate(['bottom25', '25-50', '50-75', 'top25']):
                m = strata == k
                dep = m & (ce != se)
                snp = m & snape
                dz.append(dict(dataset=DS, condition=key, N=N, stratum=label, genes=int(m.sum()),
                               median_control_total=float(np.median(se[m])),
                               onemm_floor_median=float(np.median(1 / se[m])), onemm_floor_p90=float(np.quantile(1 / se[m], .9)),
                               n_departed=int(dep.sum()), n_snapped=int(snp.sum()),
                               departed_min_rel=float(rele[dep].min()) if dep.any() else float('nan'),
                               departed_p10_rel=float(np.quantile(rele[dep], .1)) if dep.any() else float('nan'),
                               departed_median_rel=float(np.median(rele[dep])) if dep.any() else float('nan'),
                               snapped_median_rel=float(np.median(rele[snp])) if snp.any() else float('nan'),
                               snapped_p90_rel=float(np.quantile(rele[snp], .9)) if snp.any() else float('nan'),
                               snapped_max_rel=float(rele[snp].max()) if snp.any() else float('nan')))
        print('hamilton', DS, 'N', N, f'{time.time() - t0:.0f}s rss {peak_rss_gib():.2f}', flush=True)
pd.DataFrame(hrows).to_csv(OUT / 'pillar3_hamilton_by_condition.csv', index=False)
pd.DataFrame(dz).to_csv(OUT / 'pillar3_deadzone_by_condition.csv', index=False)

# ------------------------------------------------------------------ 3.3 alpha misspecification
arows = []
for DS in ['adamson', 'sciplex']:
    z = np.load(P21 / f'generative_inputs/gen_{DS}.npz')
    names, cc, cells, fold = z['cond_names'], z['cell_cond'], z['cells'], z['fold']
    T = z['template'].astype(np.int64)
    ref_log = log_matrix(z['reference'].astype(np.int64))
    ref_mean = ref_log.mean(0)
    basis = np.linalg.svd(ref_log - ref_mean, full_matrices=False)[2][:20].T
    ref_eq = ref_log[np.random.default_rng(11).permutation(len(ref_log))[:N_EQ]]
    clouds = np.load(P21 / f'generative_predictions/{DS}_fold0_scgen.npz')
    ctxs = {}
    for key in [str(n) for n, ff in zip(names, fold) if ff == 0]:
        c_ = int(np.flatnonzero(names == key)[0])
        truth = cells[cc == c_].astype(np.int64)
        tlog = log_matrix(truth)
        t200 = tlog[np.random.default_rng(13).permutation(len(truth))[:N_EQ]]
        tres = de(t200, ref_eq)
        tpc = (tlog - ref_mean) @ basis
        ctxs[key] = dict(tlog=tlog, tsorted=np.sort(tlog, 0), t_tt=mean_pdist(tlog, tlog), tpc=tpc, tpc_tt=mean_pdist(tpc, tpc),
                         tcalled=tres['q'] < .05, tdelta=tres['delta'], n_eval=len(t200))
    for scale in SCALES:
        nbmod.estimate_alpha = lambda x, s=scale: s * orig_alpha(x)
        rz._TEMPLATE.clear()
        for key, ctx in ctxs.items():
            cloud = clouds[key].astype(np.float64)
            target = np.clip(cloud.mean(0), 0.0, np.log1p(NORM))
            for op in ['celldatum_mean', 'celldatum_rank']:
                r = (realize_counts(T, target_log_mean=target) if op == 'celldatum_mean'
                     else realize_counts(T, target_log_mean=target, reference_cloud=cloud))
                lg = log_matrix(r.counts)
                sel = np.random.default_rng(7).permutation(len(lg))[:ctx['n_eval']]
                q = de(lg[sel], ref_eq)
                called = q['q'] < .05
                tp = int(np.sum(called & ctx['tcalled'] & (np.sign(q['delta']) == np.sign(ctx['tdelta']))))
                den = int(called.sum() + ctx['tcalled'].sum())
                pc = (lg - ref_mean) @ basis
                arows.append(dict(dataset=DS, condition=key, operator=op, alpha_scale=scale,
                                  median_alpha=r.dispersion_summary['median'], ed_full=2 * mean_pdist(lg, ctx['tlog']) - mean_pdist(lg, lg) - ctx['t_tt'],
                                  ed_pc20=2 * mean_pdist(pc, ctx['tpc']) - mean_pdist(pc, pc) - ctx['tpc_tt'],
                                  w1_all=float(w1_genes(lg, ctx['tsorted']).mean()), dir_deg_f1=2 * tp / den if den else 1.0,
                                  deg_called=int(called.sum()), deg_truth=int(ctx['tcalled'].sum()), row_err_max=r.row_depth_max_err,
                                  col_err_max=r.col_sum_max_err, moved_umis=r.diagnostics.get('moved_umis')))
            print('alpha', DS, scale, key, f'{time.time() - t0:.0f}s rss {peak_rss_gib():.2f}', flush=True)
        pd.DataFrame(arows).to_csv(OUT / 'pillar3_alpha_sensitivity_rows.csv', index=False)
nbmod.estimate_alpha = orig_alpha
save_json('p3_runtime.json', dict(seconds=time.time() - t0, peak_rss_gib=peak_rss_gib()))
