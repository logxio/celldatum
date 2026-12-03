from common import *
rng = np.random.default_rng(491)


def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 2:
        return [None] * 4
    boot = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(10000)])
    h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [float(np.quantile(boot, .025)), float(np.quantile(boot, .975)), float(v.mean() - h), float(v.mean() + h)]


# ---------------- pillar 2a
a = pd.read_csv(OUT / 'pillar2_nonidentity_pydeseq2_null.csv')
chk = pd.read_csv(OUT / 'pillar2_null_split_checks.csv')
piv = a.pivot(index='seed', columns='method', values='n_deg')
out2a = dict(splits=int(piv.shape[0]), checks=dict(all_c_neq_s=bool(chk.c_neq_s.all()), none_equal_pool_A=bool(~chk.celldatum_equals_pool_A.any()),
             pools_disjoint=bool(chk.pools_pairwise_disjoint.all()), changed_column_totals_mean=float(chk.changed_column_totals.mean()),
             changed_column_totals_min=int(chk.changed_column_totals.min()), changed_column_totals_max=int(chk.changed_column_totals.max()),
             frac_changed_entries_mean=float(chk.frac_changed_entries.mean()), frac_changed_entries_min=float(chk.frac_changed_entries.min()),
             frac_changed_entries_max=float(chk.frac_changed_entries.max())), methods={})
for m in piv.columns:
    v = piv[m].to_numpy(float)
    al = a[a.method == m]
    row = dict(mean=v.mean(), sd=v.std(ddof=1), median=float(np.median(v)), max=int(v.max()), min=int(v.min()),
               median_alpha_final_mean=float(al.median_alpha_final.mean()), median_alpha_final_median=float(al.median_alpha_final.median()),
               median_alpha_genewise_mean=float(al.median_alpha_genewise.mean()), ci=ci(v))
    if m != 'real_B_vs_C':
        d = v - piv['real_B_vs_C'].to_numpy(float)
        row.update(paired_diff_mean=float(d.mean()), paired_diff_sd=float(d.std(ddof=1)), paired_diff_ci=ci(d),
                   n_greater_than_real=int((d > 0).sum()), n_equal=int((d == 0).sum()), n_less_than_real=int((d < 0).sum()),
                   paired_t_p=float(stats.ttest_rel(v, piv['real_B_vs_C']).pvalue) if d.std() > 0 else None,
                   wilcoxon_p=float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else None)
    out2a['methods'][m] = row
save_json('pillar2_null_summary.json', out2a)

# ---------------- pillar 2b
b = pd.read_csv(OUT / 'pillar2_perturbed_multiseed_pydeseq2.csv')
out2b = dict(per_drug={}, pooled={})
for drug, g in list(b.groupby('drug')) + [('ALL_3_DRUGS_15_runs', b)]:
    key = out2b['pooled'] if drug.startswith('ALL') else out2b['per_drug']
    d = {}
    for m, gg in g.groupby('method'):
        d[m] = dict(n=int(len(gg)), f1_mean=float(gg.f1.mean()), f1_sd=float(gg.f1.std(ddof=1)), f1_ci=ci(gg.f1.to_numpy()),
                    cv2_ratio_mean=float(gg.cv2_ratio_median.mean()), cv2_ratio_sd=float(gg.cv2_ratio_median.std(ddof=1)), cv2_ratio_ci=ci(gg.cv2_ratio_median.to_numpy()),
                    cv2_ratio_median_across_runs=float(gg.cv2_ratio_median.median()), truth_deg_mean=float(gg.truth_deg.mean()),
                    called_mean=float((gg.tp + gg.fp).mean()))
    key[drug] = d
save_json('pillar2_perturbed_summary.json', out2b)

# ---------------- pillar 3
h = pd.read_csv(OUT / 'pillar3_hamilton_by_condition.csv')
dz = pd.read_csv(OUT / 'pillar3_deadzone_by_condition.csv')
al = pd.read_csv(OUT / 'pillar3_alpha_sensitivity_rows.csv')
hs = []
for (ds, N), g in h.groupby(['dataset', 'N']):
    hs.append(dict(dataset=ds, N=int(N), conditions=int(len(g)), genes_per_condition=int(g.genes.iloc[0]),
                   frac_flip_mass_direction_mean=g.frac_flip_mass_direction.mean(), frac_flip_mass_direction_max=g.frac_flip_mass_direction.max(),
                   max_umi_flip_mass_direction=int(g.max_umi_flip_mass_direction.max()),
                   frac_flip_quota_direction_mean=g.frac_flip_quota_direction.mean(), n_flip_quota_direction_total=int(g.n_flip_quota_direction.sum()),
                   max_umi_flip_quota_direction=int(g.max_umi_flip_quota_direction.max()),
                   frac_flip_logmean_direction_mean=g.frac_flip_logmean_direction.mean(), frac_flip_logmean_direction_max=g.frac_flip_logmean_direction.max(),
                   max_umi_flip_logmean_direction=int(g.max_umi_flip_logmean_direction.max()),
                   frac_c_equals_s_mean=g.frac_c_equals_s.mean(), frac_deadzone_snap_mean=g.frac_deadzone_snap.mean(),
                   frac_deadzone_snap_expressed_mean=g.frac_deadzone_snap_expressed.mean(), frac_deadzone_snap_expr_changed_target_mean=g.frac_deadzone_snap_expr_changed_target.mean(),
                   max_abs_c_minus_ideal=g.max_abs_c_minus_ideal.max()))
pd.DataFrame(hs).to_csv(OUT / 'pillar3_hamilton_summary.csv', index=False)
dzs = dz.groupby(['dataset', 'N', 'stratum'], sort=False).agg(
    median_control_total=('median_control_total', 'median'), onemm_floor_median=('onemm_floor_median', 'median'), onemm_floor_p90=('onemm_floor_p90', 'median'),
    departed_min_rel=('departed_min_rel', 'min'), departed_p10_rel=('departed_p10_rel', 'median'), departed_median_rel=('departed_median_rel', 'median'),
    snapped_median_rel=('snapped_median_rel', 'median'), snapped_p90_rel=('snapped_p90_rel', 'median'), snapped_max_rel=('snapped_max_rel', 'max'),
    n_snapped=('n_snapped', 'sum'), n_departed=('n_departed', 'sum')).reset_index()
dzs.to_csv(OUT / 'pillar3_deadzone_summary.csv', index=False)
asum = []
for (ds, op, sc), g in al.groupby(['dataset', 'operator', 'alpha_scale']):
    asum.append(dict(dataset=ds, operator=op, alpha_scale=sc, conditions=len(g), median_alpha=g.median_alpha.mean(),
                     **{f'{m}_{s}': float(getattr(g[m], s)()) for m in ['ed_full', 'ed_pc20', 'w1_all', 'dir_deg_f1'] for s in ['mean', 'std']},
                     row_err_max=int(g.row_err_max.max()), col_err_max=int(g.col_err_max.max()), moved_umis_mean=float(g.moved_umis.mean())))
asum = pd.DataFrame(asum)
asum.to_csv(OUT / 'pillar3_mechanics_sensitivity.csv', index=False)
pair = []
for (ds, op), g in al.groupby(['dataset', 'operator']):
    base = g[g.alpha_scale == 1.0].set_index('condition')
    for sc in [0.0, 0.5, 2.0]:
        o = g[g.alpha_scale == sc].set_index('condition')
        for m in ['ed_full', 'w1_all', 'dir_deg_f1']:
            d = (o[m] - base[m]).dropna()
            pair.append(dict(dataset=ds, operator=op, scale=sc, metric=m, mean_diff_vs_default=float(d.mean()), max_abs_diff=float(d.abs().max()),
                             n_better=int((d < 0).sum()) if m != 'dir_deg_f1' else int((d > 0).sum()), n=int(len(d))))
save_json('pillar3_summary.json', dict(hamilton=hs, deadzone=dzs.to_dict('records'), alpha=asum.to_dict('records'), alpha_paired_vs_default=pair,
                                       runtime=json.loads((OUT / 'p3_runtime.json').read_text())))
print('ok')
