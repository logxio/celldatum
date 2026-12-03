"""Aggregate Pillar 1 rows: per condition (seed-mean) -> means, SDs, medians, win counts, bootstrap CIs."""
from common import *
import glob

files = sorted(glob.glob(str(OUT / 'p1_rows_*.csv')))
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df.to_csv(OUT / 'pillar1_full2000_ablation.csv', index=False)
OPS = ['uncalibrated_nb', 'calibrated_nb', 'seqgendiff_thinning', 'template_copula_nb', 'col_exact_nb', 'celldatum_mean', 'celldatum_rank']
LOWER = ['ed_full', 'ed_pc20', 'w1_all', 'w1_low_count', 'w1_mid_count', 'w1_high_count', 'w1_top128', 'w1_rest1872',
         'row_err_mean', 'row_err_max', 'col_l1', 'coexp_frob']
HIGHER = ['coexp_spearman', 'dir_deg_f1', 'deg_f1']
rng = np.random.default_rng(49)


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return [None, None, None, None]
    boot = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(4000)])
    h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [float(np.quantile(boot, .025)), float(np.quantile(boot, .975)), float(v.mean() - h), float(v.mean() + h)]


held = df[df.kind == 'heldout']
unit = (held.groupby(['dataset', 'model', 'condition', 'truth_median_depth_g2000', 'operator'], as_index=False)
        [LOWER + HIGHER].mean())
subsets = {'adamson_all30': unit[unit.dataset == 'adamson'], 'sciplex_all28': unit[unit.dataset == 'sciplex'],
           'sciplex_viable23': unit[(unit.dataset == 'sciplex') & (unit.truth_median_depth_g2000 >= 1500)]}
summary = dict(files=[Path(f).name for f in files], metrics_lower_better=LOWER, metrics_higher_better=HIGHER, subsets={})
for sname, sub in subsets.items():
    block = dict(models={})
    for mname, msub in [('pooled_3_models', sub)] + [(m, sub[sub.model == m]) for m in ['scgen', 'pca_cfm', 'latent_ddpm']]:
        if msub.empty:
            continue
        nunits = msub.groupby(['model', 'condition']).ngroups
        stat = {}
        for op in OPS:
            o = msub[msub.operator == op]
            stat[op] = {m: dict(mean=float(o[m].mean()), sd=float(o[m].std(ddof=1)), median=float(o[m].median()), n=int(o[m].notna().sum()),
                                ci_boot_t=ci(o[m].to_numpy())) for m in LOWER + HIGHER}
        wins = {}
        for m in LOWER + HIGHER:
            if msub[m].notna().sum() == 0:
                wins[m] = dict(sole_best={op: 0 for op in OPS}, tied_best_units=0, units=0, pairwise={})
                continue
            piv = msub.pivot_table(index=['model', 'condition'], columns='operator', values=m).reindex(columns=OPS)
            if piv.isna().any().any():
                piv = piv.dropna()
            if piv.empty:
                wins[m] = dict(sole_best={op: 0 for op in OPS}, tied_best_units=0, units=0, pairwise={})
                continue
            best = piv.min(axis=1) if m in LOWER else piv.max(axis=1)
            tol = 1e-9 * np.maximum(1.0, np.abs(best))
            w = {op: int(((np.abs(piv[op] - best) <= tol) & (piv.eq(best, axis=0).sum(axis=1) == 1)).sum()) for op in OPS}
            tie_any = int((piv.sub(best, axis=0).abs().le(tol, axis=0).sum(axis=1) > 1).sum())
            pair = {}
            for ref in ['celldatum_mean', 'celldatum_rank']:
                for op in OPS:
                    if op == ref:
                        continue
                    d = (piv[ref] - piv[op]) if m in LOWER else (piv[op] - piv[ref])   # negative favours ref
                    pair[f'{ref}_beats_{op}'] = dict(ref_better=int((d < -1e-12).sum()), tie=int((d.abs() <= 1e-12).sum()),
                                                     ref_worse=int((d > 1e-12).sum()), mean_adv=float(-d.mean()), ci_boot_t=ci(-d.to_numpy()))
            wins[m] = dict(sole_best=w, tied_best_units=tie_any, units=len(piv), pairwise=pair)
        block['models'][mname] = dict(units=nunits, operators=stat, wins=wins)
    summary['subsets'][sname] = block
# null model false DEG
nul = df[df.condition.astype(str).str.startswith('__null__')]
nu = nul.groupby(['dataset', 'model', 'condition', 'operator'], as_index=False)[['false_deg', 'col_l1', 'row_err_mean']].mean()
summary['model_null_false_degs'] = {ds: {op: dict(mean=float(g.false_deg.mean()), sd=float(g.false_deg.std(ddof=1)), median=float(g.false_deg.median()),
                                                 max=float(g.false_deg.max()), n=int(len(g)), per_model={m: float(gg.false_deg.mean()) for m, gg in g.groupby('model')})
                                        for op, g in d.groupby('operator')} for ds, d in nu.groupby('dataset')}
# seqgendiff expectation check
sg = held[held.operator == 'seqgendiff_thinning']
summary['seqgendiff_expectation_check'] = dict(
    outputs=int(len(sg)), mean_z=float(sg.sgd_z_mean.mean()), sd_of_mean_z_across_outputs=float(sg.sgd_z_mean.std(ddof=1)),
    mean_gene_z_sd=float(sg.sgd_z_sd.mean()), mean_col_bias_total=float(sg.col_bias_total.mean()),
    note='z = (realized column total - c) / analytic SD under the exact thinning/Poisson law; E[z]=0, SD(z)=1 if unbiased')
rt = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(OUT / 'p1_runtime_*.json')))]
summary['runtime'] = dict(job_seconds=[r['seconds'] for r in rt], peak_rss_gib_max=max([r['peak_rss_gib'] for r in rt] or [0]))
save_json('pillar1_summary.json', summary)
print('ok', len(df), 'rows')
