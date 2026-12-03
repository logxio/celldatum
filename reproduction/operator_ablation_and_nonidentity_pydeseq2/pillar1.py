"""Pillar 1: seven count operators on the frozen 2,000 gene 5 fold generator clouds. usage: pillar1.py <adamson|sciplex> <model>"""
from common import *

DS, MODEL = sys.argv[1], sys.argv[2]
MODELS = ['scgen', 'pca_cfm', 'latent_ddpm']
DSI, MI = ['adamson', 'sciplex'].index(DS), MODELS.index(MODEL)
SEEDS = 3
N_EQ = 200
STOCH = ['uncalibrated_nb', 'calibrated_nb', 'seqgendiff_thinning', 'template_copula_nb', 'col_exact_nb']
DET = ['celldatum_mean', 'celldatum_rank']
OPS = STOCH + DET
csv_path = OUT / f'p1_rows_{DS}_{MODEL}.csv'

z = np.load(P21 / f'generative_inputs/gen_{DS}.npz')
names, cc, cells, fold = z['cond_names'], z['cell_cond'], z['cells'], z['fold']
T = z['template'].astype(np.int64)
ref = z['reference'].astype(np.int64)
rows = T.sum(1)
a_hat = alpha_hat(T)
ref_log = log_matrix(ref)
tmpl_log = log_matrix(T)
tmean = T.mean(0)
strata = dict(low=tmean < 0.1, mid=(tmean >= 0.1) & (tmean < 1.0), high=tmean >= 1.0)
top128 = np.zeros(T.shape[1], bool)
top128[np.argsort(-tmpl_log.var(0), kind='stable')[:128]] = True
top200 = np.argsort(-tmpl_log.var(0), kind='stable')[:200]
ref_mean = ref_log.mean(0)
basis = np.linalg.svd(ref_log - ref_mean, full_matrices=False)[2][:20].T
ref_eq = ref_log[np.random.default_rng(11).permutation(len(ref_log))[:N_EQ]]
iu = np.triu_indices(200, 1)


def corr_off(x):
    c = np.nan_to_num(np.corrcoef(x[:, top200], rowvar=False), nan=0.0)
    return c[iu]


def condition_context(key):
    c = int(np.flatnonzero(names == key)[0])
    truth = cells[cc == c].astype(np.int64)
    n_total = len(truth)
    depth_med = float(np.median(truth.sum(1)))
    tlog = log_matrix(truth)
    sub = np.random.default_rng(13).permutation(n_total)[:N_EQ]
    t200 = tlog[sub]
    tres = de(t200, ref_eq)
    tpc = (tlog - ref_mean) @ basis
    return dict(truth_cells=n_total, truth_median_depth_g2000=depth_med, tlog=tlog, tsorted=np.sort(tlog, 0),
                t_tt=mean_pdist(tlog, tlog), tpc=tpc, tpc_tt=mean_pdist(tpc, tpc), corr=corr_off(tlog),
                tcalled=tres['q'] < .05, tdelta=tres['delta'], n_eval=len(t200))


def score(Y, c, ctx):
    lg = log_matrix(Y)
    out = dict(row_err_mean=float(np.abs(Y.sum(1) - rows).mean()), row_err_max=int(np.abs(Y.sum(1) - rows).max()),
               col_l1=int(np.abs(Y.sum(0) - c).sum()), col_bias_total=int((Y.sum(0) - c).sum()),
               integer_min=int(Y.min()))
    pc = (lg - ref_mean) @ basis
    out['ed_full'] = 2 * mean_pdist(lg, ctx['tlog']) - mean_pdist(lg, lg) - ctx['t_tt']
    out['ed_pc20'] = 2 * mean_pdist(pc, ctx['tpc']) - mean_pdist(pc, pc) - ctx['tpc_tt']
    w = w1_genes(lg, ctx['tsorted'])
    out.update(w1_all=float(w.mean()), w1_low_count=float(w[strata['low']].mean()),
               w1_mid_count=float(w[strata['mid']].mean()), w1_high_count=float(w[strata['high']].mean()),
               w1_top128=float(w[top128].mean()), w1_rest1872=float(w[~top128].mean()))
    cp = corr_off(lg)
    out['coexp_frob'] = float(np.sqrt(np.sum((cp - ctx['corr']) ** 2) * 2 / (200 * 199)))
    out['coexp_spearman'] = float(stats.spearmanr(cp, ctx['corr'])[0]) if cp.std() > 0 else float('nan')
    sel = np.random.default_rng(7).permutation(len(lg))[:ctx['n_eval']]
    r = de(lg[sel], ref_eq)
    called = r['q'] < .05
    tp = int(np.sum(called & ctx['tcalled'] & (np.sign(r['delta']) == np.sign(ctx['tdelta']))))
    den = int(called.sum() + ctx['tcalled'].sum())
    out.update(deg_called=int(called.sum()), deg_truth=int(ctx['tcalled'].sum()), deg_f1=set_f1(called, ctx['tcalled']),
               dir_deg_f1=2 * tp / den if den else 1.0)
    return out


def outputs(cloud, ci):
    """All operator outputs (name, seed, counts) on identical target mean, template and calibrated columns."""
    target = np.clip(cloud.mean(0), 0.0, np.log1p(NORM))
    rm = realize_counts(T, target_log_mean=target)
    rr = realize_counts(T, target_log_mean=target, reference_cloud=cloud)
    c = rm.column_totals
    assert np.array_equal(c, rr.column_totals)
    yield 'celldatum_mean', 0, rm.counts, c
    yield 'celldatum_rank', 0, rr.counts, c
    for s in range(SEEDS):
        g = lambda op: np.random.default_rng([49, DSI, MI, ci, OPS.index(op), s])
        yield 'uncalibrated_nb', s, uncalibrated(T, target, g('uncalibrated_nb'), 'nb', a_hat), c
        Z = calibrated(T, c, g('calibrated_nb'), 'nb', a_hat)
        yield 'calibrated_nb', s, Z, c
        yield 'seqgendiff_thinning', s, seqgendiff(T, c, g('seqgendiff_thinning')), c
        yield 'template_copula_nb', s, template_copula(T, Z), c
        yield 'col_exact_nb', s, col_exact(Z, c, rows, g('col_exact_nb')), c


done = set()
records = []
if csv_path.exists():
    old = pd.read_csv(csv_path)
    records = old.to_dict('records')
    done = set(old.condition)
t0 = time.time()
for f in range(5):
    clouds = np.load(P21 / f'generative_predictions/{DS}_fold{f}_{MODEL}.npz')
    keys = ['__null__'] + [str(n) for n, ff in zip(names, fold) if ff == f]
    for key in keys:
        if key in done and key != '__null__':
            continue
        if key == '__null__' and f'__null__f{f}' in done:
            continue
        ci = 99 if key == '__null__' else int(np.flatnonzero(names == key)[0])
        cloud = clouds[key].astype(np.float64)
        ctx = None if key == '__null__' else condition_context(key)
        for op, s, Y, c in outputs(cloud, ci):
            base = dict(dataset=DS, model=MODEL, fold=f, condition=key if key != '__null__' else f'__null__f{f}',
                        kind='null' if key == '__null__' else 'heldout', operator=op, seed=s)
            if key == '__null__':
                lg = log_matrix(Y)
                base.update(row_err_mean=float(np.abs(Y.sum(1) - rows).mean()), col_l1=int(np.abs(Y.sum(0) - c).sum()),
                            false_deg=int((de(lg, ref_log)['q'] < .05).sum()))
            else:
                base.update(truth_cells=ctx['truth_cells'], truth_median_depth_g2000=ctx['truth_median_depth_g2000'])
                base.update(score(Y, c, ctx))
                if op == 'seqgendiff_thinning':
                    zm, zs, zn = seqgendiff_z(T, c, Y)
                    base.update(sgd_z_mean=zm, sgd_z_sd=zs, sgd_z_genes=zn)
            records.append(base)
        print(DS, MODEL, 'fold', f, key, f'{time.time() - t0:.0f}s rss {peak_rss_gib():.2f}GiB', flush=True)
        pd.DataFrame(records).to_csv(csv_path, index=False)
save_json(f'p1_runtime_{DS}_{MODEL}.json', dict(seconds=time.time() - t0, peak_rss_gib=peak_rss_gib(), rows=len(records)))
print('done', DS, MODEL, time.time() - t0, peak_rss_gib())
