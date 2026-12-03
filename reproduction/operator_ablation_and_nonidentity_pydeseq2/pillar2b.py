"""Pillar 2b: 5 seed perturbed PyDESeq2 recovery on 3 high dose drugs (seeds re-drawn)."""
from pyd import *

X, obs, depth, vehicle = load_sciplex()
N = 256
conds = [('Nutlin', 10.0), ('SAHA', 10.0), ('Dex', 10.0)]
csv = OUT / 'pillar2_perturbed_multiseed_pydeseq2.csv'
recs = pd.read_csv(csv).to_dict('records') if csv.exists() else []
doneset = {(r['drug'], r['seed'], r['method']) for r in recs}


def f1(q, truth_q):
    p, t = q < .05, truth_q < .05
    p, t = np.nan_to_num(p), np.nan_to_num(t)
    tp, fp, fn = int(np.sum(p & t)), int(np.sum(p & ~t)), int(np.sum(~p & t))
    return (2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float('nan')), tp, fp, fn


def cv2(x):
    n = x / np.maximum(x.sum(1, keepdims=True), 1) * NORM
    m = n.mean(0)
    return n.var(0, ddof=1) / np.where(m > 0, m, np.nan) ** 2


t0 = time.time()
for ci, (drug, dose) in enumerate(conds):
    idx0 = np.flatnonzero((obs.perturbation == drug).to_numpy() & (obs.dose == dose).to_numpy() & (depth > 0))
    for seed in range(5):
        if all((drug, seed, m) in doneset for m in ['real_fit_ceiling', 'uncalibrated_nb', 'calibrated_nb', 'seqgendiff_thinning',
                                                    'template_copula_nb', 'celldatum_single_split']):
            continue
        rng = np.random.default_rng(49300 + 100 * ci + seed)
        idx, v = rng.permutation(idx0), rng.permutation(vehicle)
        fit, hold = (X[idx[:N]].toarray().astype(np.int64), X[idx[N:2 * N]].toarray().astype(np.int64))
        tmpl, reference, truth_ref = (X[v[k * N:(k + 1) * N]].toarray().astype(np.int64) for k in (0, 2, 3))
        ctrl = pb(reference, np.random.default_rng(49400 + 100 * ci + seed))
        truth_ctrl = pb(truth_ref, np.random.default_rng(49500 + 100 * ci + seed))
        _, truth_q, _ = deseq(truth_ctrl, pb(hold, np.random.default_rng(49600 + 100 * ci + seed)))
        target = log_matrix(fit).mean(0)
        cd = realize_counts(tmpl, target_log_mean=target)
        c = cd.column_totals
        a_hat = alpha_hat(tmpl)
        gen = lambda k: np.random.default_rng([49, 3, ci, seed, k])
        Z = calibrated(tmpl, c, gen(2), 'nb', a_hat)
        outs = {'real_fit_ceiling': fit, 'uncalibrated_nb': uncalibrated(tmpl, target, gen(1), 'nb', a_hat),
                'calibrated_nb': Z, 'seqgendiff_thinning': seqgendiff(tmpl, c, gen(3)),
                'template_copula_nb': template_copula(tmpl, Z), 'celldatum_single_split': cd.counts}
        cv_hold = cv2(hold)
        for m, y in outs.items():
            if (drug, seed, m) in doneset:
                continue
            st, q, _ = deseq(ctrl, pb(y, np.random.default_rng(49700 + 100 * ci + seed)))
            F, tp, fp, fn = f1(q, truth_q)
            ratio = cv2(y) / cv_hold
            ok = np.isfinite(ratio) & (ratio > 0)
            st.update(drug=drug, dose=dose, seed=seed, method=m, f1=F, tp=tp, fp=fp, fn=fn,
                      truth_deg=int(np.sum(np.nan_to_num(truth_q < .05))),
                      cv2_ratio_median=float(np.median(ratio[ok])), cv2_ratio_genes=int(ok.sum()),
                      cv2_ratio_mean_ge05=float(np.median(ratio[ok & (hold.mean(0) >= .5)])) if np.any(ok & (hold.mean(0) >= .5)) else float('nan'))
            recs.append(st)
            pd.DataFrame(recs).to_csv(csv, index=False)
            print(drug, seed, m, f'F1={F:.3f}', f'cv2r={st["cv2_ratio_median"]:.3f}', f'{time.time() - t0:.0f}s rss {peak_rss_gib():.2f}', flush=True)
save_json('p2b_runtime.json', dict(seconds=time.time() - t0, peak_rss_gib=peak_rss_gib()))
