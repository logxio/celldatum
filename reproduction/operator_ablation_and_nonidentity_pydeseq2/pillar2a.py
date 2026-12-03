"""Pillar 2a: 3 way disjoint non identity DMSO null. Pools A (template), B (target donor), C (DE reference), 600 cells each."""
from pyd import *

X, obs, depth, vehicle = load_sciplex()
assert len(vehicle) == 2000 and np.all(depth[vehicle] > 0)
all_dmso = int(((obs.dose == 0).to_numpy() & (depth > 0)).sum())
NP = 600
METHODS = ['real_B_vs_C', 'uncalibrated_nb', 'uncalibrated_poisson', 'uncalibrated_multinomial', 'calibrated_nb',
           'calibrated_poisson', 'calibrated_multinomial', 'seqgendiff_thinning', 'template_copula_nb', 'col_exact_nb',
           'celldatum_nb_dcdot']
csv = OUT / 'pillar2_nonidentity_pydeseq2_null.csv'
chk = OUT / 'pillar2_null_split_checks.csv'
recs = pd.read_csv(csv).to_dict('records') if csv.exists() else []
checks = pd.read_csv(chk).to_dict('records') if chk.exists() else []
doneset = {(r['seed'], r['method']) for r in recs}
t0 = time.time()
for seed in range(16):
    rng = np.random.default_rng(49000 + seed)
    v = rng.permutation(vehicle)
    A, B, C = v[:NP], v[NP:2 * NP], v[2 * NP:3 * NP]
    assert not (set(A) & set(B)) and not (set(A) & set(C)) and not (set(B) & set(C))
    TA, TB, TC = (X[i].toarray().astype(np.int64) for i in (A, B, C))
    target = log_matrix(TB).mean(0)
    cd = realize_counts(TA, target_log_mean=target)
    c, s = cd.column_totals, TA.sum(0)
    changed_cols = int(np.sum(c != s))
    assert changed_cols > 0 and not np.array_equal(cd.counts, TA)
    checks = [r for r in checks if r['seed'] != seed] + [dict(
        seed=seed, pool_size=NP, pools_pairwise_disjoint=True, c_neq_s=True, changed_column_totals=changed_cols,
        frac_changed_column_totals=changed_cols / len(c), frac_changed_entries=float(np.mean(cd.counts != TA)),
        celldatum_equals_pool_A=bool(np.array_equal(cd.counts, TA)), total_abs_column_shift=int(np.abs(c - s).sum()),
        total_mass=int(s.sum()))]
    pd.DataFrame(checks).to_csv(chk, index=False)
    ref_pb = pb(TC, np.random.default_rng(49100 + seed))
    part = np.random.default_rng(49200 + seed).permutation(NP)
    a_hat = alpha_hat(TA)
    gen = lambda k: np.random.default_rng([49, 2, seed, k])
    outs = {'real_B_vs_C': TB, 'uncalibrated_nb': uncalibrated(TA, target, gen(1), 'nb', a_hat),
            'uncalibrated_poisson': uncalibrated(TA, target, gen(2), 'poisson'),
            'uncalibrated_multinomial': uncalibrated(TA, target, gen(3), 'multinomial'),
            'calibrated_nb': None, 'calibrated_poisson': calibrated(TA, c, gen(5), 'poisson'),
            'calibrated_multinomial': calibrated(TA, c, gen(6), 'multinomial'),
            'seqgendiff_thinning': seqgendiff(TA, c, gen(7)), 'celldatum_nb_dcdot': cd.counts}
    Z = calibrated(TA, c, gen(4), 'nb', a_hat)
    outs['calibrated_nb'] = Z
    outs['template_copula_nb'] = template_copula(TA, Z)
    outs['col_exact_nb'] = col_exact(Z, c, TA.sum(1), gen(9))
    for m in METHODS:
        if (seed, m) in doneset:
            continue
        y = outs[m]
        trt = np.stack([y[ix].sum(0, dtype=np.int64) for ix in np.array_split(part, 4)])
        st, q, lfc = deseq(ref_pb, trt)
        st.update(seed=seed, method=m, pool_cells=NP, cells_per_pseudobulk=150, row_err_mean=float(np.abs(y.sum(1) - TA.sum(1)).mean()),
                  col_l1_vs_c=int(np.abs(y.sum(0) - c).sum()), all_dmso_cells_available=all_dmso)
        recs.append(st)
        pd.DataFrame(recs).to_csv(csv, index=False)
        print(seed, m, st['n_deg'], f"{st['seconds']:.1f}s", f'{time.time() - t0:.0f}s rss {peak_rss_gib():.2f}', flush=True)
save_json('p2a_runtime.json', dict(seconds=time.time() - t0, peak_rss_gib=peak_rss_gib(), eval_pool=len(vehicle), all_dmso_positive_depth=all_dmso))
