"""PyDESeq2 0.7.0 wrapper (design ~condition, Wald, BH padj<0.05) following the sci-Plex2 benchmark conventions, without per gene file output."""
from common import *
from scipy import sparse


def deseq(a, b):
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats
    counts = np.vstack([a, b])
    assert np.all(counts >= 0) and np.all(counts == np.floor(counts))
    idx = [f'c{i}' for i in range(len(a))] + [f't{i}' for i in range(len(b))]
    frame = pd.DataFrame(counts, index=idx, columns=[f'g{i}' for i in range(counts.shape[1])])
    meta = pd.DataFrame({'condition': ['control'] * len(a) + ['treated'] * len(b)}, index=idx)
    t = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        dds = DeseqDataSet(counts=frame, metadata=meta, design='~condition', n_cpus=1, quiet=True, refit_cooks=True)
        dds.deseq2()
        ds = DeseqStats(dds, contrast=['condition', 'treated', 'control'], alpha=.05, n_cpus=1, quiet=True)
        ds.summary()
    res = ds.results_df
    q = res['padj'].to_numpy(float)
    alpha = res['dispersions'].to_numpy(float) if 'dispersions' in res else dds.var['dispersions'].to_numpy(float)
    gw = dds.var['genewise_dispersions'].to_numpy(float)
    return dict(n_deg=int(np.sum(q < .05)), tested=int(np.isfinite(q).sum()), median_alpha_final=float(np.nanmedian(alpha)),
                median_alpha_genewise=float(np.nanmedian(gw)), seconds=time.time() - t), q, res['log2FoldChange'].to_numpy(float)


def pb(x, rng, k=4):
    return np.stack([x[ix].sum(0, dtype=np.int64) for ix in np.array_split(rng.permutation(len(x)), k)])


def load_sciplex():
    X = sparse.load_npz(S43 / 'sciplex_g2000_counts.npz').tocsr()
    obs = pd.read_csv(S43 / 'sciplex_obs.csv')
    depth = np.asarray(X.sum(1)).ravel()
    pools = np.load(S43 / 'sciplex_pool_indices.npz')
    return X, obs, depth, pools['eval_vehicle_pool']
