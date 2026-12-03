"""Fold-local physical anchors, epistasis/capacity bridges, and nested TabPFN-2 residual stacking."""
from concurrent.futures import ThreadPoolExecutor
import gc
import os
import sys
import time
import numpy as np
from scipy.optimize import minimize, minimize_scalar


def members(target):
    return tuple(sorted(set(t for t in str(target).replace('_', '+').split('+')
                            if t.lower() not in ('ctrl', 'control', 'ntc', ''))))


def _svd_factors(matrix, rank):
    """Deterministic truncated SVD using pure NumPy/SciPy without randomized drift."""
    matrix = np.asarray(matrix, dtype=float)
    rank = min(int(rank), min(matrix.shape) - 1)
    if rank < 1:
        return np.zeros((len(matrix), 0)), np.zeros((0, matrix.shape[1]))
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    # Canonicalize column signs so factors are platform-invariant.
    signs = np.where(u[np.argmax(np.abs(u[:, :rank]), axis=0), np.arange(rank)] >= 0, 1.0, -1.0)
    u = u[:, :rank] * signs[None, :]
    vt = vt[:rank, :] * signs[:, None]
    return u * s[:rank], vt


def _families(gene, family_by_gene):
    value = (family_by_gene or {}).get(gene, ())
    return {str(value)} if isinstance(value, (str, int, np.integer)) else set(map(str, value))


def _family_inverted_index(mapping):
    inv = {}
    for g in mapping:
        for f in _families(g, mapping):
            inv.setdefault(f, set()).add(g)
    return inv


def family_closure(genes, family_by_gene=None, _inv=None):
    """Connected closure handles genes assigned to more than one HGNC family."""
    result = set(genes)
    mapping = family_by_gene or {}
    if not mapping or not result:
        return result
    inv = _family_inverted_index(mapping) if _inv is None else _inv
    seen_fams = set()
    frontier = set(result)
    while frontier:
        new_fams = set()
        for g in frontier:
            new_fams.update(_families(g, mapping))
        new_fams -= seen_fams
        if not new_fams:
            break
        seen_fams.update(new_fams)
        added = set()
        for f in new_fams:
            added.update(inv.get(f, ()))
        frontier = added - result
        result.update(frontier)
    return result


def connected_family_groups(targets, family_by_gene=None):
    """Group connected HGNC families and perturbations sharing any member gene."""
    targets = list(targets)
    parent = list(range(len(targets)))
    inv = _family_inverted_index(family_by_gene) if family_by_gene else {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for i, target in enumerate(targets):
        keys = set()
        for g in family_closure(members(target), family_by_gene, _inv=inv):
            keys.add(('gene', g))
        for key in keys:
            if key in owner:
                parent[root(i)] = root(owner[key])
            else:
                owner[key] = i
    return np.asarray([str(root(i)) for i in range(len(targets))])


def mask_cross_context(embedding, forbidden_genes, response_genes=None):
    """Zero held-out target rows and held-out family response channels."""
    if embedding is None:
        return None
    forbidden = set(forbidden_genes)
    mask = None if response_genes is None else np.isin(response_genes, list(forbidden))
    result = {}
    for target, value in embedding.items():
        v = np.asarray(value, dtype=float).copy()
        if v.ndim != 1 or (mask is not None and len(v) != len(mask)):
            raise ValueError('Cross-context response axis mismatch')
        if set(members(target)) & forbidden:
            v[:] = 0
        if mask is not None:
            v[mask] = 0
        result[target] = v
    return result


def solve_y_axb(y, a, b, penalty=.1, gram_b=None):
    """Official two-sided ridge in genes by conditions orientation."""
    center = y.mean(1, keepdims=True)
    left = np.linalg.solve(a.T @ a + penalty * np.eye(a.shape[1]), a.T @ (y - center))
    if b.shape[0] > b.shape[1]:
        gb = b.T @ b if gram_b is None else gram_b
        k = np.linalg.solve(gb + penalty * np.eye(b.shape[1]), left.T).T @ b.T
    else:
        gb = b @ b.T if gram_b is None else gram_b
        k = np.linalg.solve(gb + penalty * np.eye(b.shape[0]), (left @ b.T).T).T
    return k, center


def _diag_mask(targets, genes):
    """Boolean mask identifying cis on-target coordinates (i, g) for g in members(target_i)."""
    g2c = {g: j for j, g in enumerate(genes)}
    mask = np.zeros((len(targets), len(genes)), dtype=bool)
    for i, t in enumerate(targets):
        for g in members(t):
            col = g2c.get(g)
            if col is not None:
                mask[i, col] = True
    return mask


def _fit_cis_operator(base_oof, cis_oof, y, diag_mask, ridge=0.05):
    """Fit bounded 2-parameter cis diagonal operator anchored at identity (1, 0)."""
    if cis_oof is None or diag_mask is None or not np.any(diag_mask):
        return 1.0, 0.0
    b = np.asarray(base_oof, dtype=float)[diag_mask]
    c = np.asarray(cis_oof, dtype=float)[diag_mask]
    t = np.asarray(y, dtype=float)[diag_mask]
    if len(t) < 5 or float(np.dot(c, c)) < 1e-10:
        return 1.0, 0.0
    scale = max(float(np.mean(t * t)), 1e-6)
    lam = ridge * len(t) * scale
    x = np.column_stack([b, c])
    a_mat = x.T @ x + lam * np.eye(2)
    rhs = x.T @ t + np.array([lam, 0.0])
    # Exact 2D bounded convex QP over [0, 1.5] x [0, 1.5].
    res = minimize(
        lambda ab: 0.5 * (ab @ a_mat @ ab) - rhs @ ab,
        np.array([0.5, 0.5]),
        jac=lambda ab: a_mat @ ab - rhs,
        method='L-BFGS-B',
        bounds=[(0.0, 1.5), (0.0, 1.5)],
    )
    if not res.success:
        return 1.0, 0.0
    return float(res.x[0]), float(res.x[1])


def _apply_cis_operator(trans_pred, cis_prior, diag_mask, params):
    """Compose orthogonal trans network prediction with cis diagonal operator."""
    out = np.asarray(trans_pred, dtype=float).copy()
    if cis_prior is None or diag_mask is None or not np.any(diag_mask):
        return out
    alpha_b, alpha_c = params
    if alpha_b == 1.0 and alpha_c == 0.0:
        return out
    out[diag_mask] = alpha_b * out[diag_mask] + alpha_c * np.asarray(cis_prior, dtype=float)[diag_mask]
    return out


def _fit_stratified_cis_operator(base_oof, cis_oof, y, diag_mask, seen_mask, ridge=0.05):
    """Fit support-stratified cis diagonal operators for source-seen vs source-unseen targets."""
    global_p = _fit_cis_operator(base_oof, cis_oof, y, diag_mask, ridge=ridge)
    if seen_mask is None or diag_mask is None:
        return global_p, None
    seen_mask = np.asarray(seen_mask, dtype=bool)
    d_seen = diag_mask & seen_mask[:, None]
    d_unseen = diag_mask & (~seen_mask)[:, None]
    if int(np.sum(d_seen)) >= 5 and int(np.sum(d_unseen)) >= 5:
        p_seen = _fit_cis_operator(base_oof, cis_oof, y, d_seen, ridge=ridge)
        p_unseen = _fit_cis_operator(base_oof, cis_oof, y, d_unseen, ridge=ridge)
        return global_p, (p_seen, p_unseen)
    return global_p, None


def _apply_stratified_cis_operator(trans_pred, cis_prior, diag_mask, seen_mask, global_p, pair_p):
    """Apply support-stratified cis diagonal operator without cross-stratum collinearity."""
    if pair_p is None or seen_mask is None or diag_mask is None:
        return _apply_cis_operator(trans_pred, cis_prior, diag_mask, global_p)
    seen_mask = np.asarray(seen_mask, dtype=bool)
    out = _apply_cis_operator(trans_pred, cis_prior, diag_mask & seen_mask[:, None], pair_p[0])
    return _apply_cis_operator(out, cis_prior, diag_mask & (~seen_mask)[:, None], pair_p[1])


def simplex_gate(oof, y, regularization=1e-6, mask=None):
    n = oof.shape[-1]
    if mask is not None:
        keep = np.asarray(mask, dtype=bool).ravel()
        if not np.any(keep):
            keep = np.ones(y.size, dtype=bool)
        flat = oof.reshape(-1, n)[keep]
        yr = y.ravel()[keep]
    else:
        flat = oof.reshape(-1, n)
        yr = y.ravel()
    scale = max(float(np.mean(yr * yr)), 1e-12)
    denom = max(float(yr.size), 1.0) * scale
    gram = (flat.T @ flat) / denom
    rhs = (flat.T @ yr) / denom
    result = minimize(lambda w: w @ gram @ w - 2 * w @ rhs + regularization * (w @ w),
                      np.ones(n) / n,
                      jac=lambda w: 2 * gram @ w - 2 * rhs + 2 * regularization * w,
                      method='SLSQP', bounds=[(0., 1.)] * n,
                      constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1.,
                                   'jac': lambda w: np.ones(n)},
                      options={'ftol': 1e-12, 'maxiter': 1000})
    if not result.success:
        raise RuntimeError(result.message)
    w = np.maximum(result.x, 0)
    return w / w.sum()


def _stratified_gate(oof, y, train_targets, test_targets, mask=None):
    """Fit separate simplex weights for double vs single perturbations when sufficient rows exist."""
    tr_cards = np.array([len(members(t)) for t in train_targets])
    te_cards = np.array([len(members(t)) for t in test_targets])
    w_global = simplex_gate(oof, y, mask=mask)
    if len(set(te_cards)) == 1 and te_cards[0] == 2 and np.sum(tr_cards == 2) >= 12:
        m2 = None if mask is None else mask[tr_cards == 2]
        w_dbl = simplex_gate(oof[tr_cards == 2], y[tr_cards == 2], mask=m2)
        return oof @ w_dbl, w_dbl, None
    if len(set(te_cards)) > 1 and np.sum(tr_cards == 2) >= 12 and np.sum(tr_cards == 1) >= 12:
        m1 = None if mask is None else mask[tr_cards == 1]
        m2 = None if mask is None else mask[tr_cards == 2]
        w1 = simplex_gate(oof[tr_cards == 1], y[tr_cards == 1], mask=m1)
        w2 = simplex_gate(oof[tr_cards == 2], y[tr_cards == 2], mask=m2)
        blended_oof = np.where((tr_cards == 2)[:, None], oof @ w2, oof @ w1)
        return blended_oof, w_global, (w1, w2)
    return oof @ w_global, w_global, None


def _apply_gate(predicted, test_targets, w_global, pair_weights):
    if pair_weights is None:
        return predicted @ w_global
    w1, w2 = pair_weights
    te_cards = np.array([len(members(t)) for t in test_targets])
    return np.where((te_cards == 2)[:, None], predicted @ w2, predicted @ w1)


class ControlFeatures:
    """Fit only NTC counts and fixed pretrained protein embeddings, never outcomes."""
    def __init__(self, ntc_counts=None, ntc_genes=None, response_genes=None, fm=None,
                 normalization=1e4, denominator='all_genes'):
        self.stats, self.coexpr, self.protein = {}, None, {}
        self.response_baseline = None
        self.response_corr_factor = None
        self.response_centered = None
        self.response_col_ss = None
        self.response_median_ss = 1.0
        self.response_index = {}
        if response_genes is not None:
            self.response_index = {g: i for i, g in enumerate(response_genes)}
        if ntc_counts is not None:
            x = ntc_counts.toarray() if hasattr(ntc_counts, 'toarray') else np.asarray(ntc_counts)
            x = np.asarray(x, dtype=float)
            if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] != len(ntc_genes):
                raise ValueError('NTC counts and gene axis mismatch')
            if not np.isfinite(x).all() or (x < 0).any():
                raise ValueError('NTC counts must be finite and nonnegative')
            genes = list(ntc_genes)
            index = {g: i for i, g in enumerate(genes)}
            mu, var = x.mean(0), x.var(0, ddof=1)
            detection = (x > 0).mean(0)
            alpha = np.divide(np.maximum(var - mu, 0), mu * mu, out=np.zeros_like(mu), where=mu > 0)
            centered = x - x.mean(0)
            norm = np.linalg.norm(centered, axis=0)
            standardized = np.divide(centered, norm, out=np.zeros_like(centered), where=norm > 0)
            hvg = np.argsort(-var, kind='stable')[:min(64, len(genes))]
            hub = np.linalg.norm(standardized.T @ standardized[:, hvg], axis=1)
            response_axis = list(genes if response_genes is None else response_genes)
            shared = [index[g] for g in response_axis if g in index]
            if not shared:
                raise ValueError('No shared NTC response genes')
            c = standardized[:, shared]
            eig, vec = np.linalg.eigh(c @ c.T)
            factor = vec * np.sqrt(np.maximum(eig, 0))[None, :]
            embedding = standardized.T @ factor
            self.coexpr = {g: embedding[i] for i, g in enumerate(genes)}
            self.stats = {g: np.array([np.log1p(mu[i]), detection[i], alpha[i], hub[i]])
                          for i, g in enumerate(genes)}
            # Compute log1p baseline and standardized NTC matrix on exact response_axis for physical propagation.
            resp_present = np.array([g in index for g in response_axis], dtype=bool)
            if np.all(resp_present):
                r_ix = np.array([index[g] for g in response_axis])
                depth = x[:, r_ix].sum(1, keepdims=True) if denominator == 'hvg2000' else x.sum(1, keepdims=True)
                logged = np.log1p(x[:, r_ix] / np.maximum(depth, 1.0) * float(normalization))
                self.response_baseline = logged.mean(0)
                lc = logged - self.response_baseline
                self.response_centered = lc
                col_ss = np.sum(lc * lc, axis=0)
                self.response_col_ss = col_ss
                pos_ss = col_ss[col_ss > 1e-8]
                self.response_median_ss = float(np.median(pos_ss)) if len(pos_ss) else 1.0
                lnorm = np.sqrt(col_ss)
                self.response_std_matrix = np.divide(lc, np.maximum(lnorm, 1e-8),
                                                     out=np.zeros_like(lc), where=lnorm > 1e-8)
        if fm:
            names = sorted(fm)
            embedding = np.asarray([fm[g] for g in names], dtype=float)
            if embedding.ndim != 2 or not np.isfinite(embedding).all():
                raise ValueError('Protein embedding must be finite and rectangular')
            coords, _ = _svd_factors(embedding - embedding.mean(0), 8)
            coords = np.pad(coords, ((0, 0), (0, max(0, 8 - coords.shape[1]))))[:, :8]
            self.protein = {g: np.r_[np.linalg.norm(embedding[i]), coords[i]]
                            for i, g in enumerate(names)}

    def features(self, targets, anchors, xctx=None):
        """Singleton values are read only from the current fold's training model."""
        result = []
        for target in targets:
            gs = members(target)
            if len(gs) not in (1, 2):
                raise ValueError('Expected one or two perturbation genes')
            stats = [self.stats.get(g, np.zeros(4)) for g in gs]
            protein = [self.protein.get(g, np.zeros(9)) for g in gs]
            cross_norm = sum(np.linalg.norm((xctx or {}).get(g, np.zeros(1))) for g in gs)
            common = np.r_[np.sum(stats, axis=0), np.sum(protein, axis=0), cross_norm]
            vectors = anchors.single_vectors(gs)
            norms = np.linalg.norm(vectors, axis=1)
            if len(gs) == 2:
                a, b = vectors
                saturation = [norms.sum(), abs(norms[0] - norms[1]), np.linalg.norm(a + b),
                              float(a @ b / max(norms.prod(), 1e-12)), np.linalg.norm(a * b),
                              np.max(np.abs(a + b)), sum(g in anchors.single for g in gs)]
                baseline = np.r_[stats[0][:3], stats[1][:3]]
            else:
                saturation = [norms[0], 0, norms[0], 0, 0, np.max(np.abs(vectors[0])),
                              int(gs[0] in anchors.single)]
                baseline = np.r_[stats[0][:3], np.zeros(3)]
            result.append(np.r_[len(gs), common, saturation, baseline])
        return np.asarray(result)


class Anchors:
    def __init__(self, genes, fm=None, xctx=None, coexpr=None, include_additive=None, controls=None):
        self.genes, self.fm, self.xctx, self.coexpr = list(genes), fm, xctx, coexpr
        self.include_additive = include_additive
        self.controls = controls
        self.gene_to_col = {g: i for i, g in enumerate(self.genes)}

    @staticmethod
    def features(targets, emb):
        width = len(next(iter(emb.values())))
        return np.array([sum((np.asarray(emb[g]) for g in members(t) if g in emb),
                             np.zeros(width)) for t in targets])

    def fit(self, targets, y):
        self.targets, self.y = list(targets), np.asarray(y, dtype=float)
        if self.y.ndim != 2 or len(self.y) != len(self.targets) or self.y.shape[1] != len(self.genes):
            raise ValueError('Training response axis mismatch')
        if min(self.y.shape) < 2 or not np.isfinite(self.y).all():
            raise ValueError('At least two finite training rows and response genes required')
        self.single = {members(t)[0]: self.y[i] for i, t in enumerate(targets) if len(members(t)) == 1}
        centered = self.y.T - self.y.T.mean(0)
        max_rk = min(64, min(self.y.shape) - 1)
        u_full, _ = _svd_factors(centered, max_rk)
        r_lo = max(1, min(12, max_rk))
        r_mid = max(1, min(32, max_rk))
        r_hi = max(1, min(64, max_rk))
        self.a = u_full[:, :r_mid]
        self.self_emb = dict(zip(self.genes, self.a))
        self.models, self.kernel_models = [], []
        # Fixed-slot multi-rank self-trained LPM ensures constant anchor count across all fold sizes.
        for tag, rk, pens in [('lpm_self', r_mid, [.1, 1., 10., 50.]),
                              ('lpm_self_rlo', r_lo, [1., 10.]),
                              ('lpm_self_rhi', r_hi, [1., 10.])]:
            a_rk = u_full[:, :rk]
            emb_rk = dict(zip(self.genes, a_rk))
            b = self.features(targets, emb_rk).T
            for penalty in pens:
                k, center = solve_y_axb(self.y.T, a_rk, b, penalty)
                self.models.append((tag, penalty, a_rk, emb_rk, k, center))
        for name, emb in [('lpm_fm', self.fm), ('xctx', self.xctx)]:
            if emb is None:
                continue
            b = self.features(targets, emb).T
            gb = b.T @ b if b.shape[0] > b.shape[1] else b @ b.T
            for tag, rk in [(name, r_mid), (f'{name}_rhi', r_hi)]:
                a_rk = u_full[:, :rk]
                for penalty in [.1, 1., 10., 50.]:
                    k, center = solve_y_axb(self.y.T, a_rk, b, penalty, gram_b=gb)
                    self.models.append((tag, penalty, a_rk, emb, k, center))
        if self.coexpr is not None:
            x = self.features(targets, self.coexpr)
            scale = max(float(np.mean(np.sum(x * x, axis=1))), 1e-12)
            x = x / np.sqrt(scale)
            center = self.y.mean(0)
            for penalty in [1., 10., 50.]:
                alpha = np.linalg.solve(x @ x.T + penalty * np.eye(len(x)), self.y - center)
                self.kernel_models.append((penalty, x, alpha, center, scale))
        # Fit cosine buffering beta >= 0 and per-gene same-sign saturation gamma >= 0 on training doubles.
        self.buffering_beta = 0.25
        self.saturation_gamma = 0.20
        dbl_ix = [i for i, t in enumerate(self.targets) if len(members(t)) == 2]
        if len(dbl_ix) >= 5:
            vs = [self.single_vectors(members(self.targets[i])) for i in dbl_ix]
            coss = np.array([max(0.0, float(v[0] @ v[1] / max(np.linalg.norm(v[0]) * np.linalg.norm(v[1]), 1e-12)))
                             for v in vs])
            sums = np.array([v.sum(0) for v in vs])
            yd = self.y[dbl_ix]
            opt = minimize_scalar(lambda b: float(np.mean((yd - sums / (1.0 + b * coss[:, None])) ** 2)),
                                  bounds=(0.0, 2.5), method='bounded')
            if opt.success:
                self.buffering_beta = float(opt.x)
            ov = np.array([np.where(v[0] * v[1] > 0.0, np.sign(v[0]) * np.minimum(np.abs(v[0]), np.abs(v[1])), 0.0)
                           for v in vs])
            denom = float(np.sum(ov * ov))
            if denom > 1e-10:
                self.saturation_gamma = float(np.clip(np.sum((sums - yd) * ov) / denom, 0.0, 1.5))
        # Fit zero-overlap on-target CRISPRi knockdown retention ratio on training targets.
        self.ontarget_rho = 0.20
        if self.controls is not None and self.controls.response_baseline is not None:
            b0 = self.controls.response_baseline
            rhos = []
            for i, t in enumerate(self.targets):
                gs = members(t)
                if len(gs) == 1 and gs[0] in self.gene_to_col:
                    col = self.gene_to_col[gs[0]]
                    if b0[col] > 0.15:
                        y_val = max(0.0, b0[col] + self.y[i, col])
                        rhos.append(np.clip(np.expm1(y_val) / max(np.expm1(b0[col]), 1e-4), 0.0, 1.2))
            if len(rhos) >= 5:
                self.ontarget_rho = float(np.median(rhos))
        return self

    def single_vectors(self, genes):
        fm_models = [m for m in self.models if m[0].startswith('lpm_fm')]
        model = next((m for m in fm_models if m[1] == 1.0), fm_models[0] if fm_models else self.models[0])
        _, _, a_rk, emb, k, center = model
        missing = [g for g in genes if g not in self.single]
        fb_map = {}
        if missing:
            fb = (a_rk @ (k @ self.features(missing, emb).T) + center).T
            fb_map = dict(zip(missing, fb))
        return np.asarray([self.single[g] if g in self.single else fb_map[g] for g in genes])

    def predict(self, targets):
        out, names = [], []
        # Always include zero_baseline so simplex_gate achieves exact James-Stein shrinkage!
        out.append(np.zeros((len(targets), self.y.shape[1])))
        names.append('zero_baseline')
        out.append(np.broadcast_to(self.y.mean(0), (len(targets), self.y.shape[1])).copy())
        names.append('mean')
        additive = self.include_additive
        if additive is None:
            additive = any(len(members(t)) > 1 for t in self.targets)
        if additive:
            add_mat, buf_mat, sat_mat, env_mat, sub_mat = [], [], [], [], []
            for t in targets:
                v = self.single_vectors(members(t))
                s_vec = v.sum(0)
                add_mat.append(s_vec)
                if len(v) == 2:
                    cs = max(0.0, float(v[0] @ v[1] / max(np.linalg.norm(v[0]) * np.linalg.norm(v[1]), 1e-12)))
                    buf_mat.append(s_vec / (1.0 + self.buffering_beta * cs))
                    ov = np.where(v[0] * v[1] > 0.0, np.sign(v[0]) * np.minimum(np.abs(v[0]), np.abs(v[1])), 0.0)
                    sat_mat.append(s_vec - self.saturation_gamma * ov)
                    env_mat.append(np.where(np.abs(v[0]) >= np.abs(v[1]), v[0], v[1]))
                    nrm = np.sqrt(np.sum(v[0] ** 2) + np.sum(v[1] ** 2)) / max(np.linalg.norm(s_vec), 1e-12)
                    sub_mat.append(s_vec * min(1.0, nrm))
                else:
                    buf_mat.append(s_vec)
                    sat_mat.append(s_vec)
                    env_mat.append(s_vec)
                    sub_mat.append(s_vec)
            out.extend([np.asarray(add_mat), np.asarray(buf_mat), np.asarray(sat_mat),
                        np.asarray(env_mat), np.asarray(sub_mat)])
            names.extend(['additive', 'buffering_additive', 'gene_saturating_add',
                          'epistasis_envelope', 'subadditive_l2'])
        # First-order NTC coexpression trans propagation anchor; cis on-target operator is orthogonalized separately.
        if self.controls is not None and self.controls.response_baseline is not None:
            b0 = self.controls.response_baseline
            lc = self.controls.response_centered
            col_ss = self.controls.response_col_ss
            reg_ss = 0.5 * self.controls.response_median_ss
            coexpr_prop = np.zeros((len(targets), self.y.shape[1]))
            for i, t in enumerate(targets):
                for g in members(t):
                    if g in self.gene_to_col:
                        col = self.gene_to_col[g]
                        new_val = np.log1p(self.ontarget_rho * np.expm1(max(b0[col], 0.0)))
                        dg = new_val - b0[col]
                        if lc is not None and col_ss is not None and col_ss[col] > 1e-8:
                            slope = (lc[:, col] @ lc) / (col_ss[col] + reg_ss)
                            prop = dg * slope
                            prop[col] = dg
                            coexpr_prop[i] += prop
                        else:
                            coexpr_prop[i, col] += dg
            out.append(coexpr_prop)
            names.append('ntc_coexpr_prop')
        for name, penalty, a_rk, emb, k, center in self.models:
            prefix = 'lpm_self' if name.startswith('lpm_self') else name
            out.append((a_rk @ (k @ self.features(targets, emb).T) + center).T)
            names.append(prefix + ':' + name + ':' + str(penalty) if prefix != name else name + ':' + str(penalty))
        for penalty, train, alpha, center, scale in self.kernel_models:
            x = self.features(targets, self.coexpr) / np.sqrt(scale)
            out.append((x @ train.T) @ alpha + center)
            names.append('gears_coexpr:' + str(penalty))
        return np.stack(out, axis=-1), names

    def cis_prior(self, targets):
        """Physical cis on-target knockdown prior matrix (nonzero only on target-gene diagonal entries)."""
        if self.controls is None or self.controls.response_baseline is None:
            return None
        b0 = self.controls.response_baseline
        cis = np.zeros((len(targets), self.y.shape[1]))
        for i, t in enumerate(targets):
            for g in members(t):
                col = self.gene_to_col.get(g)
                if col is not None:
                    new_val = np.log1p(self.ontarget_rho * np.expm1(max(b0[col], 0.0)))
                    cis[i, col] += new_val - b0[col]
        return cis


def compact_features(anchors, target_features):
    norms = np.linalg.norm(anchors, axis=1)
    disagreement = np.linalg.norm(anchors - anchors.mean(-1)[:, :, None], axis=1)
    return np.column_stack([target_features, norms, disagreement])


class Residuals:
    """Device-adaptive TabPFN-2 model per SVD component, never stacked component rows."""
    def __init__(self, n_estimators=4, max_train=2048, max_components=16,
                 tabpfn_factory=None, gbdt_factory=None):
        self.n_estimators, self.max_train, self.max_components = n_estimators, max_train, max_components
        self.tabpfn_factory, self.gbdt_factory = tabpfn_factory, gbdt_factory

    def fit(self, x, residual):
        started = time.monotonic()
        x, residual = np.asarray(x, dtype=float), np.asarray(residual, dtype=float)
        rank = min(self.max_components, min(residual.shape) - 1)
        if rank < 1 or len(x) != len(residual):
            raise ValueError('Residual fit requires matching rows and at least rank one')
        if self.gbdt_factory is None:
            from lightgbm import LGBMRegressor
            self.gbdt_factory = LGBMRegressor
        if self.tabpfn_factory is None:
            from tabpfn import TabPFNRegressor
            from tabpfn.constants import ModelVersion
            self.tabpfn_factory = lambda **kw: TabPFNRegressor.create_default_for_version(ModelVersion('v2'), **kw)
        z, vt = _svd_factors(residual, rank)
        self.vt = vt
        self.models = []
        for seed in range(5):
            ix = np.random.default_rng(seed).integers(0, len(x), len(x))
            bag = []
            for j in range(rank):
                model = self.gbdt_factory(n_estimators=80, num_leaves=7, n_jobs=1,
                                          verbosity=-1, random_state=seed)
                model.fit(x[ix], z[ix, j])
                bag.append(model)
            self.models.append(bag)
        try:
            import torch
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        except ImportError:
            self.device = 'cpu'
        self.workers = min(rank, 4, os.cpu_count() or 1) if sys.platform == 'linux' and self.device == 'cpu' else 1
        max_train = min(self.max_train, 512) if self.device == 'cpu' else self.max_train
        self.k = rank
        ix = (np.sort(np.random.default_rng(0).choice(len(x), max_train, replace=False))
              if len(x) > max_train else np.arange(len(x)))
        self.tabpfn_x, self.tabpfn_z = x[ix].copy(), z[ix].copy()
        self.audit = {'components': rank, 'tabpfn_rows_per_component': len(ix),
                      'training_rows': len(x), 'gbdt_bags': 5, 'tabpfn_version': 'v2',
                      'tabpfn_device': self.device, 'fit_seconds': time.monotonic() - started,
                      'tabpfn_component_fits': 0, 'peak_live_tabpfn_models': self.workers}
        return self

    def predict(self, x):
        started = time.monotonic()
        x = np.asarray(x, dtype=float)
        if self.device == 'cpu':
            try:
                import torch
                torch.set_num_threads(max(1, min(4, (os.cpu_count() or 1) // max(1, self.workers)))
                                      if sys.platform == 'linux' else 1)
            except ImportError:
                pass

        def component(j):
            options = dict(device=self.device, n_estimators=self.n_estimators, random_state=0,
                           fit_mode='low_memory')
            if len(self.tabpfn_x) > 1000:
                options['ignore_pretraining_limits'] = True
            teacher = self.tabpfn_factory(**options)
            teacher.fit(self.tabpfn_x, self.tabpfn_z[:, j])
            result = np.asarray(teacher.predict(x))
            del teacher
            return result

        if self.workers > 1:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                columns = list(pool.map(component, range(self.k)))
        else:
            columns = [component(j) for j in range(self.k)]
        self.audit['tabpfn_component_fits'] += self.k
        gc.collect()
        t = np.column_stack(columns)
        self.audit['tabpfn_fit_predict_seconds'] = time.monotonic() - started
        g = np.mean([np.column_stack([m.predict(x) for m in bag]) for bag in self.models], axis=0)
        return t @ self.vt, g @ self.vt


def _kfold_indices(n_rows, groups, n_splits=5):
    """Pure NumPy deterministic GroupKFold equivalent matching group balance."""
    groups = np.asarray(groups)
    unique_groups = sorted(set(groups))
    k = min(n_splits, len(unique_groups))
    if k < 2:
        raise ValueError('At least two disjoint training groups required')
    counts = {g: int(np.sum(groups == g)) for g in unique_groups}
    ordered = sorted(unique_groups, key=lambda g: (-counts[g], str(g)))
    fold_Sizes = [0] * k
    group_to_fold = {}
    for g in ordered:
        best_f = int(np.argmin(fold_Sizes))
        group_to_fold[g] = best_f
        fold_Sizes[best_f] += counts[g]
    row_folds = np.array([group_to_fold[g] for g in groups])
    for f in range(k):
        va = np.flatnonzero(row_folds == f)
        tr = np.flatnonzero(row_folds != f)
        if len(va) > 0 and len(tr) > 0:
            yield tr, va


def _splits(targets, y, groups, family_by_gene=None):
    for tr, va in _kfold_indices(len(y), groups, 5):
        excluded = family_closure({g for t in np.asarray(targets)[va] for g in members(t)}, family_by_gene)
        train_genes = {g for t in np.asarray(targets)[tr] for g in members(t)}
        if excluded & train_genes:
            raise ValueError('Training groups split shared genes or connected HGNC families')
        yield tr, va, excluded


def _combinatorial_splits(targets, y, groups, family_by_gene=None):
    """Hold out double perturbations while keeping training singletons intact, matching combinatorial eval."""
    targets = np.asarray(targets)
    groups = np.asarray(groups)
    cards = np.array([len(members(t)) for t in targets])
    sgl_ix = np.flatnonzero(cards == 1)
    dbl_ix = np.flatnonzero(cards == 2)
    # 1) Double perturbation folds: keep all singletons + other double folds in training.
    dbl_groups = np.array([f'dbl_{i}' for i in range(len(dbl_ix))])
    for tr_d, va_d in _kfold_indices(len(dbl_ix), dbl_groups, 5):
        va = dbl_ix[va_d]
        tr = np.sort(np.concatenate([sgl_ix, dbl_ix[tr_d]]))
        excluded = family_closure({g for t in targets[va] for g in members(t)}, family_by_gene)
        yield tr, va, excluded, True
    # 2) Singleton folds: strict family holdout for singleton rows.
    if len(sgl_ix) >= 2:
        sgl_groups = groups[sgl_ix]
        if len(set(sgl_groups)) >= 2:
            for tr_s, va_s in _kfold_indices(len(sgl_ix), sgl_groups, 5):
                va = sgl_ix[va_s]
                excluded = family_closure({g for t in targets[va] for g in members(t)}, family_by_gene)
                tr = np.array([i for i in range(len(targets))
                               if i not in set(va.tolist()) and not (set(members(targets[i])) & excluded)],
                              dtype=int)
                if len(tr) >= 2:
                    yield tr, va, excluded, False
                else:
                    yield sgl_ix[tr_s], va, excluded, False


def fold_anchors(targets, y, groups, genes, fm=None, xctx=None, *, controls=None,
                 family_by_gene=None, xctx_response_genes=None, forbidden_genes=(),
                 include_additive=None, return_features=False, return_cis=False, combinatorial_mode=False):
    targets, y = np.asarray(targets), np.asarray(y)
    controls = controls or ControlFeatures(fm=fm)
    if include_additive is None:
        include_additive = any(len(members(t)) > 1 for t in targets)
    out, physical, cis_out, records = None, None, None, []
    inv = _family_inverted_index(family_by_gene) if family_by_gene else None
    if combinatorial_mode:
        split_iter = ((tr, va, ex) for tr, va, ex, _ in _combinatorial_splits(targets, y, groups, family_by_gene))
    else:
        split_iter = _splits(targets, y, groups, family_by_gene)
    for tr, va, excluded in split_iter:
        forbidden = family_closure(set(forbidden_genes) | excluded, family_by_gene, _inv=inv)
        cross = mask_cross_context(xctx, forbidden, xctx_response_genes)
        model = Anchors(genes, fm, cross, controls.coexpr, include_additive, controls).fit(targets[tr], y[tr])
        pred, names = model.predict(targets[va])
        features = controls.features(targets[va], model, cross)
        cis_va = model.cis_prior(targets[va])
        if out is None:
            out = np.empty((len(y), y.shape[1], pred.shape[-1]))
            physical = np.empty((len(y), features.shape[1]))
            if cis_va is not None:
                cis_out = np.zeros_like(y, dtype=float)
        out[va], physical[va] = pred, features
        if cis_va is not None and cis_out is not None:
            cis_out[va] = cis_va
        records.append({'train_rows': len(tr), 'test_rows': len(va), 'target_overlap': 0,
                        'family_gene_overlap': 0 if not combinatorial_mode else -1,
                        'combinatorial_mode': bool(combinatorial_mode),
                        'masked_genes': sorted(forbidden)})
    if return_features and return_cis:
        return out, names, physical, records, cis_out
    return (out, names, physical, records) if return_features else (out, names)


def fit_predict(targets, y, groups, test_targets, genes, fm=None, xctx=None,
                train_features=None, test_features=None, residuals=False, *,
                ntc_counts=None, ntc_genes=None, family_by_gene=None,
                xctx_response_genes=None, forbidden_genes=(), residual_options=None,
                allow_cross_context_target_overlap=False, training_context=None, test_context=None,
                normalization=1e4, denominator='all_genes'):
    """Predict held-out targets with entirely fold-local outcome-derived features."""
    targets, groups, y = np.asarray(targets), np.asarray(groups), np.asarray(y, dtype=float)
    test_targets = list(test_targets)
    if len(targets) != len(set(targets)):
        raise ValueError('Aggregate duplicate training targets before fitting')
    overlap = set(targets) & set(test_targets)
    if allow_cross_context_target_overlap:
        source_contexts = ([training_context] if isinstance(training_context, str)
                           else list(training_context or []))
        if not source_contexts or not test_context or test_context in source_contexts:
            raise ValueError('Context transfer requires explicit distinct context labels')
    elif overlap:
        raise ValueError('Train/test target overlap')
    if residuals and (fm is None or xctx is None):
        raise ValueError('Full AnchorBoost requires real FM and cross-context anchors')
    if xctx is not None and family_by_gene is not None and xctx_response_genes is None:
        raise ValueError('Family masking requires the cross-context response gene axis')
    if (train_features is None) != (test_features is None):
        raise ValueError('Provide both train and test static features')
    if train_features is not None:
        train_features, test_features = np.asarray(train_features), np.asarray(test_features)
        if len(train_features) != len(y) or len(test_features) != len(test_targets):
            raise ValueError('Static feature row mismatch')
    excluded = set(forbidden_genes)
    if not allow_cross_context_target_overlap:
        excluded.update(g for t in test_targets for g in members(t))
    excluded = family_closure(excluded, family_by_gene)
    controls = ControlFeatures(ntc_counts, ntc_genes, list(genes), fm,
                               normalization=normalization, denominator=denominator)
    additive = any(len(members(t)) > 1 for t in list(targets) + test_targets)
    # Detect combinatorial evaluation regime purely from target names (zero label use).
    train_singles = {members(t)[0] for t in targets if len(members(t)) == 1}
    train_dbl_ix = np.flatnonzero([len(members(t)) == 2 for t in targets])
    test_dbl = [t for t in test_targets if len(members(t)) == 2]
    supported_dbl = sum(1 for t in test_dbl if any(g in train_singles for g in members(t)))
    combinatorial_mode = bool(
        not allow_cross_context_target_overlap
        and len(test_dbl) > 0
        and supported_dbl >= 0.5 * len(test_dbl)
        and len(train_dbl_ix) >= 12
        and len(train_singles) >= 10
    )
    kwargs = dict(controls=controls, family_by_gene=family_by_gene,
                  xctx_response_genes=xctx_response_genes, forbidden_genes=excluded,
                  include_additive=additive, return_features=True,
                  combinatorial_mode=combinatorial_mode)
    oof, names, physical, records, cis_oof = fold_anchors(
        targets, y, groups, genes, fm, xctx, return_cis=True, **kwargs)
    diag_tr = _diag_mask(targets, genes)
    offdiag_tr = ~diag_tr
    diag_te = _diag_mask(test_targets, genes)
    cross = mask_cross_context(xctx, excluded, xctx_response_genes)
    full = Anchors(genes, fm, cross, controls.coexpr, additive, controls).fit(targets, y)
    predicted, _ = full.predict(test_targets)
    cis_te = full.cis_prior(test_targets)
    physical_test = controls.features(test_targets, full, cross)
    extra = lambda phys, stat: phys if stat is None else np.column_stack([phys, stat])
    fits, nested_records = [], []
    if residuals:
        try:
            import torch
            has_cuda = torch.cuda.is_available()
        except ImportError:
            has_cuda = False
        inner_opts = dict(n_estimators=2 if has_cuda else 1,
                          max_components=10 if has_cuda else 6,
                          max_train=384 if has_cuda else 256)
        outer_opts = dict(n_estimators=4 if has_cuda else 2,
                          max_components=12 if has_cuda else 8,
                          max_train=1024 if has_cuda else 384)
        if residual_options:
            inner_opts.update(residual_options)
            outer_opts.update(residual_options)
        base_full_oof, w_base, pair_base = _stratified_gate(oof, y, targets, test_targets, mask=offdiag_tr)
        residual_oof = np.stack([base_full_oof, base_full_oof], axis=-1)
        dbl_only_test = combinatorial_mode and all(len(members(t)) == 2 for t in test_targets)
        if dbl_only_test:
            # Pure epistasis residual learning on double perturbations only.
            for tr, va, heldout, is_dbl in _combinatorial_splits(targets, y, groups, family_by_gene):
                if not is_dbl:
                    continue
                inner_forbidden = excluded | heldout
                inner_kwargs = dict(kwargs, forbidden_genes=inner_forbidden)
                inner, _, inner_physical, inner_records = fold_anchors(
                    targets[tr], y[tr], groups[tr], genes, fm, xctx, **inner_kwargs)
                nested_records.extend(inner_records)
                base_tr, w_in, pair_in = _stratified_gate(inner, y[tr], targets[tr], targets[va], mask=offdiag_tr[tr])
                tr_dbl_mask = np.array([len(members(t)) == 2 for t in targets[tr]])
                x_tr_feat = compact_features(inner[tr_dbl_mask],
                                             extra(inner_physical[tr_dbl_mask],
                                                   None if train_features is None else train_features[tr][tr_dbl_mask]))
                res_target = (y[tr] - base_tr)[tr_dbl_mask].copy()
                res_target[diag_tr[tr][tr_dbl_mask]] = 0.0
                learner = Residuals(**inner_opts).fit(x_tr_feat, res_target)
                inner_cross = mask_cross_context(xctx, inner_forbidden, xctx_response_genes)
                model = Anchors(genes, fm, inner_cross, controls.coexpr, additive, controls).fit(targets[tr], y[tr])
                a, _ = model.predict(targets[va])
                validation_physical = controls.features(targets[va], model, inner_cross)
                t, g = learner.predict(compact_features(a, extra(validation_physical, None if train_features is None else train_features[va])))
                base_va = _apply_gate(a, targets[va], w_in, pair_in)
                residual_oof[va] = np.stack([base_va + t, base_va + g], axis=-1)
                fits.append(learner.audit)
                del learner
            full_dbl_mask = np.array([len(members(t)) == 2 for t in targets])
            full_res_target = (y - base_full_oof)[full_dbl_mask].copy()
            full_res_target[diag_tr[full_dbl_mask]] = 0.0
            learner = Residuals(**outer_opts).fit(
                compact_features(oof[full_dbl_mask],
                                 extra(physical[full_dbl_mask],
                                       None if train_features is None else train_features[full_dbl_mask])),
                full_res_target)
        else:
            for tr, va, heldout in _splits(targets, y, groups, family_by_gene):
                inner_forbidden = excluded | heldout
                inner_kwargs = dict(kwargs, forbidden_genes=inner_forbidden, combinatorial_mode=False)
                inner, _, inner_physical, inner_records = fold_anchors(
                    targets[tr], y[tr], groups[tr], genes, fm, xctx, **inner_kwargs)
                nested_records.extend(inner_records)
                base_tr, w_in, pair_in = _stratified_gate(inner, y[tr], targets[tr], targets[va], mask=offdiag_tr[tr])
                res_target = (y[tr] - base_tr).copy()
                res_target[diag_tr[tr]] = 0.0
                learner = Residuals(**inner_opts).fit(
                    compact_features(inner, extra(inner_physical, None if train_features is None else train_features[tr])),
                    res_target)
                inner_cross = mask_cross_context(xctx, inner_forbidden, xctx_response_genes)
                model = Anchors(genes, fm, inner_cross, controls.coexpr, additive, controls).fit(targets[tr], y[tr])
                a, _ = model.predict(targets[va])
                validation_physical = controls.features(targets[va], model, inner_cross)
                t, g = learner.predict(compact_features(a, extra(validation_physical, None if train_features is None else train_features[va])))
                base_va = _apply_gate(a, targets[va], w_in, pair_in)
                residual_oof[va] = np.stack([base_va + t, base_va + g], axis=-1)
                fits.append(learner.audit)
                del learner
            full_res_target = (y - base_full_oof).copy()
            full_res_target[diag_tr] = 0.0
            learner = Residuals(**outer_opts).fit(
                compact_features(oof, extra(physical, train_features)), full_res_target)
        t, g = learner.predict(compact_features(predicted, extra(physical_test, test_features)))
        base_pred = _apply_gate(predicted, test_targets, w_base, pair_base)
        predicted = np.concatenate([predicted, np.stack([base_pred + t, base_pred + g], axis=-1)], axis=-1)
        oof = np.concatenate([oof, residual_oof], axis=-1)
        names += ['TabPFN2_res', 'GBDT_res']
        fits.append(learner.audit)
    blended_trans_oof, weights, pair_weights = _stratified_gate(oof, y, targets, test_targets, mask=offdiag_tr)
    cis_params = _fit_cis_operator(blended_trans_oof, cis_oof, y, diag_tr)
    blended_oof = _apply_cis_operator(blended_trans_oof, cis_oof, diag_tr, cis_params)
    final_pred = _apply_cis_operator(_apply_gate(predicted, test_targets, weights, pair_weights), cis_te, diag_te, cis_params)
    # Exclude trivial zero_baseline and mean when selecting best_single_anchor baseline comparator!
    nontrivial = [i for i, nm in enumerate(names) if nm not in ('zero_baseline', 'mean', 'TabPFN2_res', 'GBDT_res')]
    single_mse = np.mean((oof - y[:, :, None]) ** 2, axis=(0, 1))
    best_idx = min(nontrivial, key=lambda i: single_mse[i]) if nontrivial else int(np.argmin(single_mse))
    return final_pred, dict(
        anchor_names=names, weights=weights.tolist(), oof_rows=len(y),
        oof_mse=float(np.mean((blended_oof - y) ** 2)), single_oof_mse=single_mse.tolist(),
        best_single_anchor=names[best_idx], best_single_anchor_index=best_idx,
        combinatorial_mode=combinatorial_mode,
        cis_trans_orthogonal=True, cis_alpha_base=cis_params[0], cis_alpha_prior=cis_params[1],
        full_four_anchor=bool(fm is not None and xctx is not None and controls.coexpr is not None),
        residuals=residuals, outer_folds=records, inner_folds=nested_records, residual_fits=fits,
        train_test_target_overlap=len(overlap), context_transfer=allow_cross_context_target_overlap,
        training_context=training_context, test_context=test_context,
        static_feature_contract='NTC and fixed pretrained values only',
        physical_features_fold_local=True, masked_test_genes=sorted(excluded)), predicted


def build_context_capacity_anchors(source_states, target_ntc_rows, genes, targets, fm=None):
    """Zero-overlap bilateral NTC capacity bridge for zero-shot cell-context transfer.

    Uses ONLY source contexts' perturbation profiles and the target context's
    unperturbed NTC control cells (zero target-context perturbed cells!).
    """
    target_ntc = np.asarray(target_ntc_rows, dtype=float)
    b_tgt = target_ntc.mean(0)
    sd_tgt = target_ntc.std(0, ddof=1)
    lin_tgt = np.maximum(np.expm1(b_tgt), 0.0)
    lc_tgt = target_ntc - b_tgt
    col_ss_tgt = np.sum(lc_tgt * lc_tgt, axis=0)
    pos_ss = col_ss_tgt[col_ss_tgt > 1e-8]
    reg_ss_tgt = 0.5 * (float(np.median(pos_ss)) if len(pos_ss) else 1.0)
    # Top-64 PC subspace of target NTC controls to filter source-specific lineage noise.
    _, vt_tgt = _svd_factors(lc_tgt, min(64, min(target_ntc.shape) - 1))
    gene_to_col = {g: i for i, g in enumerate(genes)}

    src_info = []
    for s in source_states:
        ntc_s = np.asarray(s['control_rows'], dtype=float)
        b_s = s['real']['']
        sd_s = ntc_s.std(0, ddof=1)
        lin_s = np.maximum(np.expm1(b_s), 0.0)
        affinity = float(np.corrcoef(b_tgt, b_s)[0, 1]) if np.std(b_tgt) > 0 and np.std(b_s) > 0 else 0.0
        # Bounded bilateral variance scaling ratio prevents inflating silent source-gene noise.
        sd_ratio = np.clip((sd_tgt + 0.12) / (sd_s + 0.12), 0.0, 2.0) * (b_s / (b_s + 0.04))
        src_info.append((s, b_s, sd_s, lin_s, np.exp(3.0 * affinity), sd_ratio))

    # Global median on-target knockdown retention from source contexts.
    all_rhos = []
    for s, b_s, _, lin_s, _, _ in src_info:
        for t, y_vec in s['real'].items():
            if t and t in gene_to_col:
                col = gene_to_col[t]
                if lin_s[col] > 0.2:
                    all_rhos.append(np.clip(np.expm1(max(y_vec[col], 0.0)) / lin_s[col], 0.0, 1.2))
    median_rho = float(np.median(all_rhos)) if all_rhos else 0.18

    n_t, n_g = len(targets), len(genes)
    raw_avg = np.zeros((n_t, n_g))
    z_scaled = np.zeros((n_t, n_g))
    mod_lfc = np.zeros((n_t, n_g))
    gated_raw = np.zeros((n_t, n_g))
    ontarget_only = np.zeros((n_t, n_g))
    ntc_prop = np.zeros((n_t, n_g))
    in_source = np.zeros(n_t, dtype=bool)
    kappa = 0.5
    gate_mask = b_tgt / (b_tgt + 0.03)

    for i, t in enumerate(targets):
        present = [(s, b_s, sd_s, lin_s, w, r_sd) for s, b_s, sd_s, lin_s, w, r_sd in src_info if t in s['real']]
        if present:
            in_source[i] = True
            w_sum = sum(w for _, _, _, _, w, _ in present)
            for s, b_s, sd_s, lin_s, w, r_sd in present:
                wt = w / w_sum
                delta_s = s['real'][t] - b_s
                raw_avg[i] += wt * delta_s
                z_scaled[i] += wt * delta_s * r_sd
                lin_y = np.maximum(np.expm1(np.maximum(s['real'][t], 0.0)), 0.0)
                mod_lfc[i] += wt * np.log((lin_y + kappa) / (lin_s + kappa))
            pred_lin = np.maximum(0.0, (lin_tgt + kappa) * np.exp(np.clip(mod_lfc[i], -4.0, 4.0)) - kappa)
            mod_lfc[i] = np.log1p(pred_lin) - b_tgt
            gated_raw[i] = raw_avg[i] * gate_mask
        # Exact arithmetic on-target CRISPRi retention law (orthogonal cis prior) + NTC coexpression trans anchor.
        for g in members(t):
            if g in gene_to_col:
                col = gene_to_col[g]
                rhos_t = [np.clip(np.expm1(max(s['real'][t][col], 0.0)) / max(lin_s[col], 1e-3), 0.0, 1.2)
                          for s, _, _, lin_s, _, _ in present if lin_s[col] > 0.1]
                rho = float(np.mean(rhos_t)) if rhos_t else median_rho
                exact_on = np.log1p(rho * lin_tgt[col]) - b_tgt[col]
                ontarget_only[i, col] = exact_on
                if col_ss_tgt[col] > 1e-8:
                    slope = (lc_tgt[:, col] @ lc_tgt) / (col_ss_tgt[col] + reg_ss_tgt)
                    pvec = exact_on * slope
                    pvec[col] = exact_on
                    ntc_prop[i] += pvec
                else:
                    ntc_prop[i, col] += exact_on

    subspace_proj = (z_scaled @ vt_tgt.T) @ vt_tgt
    zero_anchor = np.zeros((n_t, n_g))
    names = ['zero_baseline', 'xctx_raw', 'xctx_gated', 'xctx_std_capacity',
             'xctx_moderated_lfc', 'xctx_ntc_subspace', 'ntc_coexpr_prop']
    stack = [zero_anchor, raw_avg, gated_raw, z_scaled, mod_lfc, subspace_proj, ntc_prop]

    # Train SE-600M ridge anchors on ALL available source-context targets (mapped to target capacity).
    all_src_targets = sorted(set().union(*(set(s['real']) - {''} for s, *_ in src_info)))
    if fm and len(all_src_targets) >= 20:
        tr_y = np.zeros((len(all_src_targets), n_g))
        for i, t in enumerate(all_src_targets):
            pres = [(s, b_s, lin_s, w, r_sd) for s, b_s, _, lin_s, w, r_sd in src_info if t in s['real']]
            w_sum = sum(w for _, _, _, w, _ in pres)
            z_row = np.zeros(n_g)
            lfc_row = np.zeros(n_g)
            for s, b_s, lin_s, w, r_sd in pres:
                wt = w / w_sum
                z_row += wt * (s['real'][t] - b_s) * r_sd
                lin_y = np.maximum(np.expm1(np.maximum(s['real'][t], 0.0)), 0.0)
                lfc_row += wt * np.log((lin_y + kappa) / (lin_s + kappa))
            pred_lin = np.maximum(0.0, (lin_tgt + kappa) * np.exp(np.clip(lfc_row, -4.0, 4.0)) - kappa)
            tr_y[i] = 0.5 * (z_row + (np.log1p(pred_lin) - b_tgt))
        a_rk, _ = _svd_factors(tr_y.T - tr_y.T.mean(0), min(32, len(all_src_targets) - 1))
        b_tr = Anchors.features(all_src_targets, fm).T
        b_te = Anchors.features(targets, fm).T
        for pen in (1.0, 10.0):
            k, center = solve_y_axb(tr_y.T, a_rk, b_tr, pen)
            fm_pred = (a_rk @ (k @ b_te) + center).T
            stack.append(fm_pred)
            names.append(f'lpm_fm_capacity:{pen}')
    return np.stack(stack, axis=-1), names, in_source, ontarget_only


def _support_stratified_gate(oof, y, oof_seen, test_anc, test_seen, mask=None):
    """Fit separate simplex weights for source-observed vs source-unobserved targets."""
    w_all = simplex_gate(oof, y, mask=mask)
    n_seen = int(np.sum(oof_seen))
    n_unseen = int(np.sum(~oof_seen))
    if n_seen >= 20 and n_unseen >= 20:
        ms = None if mask is None else mask[oof_seen]
        mu = None if mask is None else mask[~oof_seen]
        w_seen = simplex_gate(oof[oof_seen], y[oof_seen], mask=ms)
        w_unseen = simplex_gate(oof[~oof_seen], y[~oof_seen], mask=mu)
        oof_pred = np.where(oof_seen[:, None], oof @ w_seen, oof @ w_unseen)
        test_pred = np.where(test_seen[:, None], test_anc @ w_seen, test_anc @ w_unseen)
        return oof_pred, test_pred, w_all, (w_seen, w_unseen)
    return oof @ w_all, test_anc @ w_all, w_all, None


def fit_predict_zeroshot_context(source_states, target_ntc_rows, genes, test_targets, fm=None,
                                 residuals=True, residual_options=None):
    """Calibrate cross-cell-line transfer via Leave-One-Source-Context-Out (LOSCO) + TabPFN-2."""
    if len(source_states) < 2:
        raise ValueError('At least two source cell contexts required for LOSCO calibration')
    losco_oof, losco_y, losco_feat, losco_seen, losco_cis, losco_targets = [], [], [], [], [], []
    gene_to_col = {g: i for i, g in enumerate(genes)}
    for idx in range(len(source_states)):
        val_ctx = source_states[idx]
        tr_ctxs = [s for j, s in enumerate(source_states) if j != idx]
        val_targets = sorted(t for t in val_ctx['real'] if t)
        b_val = val_ctx['real']['']
        y_val = np.array([val_ctx['real'][t] - b_val for t in val_targets])
        anc_val, anchor_names, seen_val, cis_val = build_context_capacity_anchors(
            tr_ctxs, val_ctx['control_rows'], genes, val_targets, fm)
        losco_oof.append(anc_val)
        losco_y.append(y_val)
        losco_seen.append(seen_val)
        losco_cis.append(cis_val)
        losco_targets.extend(val_targets)
        t_stat = np.array([[b_val[gene_to_col[t]], val_ctx['control_rows'][:, gene_to_col[t]].std(), float(seen_val[i])]
                           if t in gene_to_col else [0.0, 0.0, float(seen_val[i])]
                           for i, t in enumerate(val_targets)])
        losco_feat.append(compact_features(anc_val, t_stat))

    oof = np.concatenate(losco_oof, axis=0)
    y_all = np.concatenate(losco_y, axis=0)
    feat_all = np.concatenate(losco_feat, axis=0)
    seen_all = np.concatenate(losco_seen, axis=0)
    cis_all = np.concatenate(losco_cis, axis=0)
    diag_oof = _diag_mask(losco_targets, genes)
    offdiag_oof = ~diag_oof
    diag_te = _diag_mask(test_targets, genes)

    test_anc, anchor_names, seen_test, cis_test = build_context_capacity_anchors(
        source_states, target_ntc_rows, genes, test_targets, fm)
    b_tgt = np.asarray(target_ntc_rows, dtype=float).mean(0)
    sd_tgt = np.asarray(target_ntc_rows, dtype=float).std(0)
    test_t_stat = np.array([[b_tgt[gene_to_col[t]], sd_tgt[gene_to_col[t]], float(seen_test[i])]
                            if t in gene_to_col else [0.0, 0.0, float(seen_test[i])]
                            for i, t in enumerate(test_targets)])
    feat_test = compact_features(test_anc, test_t_stat)

    fits = []
    if residuals:
        try:
            import torch
            has_cuda = torch.cuda.is_available()
        except ImportError:
            has_cuda = False
        res_oof = np.empty((*y_all.shape, 2))
        offsets = np.cumsum([0] + [len(v) for v in losco_y])
        opts = dict(n_estimators=4 if has_cuda else 2,
                    max_components=12 if has_cuda else 8,
                    max_train=512 if has_cuda else 320)
        if residual_options:
            opts.update(residual_options)
        for idx in range(len(losco_y)):
            va = np.arange(offsets[idx], offsets[idx + 1])
            tr = np.setdiff1d(np.arange(len(y_all)), va)
            base_tr, base_va, _, _ = _support_stratified_gate(
                oof[tr], y_all[tr], seen_all[tr], oof[va], seen_all[va], mask=offdiag_oof[tr])
            res_target = (y_all[tr] - base_tr).copy()
            res_target[diag_oof[tr]] = 0.0
            learner = Residuals(**opts).fit(feat_all[tr], res_target)
            t_p, g_p = learner.predict(feat_all[va])
            res_oof[va] = np.stack([base_va + t_p, base_va + g_p], axis=-1)
            fits.append(learner.audit)
            del learner
        base_all, base_te, _, _ = _support_stratified_gate(
            oof, y_all, seen_all, test_anc, seen_test, mask=offdiag_oof)
        full_res_target = (y_all - base_all).copy()
        full_res_target[diag_oof] = 0.0
        learner = Residuals(**opts).fit(feat_all, full_res_target)
        t_te, g_te = learner.predict(feat_test)
        test_anc_full = np.concatenate([test_anc, np.stack([base_te + t_te, base_te + g_te], axis=-1)], axis=-1)
        oof_full = np.concatenate([oof, res_oof], axis=-1)
        names_full = anchor_names + ['TabPFN2_res', 'GBDT_res']
        fits.append(learner.audit)
    else:
        test_anc_full = test_anc
        oof_full = oof
        names_full = anchor_names

    oof_trans_final, pred_trans_final, w_final, pair_final = _support_stratified_gate(
        oof_full, y_all, seen_all, test_anc_full, seen_test, mask=offdiag_oof)
    cis_params_final, cis_pair_final = _fit_stratified_cis_operator(
        oof_trans_final, cis_all, y_all, diag_oof, seen_all)
    oof_final = _apply_stratified_cis_operator(
        oof_trans_final, cis_all, diag_oof, seen_all, cis_params_final, cis_pair_final)
    pred_final = _apply_stratified_cis_operator(
        pred_trans_final, cis_test, diag_te, seen_test, cis_params_final, cis_pair_final)

    oof_trans_lin, pred_trans_lin, w_linear, pair_lin = _support_stratified_gate(
        oof, y_all, seen_all, test_anc, seen_test, mask=offdiag_oof)
    cis_params_lin, cis_pair_lin = _fit_stratified_cis_operator(
        oof_trans_lin, cis_all, y_all, diag_oof, seen_all)
    oof_lin = _apply_stratified_cis_operator(
        oof_trans_lin, cis_all, diag_oof, seen_all, cis_params_lin, cis_pair_lin)
    pred_lin = _apply_stratified_cis_operator(
        pred_trans_lin, cis_test, diag_te, seen_test, cis_params_lin, cis_pair_lin)

    single_mse = np.mean((oof - y_all[:, :, None]) ** 2, axis=(0, 1))
    nontrivial = [i for i, nm in enumerate(anchor_names) if nm != 'zero_baseline']
    best_idx = min(nontrivial, key=lambda i: single_mse[i])
    return (
        pred_final,
        pred_lin,
        test_anc,
        dict(anchor_names=names_full, linear_anchor_names=anchor_names,
             weights=w_final.tolist(), linear_weights=w_linear.tolist(),
             seen_weights=None if pair_final is None else pair_final[0].tolist(),
             unseen_weights=None if pair_final is None else pair_final[1].tolist(),
             cis_trans_orthogonal=True,
             cis_alpha_base=cis_params_final[0], cis_alpha_prior=cis_params_final[1],
             test_seen_count=int(np.sum(seen_test)), test_unseen_count=int(np.sum(~seen_test)),
             losco_rows=len(y_all), oof_mse=float(np.mean((oof_final - y_all) ** 2)),
             linear_oof_mse=float(np.mean((oof_lin - y_all) ** 2)),
             single_oof_mse=single_mse.tolist(), best_single_anchor=anchor_names[best_idx],
             best_single_anchor_index=best_idx, residual_fits=fits,
             protocol='LOSCO cis-trans orthogonal capacity bridge + support-stratified gate + TabPFN-2 residuals')
    )
