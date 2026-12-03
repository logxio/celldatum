"""Explicit calibration checks and single cell metric estimators.

Distribution metrics use log1p normalized counts. Energy uses the empirical
V estimator, mmd uses the unbiased U estimator, and mmd_rbf_v uses the biased
V estimator. RBF bandwidths are 0.5, 1, 2 times the control median distance.
"""
from dataclasses import dataclass, field
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import mannwhitneyu, wasserstein_distance
from ._core.anchor import family_closure, members
from ._validation import finite_real, validated_labels

# Publication names are a schema, not a claim of external scorer parity.
# Dedicated input keys prevent incompatible local estimators from being relabelled.
CELL_EVAL_KEYS = {
    'pds': 'Perturbation Discrimination Score',
    'pds_l1': 'PDS with L1',
    'pds_l1_rescaled': 'Rescaled PDS with L1',
    'pds_cosine': 'PDS with Cosine',
    'cell_eval_pearson_delta': 'Pearson Delta Correlation',
    'cell_eval_mae': 'MAE',
    'cell_eval_mse': 'MSE',
    'de_overlap_accuracy': 'DE Overlap Accuracy',
    'top_k_precision': 'Top-k precision',
    'direction_agreement': 'Directionality Agreement',
    'de_spearman': 'Spearman Correlation',
    'de_roc_auc': 'ROC-AUC',
    'de_pr_auc': 'PR-AUC',
    'effect_size_spearman': 'Effect sizes',
}
BENCHMARK_KEYS = {
    'cell-eval': CELL_EVAL_KEYS,
    'Cell-Eval': CELL_EVAL_KEYS,
    'Cell-Eval (Cell 2026)': CELL_EVAL_KEYS,
    'cell-eval-table-s5': {
        'pds': 'Discrimination score',
        'cell_eval_pearson_delta': 'Pearson delta',
        'de_pr_auc': 'AUPRC - Significant DE Genes',
        'de_spearman': 'Spearman - Fold Change',
        'de_overlap_accuracy': 'DE Overlap Accuracy',
        'effect_size_spearman': 'Spearman - Effect size'},
    # Preserve the former distribution aliases explicitly as local diagnostics.
    'cell-eval-legacy-distribution': {
        'energy_distance': 'energy_distance', 'mmd': 'mmd', 'wasserstein': 'wasserstein'},
    'STATE': {'mse': 'mse', 'pearson_delta': 'pearson_delta', 'pearson_top20': 'pearson_top20'},
    'scPerturBench': {
        'mse': 'MSE', 'pearson_delta': 'PCC-delta', 'energy_hvg': 'E-distance',
        'wasserstein_joint': 'Wasserstein', 'kl_divergence': 'KL-divergence',
        'common_degs': 'Common-DEGs'},
    'Ahlmann-Eltze': {'null_perturbation_fdr': 'null_perturbation_fdr',
                     'empty_de_rate': 'empty_de_rate', 'underdispersion_ratio': 'underdispersion_ratio'},
}
# The descriptive name and historical name intentionally share one mapping.
# Neither claims equivalence to an external Cell-Eval distribution scorer.
BENCHMARK_KEYS['local-distribution'] = BENCHMARK_KEYS['cell-eval-legacy-distribution']
BENCHMARK_KEYS['cell-eval-distribution'] = BENCHMARK_KEYS['cell-eval-legacy-distribution']

BENCHMARK_DEFINITIONS = {
    'scPerturBench': {
        'MSE': 'Mean squared difference of true and predicted group mean expression, equation (1).',
        'PCC-delta': 'Pearson correlation of signed group mean changes from the common control, equations (3)-(4).',
        'E-distance': '2 mean cross-group distance minus both within-group means including diagonals, equation (2). Local energy_hvg uses Euclidean distance in the selected gene space.',
        'Wasserstein': 'Joint W1: infimum over couplings of expected transport distance, equation (5). Local mean per-gene wasserstein is a different estimator.',
        'KL-divergence': 'Integral p(x) log(p(x)/q(x)), equation (6). The paper does not specify density estimation or smoothing here.',
        'Common-DEGs': 'Proportion of true most DE genes among predicted most DE genes; Scanpy defaults. Supplementary Note 2 selects top 100 ranked by absolute z-score from rank_genes_groups defaults, without a significance cutoff.',
    },
    'cell-eval': {
        'Perturbation Discrimination Score': 'Normalized rank of matched truth among T true pseudobulks; distance and rescaling must be recorded.',
        'PDS with L1': 'r_t/T, where r_t counts other truths strictly closer in Manhattan distance; lower is better.',
        'Rescaled PDS with L1': '1 - 2*r_t/T; perfect 1, random expectation stated as 0.',
        'PDS with Cosine': 'Cosine distance ranking variant in Figure S15; record the rank scale separately.',
        'Pearson Delta Correlation': 'Printed formula correlates absolute predicted and true pseudobulk changes from their respective controls; do not alias local signed pearson_delta.',
        'MAE': 'Printed formula: mean over perturbations of L1 pseudobulk error, without division by number of genes.',
        'MSE': 'Printed formula: mean over perturbations of squared L2 pseudobulk error, without division by number of genes; neither local mse nor mse_loo.',
        'DE Overlap Accuracy': 'Wilcoxon rank-sum and BH padj < 0.05; top-k significant sets ranked by absolute log fold change; intersection/k, k=50,100,200,N with N=true DEG count.',
        'Top-k precision': 'Printed formula: intersection of true and predicted top-k significant sets divided by predicted set size. Results prose instead describes predicted top-k genes significant anywhere in truth; preserve this distinction.',
        'Directionality Agreement': 'Fraction of intersecting significant genes with matching log fold change sign.',
        'Spearman Correlation': 'Spearman correlation of predicted and true log fold changes restricted to true significant DE genes.',
        'ROC-AUC': 'True significance labels against predicted negative log10 adjusted p-values, area under ROC.',
        'PR-AUC': 'True significance labels against predicted negative log10 p-values, area under precision-recall curve; Results discuss adjusted p-values.',
        'Effect sizes': 'Spearman correlation across perturbations of predicted and true significant DEG counts.',
    },
}
BENCHMARK_SOURCES = {
    'scPerturBench': {
        'doi': '10.1038/s41592-025-02980-0',
        'location': 'PDF pp. 16-17, Methods, Evaluation metrics, equations (1)-(6)',
        'gene_space': 'Training-selected 5000 HVGs plus targeted genes; 10000-count normalization and log transform; all genes or top 100 effect-ranked genes.',
    },
    'cell-eval': {
        'doi': '10.1016/j.cell.2026.07.052',
        'location': 'PDF pp. 35-37, STAR Methods e16-e18; supplement Table S5',
        'table_s5_names': ['Discrimination score', 'Pearson delta',
                           'AUPRC - Significant DE Genes', 'Spearman - Fold Change',
                           'DE Overlap Accuracy', 'Spearman - Effect size'],
        'typography': 'Table S5 dash separators normalized to ASCII hyphens.',
    },
}


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


@dataclass(frozen=True)
class CalibrationCertificate:
    metrics: dict
    checks: dict
    annotations: tuple = ()
    protocol: dict = field(default_factory=dict)
    schema: str = 'celldatum.audit.v1'

    @property
    def status(self):
        return 'PASS' if all(v is True for v in self.checks.values()) else 'REVIEW'

    def to_dict(self):
        return _plain(dict(schema=self.schema, status=self.status, metrics=self.metrics,
                           checks=self.checks, annotations=self.annotations, protocol=self.protocol))

    def to_json(self, path=None):
        text = json.dumps(self.to_dict(), indent=2, allow_nan=False) + '\n'
        if path is not None:
            Path(path).write_text(text)
        return text

    def to_markdown(self, path=None):
        lines = [f'# CellDatum calibration: {self.status}', '',
                 f'Protocol: {self.schema}', '', 'Checks:', '']
        lines += [f'* {k}: {v}' for k, v in self.checks.items()]
        lines += ['', 'Measurements:', '']
        for key, value in _plain(self.metrics).items():
            lines.append(f'* {key}: {json.dumps(value, allow_nan=False)}')
        if self.annotations:
            lines += ['', 'Observations:', ''] + [f'* {v}' for v in self.annotations]
        text = '\n'.join(lines) + '\n'
        if path is not None:
            Path(path).write_text(text)
        return text


Certificate = CalibrationCertificate


def _counts(value, name):
    from scipy import sparse
    shape = getattr(value, 'shape', np.shape(value))
    if len(shape) != 2 or not all(shape) or int(shape[0]) * int(shape[1]) * 256 > 3 * 1024**3:
        raise ValueError(f'{name} must be a nonempty matrix within the audit memory budget')
    x = value.toarray() if sparse.issparse(value) else np.asarray(value)
    if not np.isfinite(x).all() or np.any(x < 0) or np.any(x != np.floor(x)):
        raise ValueError(f'{name} must contain finite nonnegative integer counts')
    if x.max() > np.iinfo(np.int64).max // x.size:
        raise ValueError('Counts exceed the exact accumulation range')
    return x.astype(np.int64, copy=False)


def _log(x, normalization):
    return np.log1p(x / np.maximum(x.sum(1, keepdims=True), 1) * normalization)


def _bh(p):
    p = np.nan_to_num(np.asarray(p, float), nan=1.0)
    order = np.argsort(p, kind='stable')
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p)+1))[::-1])[::-1]
    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1)
    return result


def _corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a - a.mean(), b - b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator > 0 else None


def _pair_means(a, b, scale):
    distance_sum = 0.0
    kernels = np.zeros(3)
    for start in range(0, len(a), 128):
        distances = cdist(a[start:start+128], b)
        distance_sum += float(distances.sum())
        for i, width in enumerate((0.5, 1.0, 2.0)):
            kernels[i] += np.exp(-np.square(distances / (scale * width)) / 2).sum()
    denominator = len(a) * len(b)
    return distance_sum / denominator, kernels / denominator


def _distances(a, b, z):
    if len(a) < 2 or len(b) < 2 or len(z) < 2:
        raise ValueError('Distribution audits require at least two cells per matrix')
    centered = z - z.mean(0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:min(20, len(vt))].T
    u, v, ref = a @ basis, b @ basis, z @ basis
    if len(ref) * (len(ref)-1) // 2 * 8 > 256 * 1024**2:
        raise MemoryError('Control bandwidth calculation exceeds the audit memory budget')
    scale = max(float(np.median(pdist(ref))), 1e-8)
    aa, ka = _pair_means(u, u, scale)
    bb, kb = _pair_means(v, v, scale)
    ab, kc = _pair_means(u, v, scale)
    n, m = len(u), len(v)
    mmd = ((ka * n - 1) / (n-1) + (kb * m - 1) / (m-1) - 2*kc).mean()
    # Original energy_hvg is the full selected gene space rather than PCs.
    ah = _pair_means(a, a, scale)[0]
    bh = _pair_means(b, b, scale)[0]
    cross = _pair_means(a, b, scale)[0]
    return dict(energy_distance=float(2*ab-aa-bb), energy_hvg=float(2*cross-ah-bh),
                mmd=float(mmd), mmd_rbf_v=float((ka+kb-2*kc).mean()),
                wasserstein=float(np.mean([wasserstein_distance(a[:, j], b[:, j]) for j in range(a.shape[1])])),
                rbf_bandwidth=scale)


def align_benchmark_keys(metrics, benchmark):
    """Map present keys only; absent publication metrics stay absent.

    This does not compute missing metrics or harmonize gene sets, norms,
    density estimators, DE tests, aggregation or preprocessing. Publication
    definitions and known text/formula differences are recorded above.
    'cell-eval-distribution' and 'local-distribution' name the local diagnostics;
    'cell-eval-legacy-distribution' remains a compatibility alias.
    """
    if benchmark not in BENCHMARK_KEYS:
        raise ValueError('Unknown benchmark key map')
    return {alias: metrics[key] for key, alias in BENCHMARK_KEYS[benchmark].items() if key in metrics}


def audit_predictions(predictions, reference, *, control=None, expected_row_depths=None,
                      expected_col_sums=None, expected_log_mean=None, cis_mask=None,
                      null=False, normalization=1e4, fdr_alpha=0.05,
                      min_dispersion_ratio=0.5, max_empty_de_rate=0.05,
                      log_mean_tolerance=0.1, gene_mask=None):
    """Audit counts with an explicit control and optional null hypothesis.

    Under an all-null hypothesis the observed false discovery proportion is
    one if any gene is called and zero otherwise (null_perturbation_fdr).
    empty_de_rate is the fraction of genes called after BH correction.
    Their expectations across independent null experiments estimate null FDR
    and gene call rate respectively. A single certificate reports one sample.
    Cis attribution operates on gene means or per-cell coordinate partitions.
    """
    finite_real('normalization', normalization, min_inclusive=False)
    finite_real('fdr_alpha', fdr_alpha, maximum=1,
                min_inclusive=False, max_inclusive=False)
    finite_real('min_dispersion_ratio', min_dispersion_ratio)
    finite_real('max_empty_de_rate', max_empty_de_rate, maximum=1)
    finite_real('log_mean_tolerance', log_mean_tolerance)
    x, truth = _counts(predictions, 'predictions'), _counts(reference, 'reference')
    ctrl = truth if control is None else _counts(control, 'control')
    if x.shape[1] != truth.shape[1] or x.shape[1] != ctrl.shape[1]:
        raise ValueError('Prediction, reference and control gene axes must agree')
    full_a, full_b, full_z = (_log(v, normalization) for v in (x, truth, ctrl))
    selected = np.ones(x.shape[1], bool) if gene_mask is None else np.asarray(gene_mask)
    if selected.dtype.kind != 'b' or selected.shape != (x.shape[1],) or not selected.any():
        raise ValueError('gene_mask must select at least one gene')
    a, b, z = (v[:, selected] for v in (full_a, full_b, full_z))
    if min(len(a), len(b), len(z)) < 2:
        raise ValueError('Statistical audits require at least two cells')
    metrics = _distances(a, b, z)
    delta_a, delta_b = a.mean(0)-z.mean(0), b.mean(0)-z.mean(0)
    top = np.argsort(mannwhitneyu(b, z, axis=0, alternative='two-sided', method='asymptotic').pvalue, kind='stable')[:20]
    metrics.update(mse=float(np.mean((a.mean(0)-b.mean(0))**2)),
                   mse_loo=float(np.mean((a.mean(0)-b.mean(0))**2-a.var(0, ddof=1)/len(a)-b.var(0, ddof=1)/len(b))),
                   pearson_delta=_corr(delta_a, delta_b), pearson_top20=_corr(delta_a[top], delta_b[top]))
    checks = {}
    annotations = []
    if expected_row_depths is None and len(x) == len(truth):
        expected_row_depths = truth.sum(1)
        row_mode = 'sorted_reference_depths'
    else:
        row_mode = 'explicit_row_depths'
    if expected_row_depths is not None:
        rows = np.asarray(expected_row_depths)
        if rows.shape != (len(x),) or not np.isfinite(rows).all() or np.any(rows < 0) or np.any(rows != np.floor(rows)):
            raise ValueError('Expected row depths must be an integer row vector')
        observed = x.sum(1)
        if row_mode == 'sorted_reference_depths':
            observed, rows = np.sort(observed), np.sort(rows)
        error = int(np.max(np.abs(observed-rows)))
        metrics['row_depth_max_err'] = error
        checks['depth_conservation'] = error == 0
    else:
        annotations.append('Provide expected_row_depths to check empirical cell depths')
    if expected_col_sums is not None:
        columns = np.asarray(expected_col_sums)
        if columns.shape != (x.shape[1],) or not np.isfinite(columns).all() or np.any(columns < 0) or np.any(columns != np.floor(columns)):
            raise ValueError('Expected column sums must be an integer gene vector')
        error = int(np.max(np.abs(x.sum(0)-columns)))
        metrics['col_sum_max_err'] = error
        checks['column_conservation'] = error == 0
    gap = np.log1p((x / np.maximum(x.sum(1, keepdims=True), 1)*normalization).mean(0)) - full_a.mean(0)
    ref_gap = np.log1p((ctrl / np.maximum(ctrl.sum(1, keepdims=True), 1)*normalization).mean(0)) - full_z.mean(0)
    metrics['jensen_log1p_bias'] = float(gap[selected].mean())
    metrics['jensen_log1p_bias_delta'] = float((gap-ref_gap)[selected].mean())
    if expected_log_mean is not None:
        expected = np.asarray(expected_log_mean, float)
        if expected.shape != (x.shape[1],) or not np.isfinite(expected).all() or np.any(expected < 0):
            raise ValueError('expected_log_mean must match the full gene axis')
        error = float(np.max(np.abs(full_a.mean(0)[selected]-expected[selected])))
        metrics['log_mean_max_err'] = error
        checks['log_mean_calibration'] = error <= log_mean_tolerance
    variance = z.var(0, ddof=1)
    active = variance > 1e-12
    ratio = float(np.median(a.var(0, ddof=1)[active]/variance[active])) if active.any() else None
    metrics['underdispersion_ratio'] = ratio
    if null:
        p = mannwhitneyu(a, z, axis=0, alternative='two-sided', method='asymptotic').pvalue
        called = _bh(p) < fdr_alpha
        rate = float(called.mean())
        metrics.update(null_perturbation_fdr=float(called.any()), empty_de_rate=rate,
                       null_discoveries=int(called.sum()), null_genes=int(len(called)))
        checks['null_gene_call_rate'] = rate <= max_empty_de_rate
        checks['dispersion_retention'] = bool(ratio is not None and ratio >= min_dispersion_ratio)
        metrics['naive_poisson_inflation'] = bool(rate > max_empty_de_rate and ratio is not None and ratio < min_dispersion_ratio)
        if metrics['naive_poisson_inflation']:
            annotations.append('Null gene calls and reduced dispersion match the naive+Poisson inflation signature')
    else:
        metrics.update(null_perturbation_fdr=None, empty_de_rate=None, naive_poisson_inflation=None)
    if cis_mask is not None:
        mask = np.asarray(cis_mask)
        if mask.dtype.kind != 'b' or mask.shape not in [(x.shape[1],), x.shape]:
            raise ValueError('cis_mask must be a gene vector or prediction coordinate matrix')
        # Weighted gene attribution partitions squared mean error exactly.
        weights = mask.astype(float) if mask.ndim == 1 else mask.mean(0)
        weights = weights[selected]
        squared = (a.mean(0)-b.mean(0))**2
        metrics['cis_trans'] = dict(cis_mse_contribution=float(np.mean(squared*weights)),
                                   trans_mse_contribution=float(np.mean(squared*(1-weights))),
                                   cis_fraction=float(weights.mean()))
    protocol = dict(normalization=float(normalization), fdr_alpha=float(fdr_alpha), null=bool(null),
                    row_mode=row_mode, genes=int(selected.sum()), reference_cells=len(truth),
                    prediction_cells=len(x), control_cells=len(ctrl),
                    min_dispersion_ratio=float(min_dispersion_ratio), max_empty_de_rate=float(max_empty_de_rate),
                    log_mean_tolerance=float(log_mean_tolerance),
                    energy_estimator='V', mmd_estimator='U', mmd_rbf_v_estimator='V',
                    benchmark_maps={name: align_benchmark_keys(metrics, name) for name in BENCHMARK_KEYS},
                    benchmark_coverage={name: {
                        'available': list(align_benchmark_keys(metrics, name)),
                        'unavailable': [alias for key, alias in BENCHMARK_KEYS[name].items() if key not in metrics],
                        'scorer_parity': False,
                        'source': BENCHMARK_SOURCES[name],
                    } for name in BENCHMARK_SOURCES})
    if not checks:
        checks['requested_checks_present'] = False
    return CalibrationCertificate(metrics, checks, tuple(annotations), protocol)


def check_family_overlap(train_genes, test_genes, family_map):
    """Find transitive HGNC family connections, including composite targets."""
    if not isinstance(family_map, dict):
        raise ValueError('family_map must map genes to family IDs')
    train_targets, test_targets = list(train_genes), list(test_genes)
    train_targets = validated_labels(train_targets, len(train_targets), 'train_genes').tolist()
    test_targets = validated_labels(test_targets, len(test_targets), 'test_genes').tolist()
    if not all(isinstance(t, str) and t for t in (*train_targets, *test_targets)):
        raise ValueError('train_genes and test_genes must contain nonempty gene names')
    train = set().union(*(set(members(t)) for t in train_targets)) if train_targets else set()
    test = set().union(*(set(members(t)) for t in test_targets)) if test_targets else set()
    closure = family_closure(train, family_map)
    overlapping = sorted(test & closure)
    return dict(passed=not bool(overlapping), train_genes=len(train), test_genes=len(test),
                shared_genes=sorted(train & test), overlapping_test_genes=overlapping,
                family_connected_genes=sorted(closure),
                policy='transitive HGNC family closure including composite perturbation members')
