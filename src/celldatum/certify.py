"""certify: five hard gates for a predicted perturbation .h5ad against a control .h5ad."""
from dataclasses import dataclass, field
import json
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu
from .audit import _plain, _bh, check_family_overlap
from .h5ad import dense, labels, load_table, align_genes, _finite_number, _rows
from ._validation import validated_labels, check_matrix_memory

SCHEMA = 'celldatum.certify.v2'
GATE_TITLES = dict(non_integer='Non-Integer', margin_error='Margin Error',
                   jensen_and_dispersion='Jensen / Dispersion', null_fp_burden='Control-Null FP Burden',
                   family_overlap='Family Overlap')
REALIZE_HINT = 'celldatum realize CTRL.h5ad PRED.h5ad OUT.h5ad --obs-key perturbation --control-label control'
MAX_COUNT = 2**50
INT64_MAX = int(np.iinfo(np.int64).max)
REFERENCE_DEPTH_WARNING = ('Output depth differs from measured reference depth; the frozen-depth '
                           'operator preserves control depths and cannot automatically recover '
                           'unobserved absolute depth collapse from normalized profiles.')


@dataclass(frozen=True)
class CertifyReport:
    badge: str
    gates: dict
    blocks: tuple = ()
    protocol: dict = field(default_factory=dict)
    schema: str = SCHEMA

    @property
    def passed(self):
        return self.badge == 'PASS'

    def to_dict(self):
        return _plain(dict(schema=self.schema, badge=self.badge, gates=self.gates,
                           blocks=list(self.blocks), protocol=self.protocol))

    def to_json(self, path=None):
        text = json.dumps(self.to_dict(), indent=2, allow_nan=False) + '\n'
        if path is not None:
            Path(path).write_text(text)
        return text

    def to_markdown(self, path=None):
        lines = [f'# CellDatum certify: {self.badge}', '', f'Schema: {self.schema}', '', 'Gates:', '']
        for name, gate in _plain(self.gates).items():
            state = {True: 'pass', False: 'FAIL', None: 'not evaluated'}[gate['passed']]
            detail = {k: v for k, v in gate.items() if k not in ('passed', 'message')}
            lines.append(f'* {name}: {state}. {gate.get("message", "")}'.rstrip())
            if detail:
                lines.append(f'  {json.dumps(detail, allow_nan=False)}')
        if self.blocks:
            lines += ['', 'Blocks:', '']
            lines += [f'* {json.dumps(_plain(b), allow_nan=False)}' for b in self.blocks]
        lines += ['', 'Protocol:', '', f'* {json.dumps(_plain(self.protocol), allow_nan=False)}']
        text = '\n'.join(lines) + '\n'
        if path is not None:
            Path(path).write_text(text)
        return text


def _log(x, scale):
    return np.log1p(x / np.maximum(x.sum(1, keepdims=True), 1) * scale)


def _gap(x, logx, scale):
    mean_norm = (x / np.maximum(x.sum(1, keepdims=True), 1) * scale).mean(0)
    return float((np.log1p(mean_norm) - logx.mean(0)).mean())


def _expected_depths(ctrl_depths, n):
    if len(ctrl_depths) == n:
        return np.sort(ctrl_depths)
    # Select integer depths directly: float quantiles can round INT64_MAX to 2**63.
    index = np.rint((len(ctrl_depths) - 1) * (np.arange(n) + .5) / n).astype(np.int64)
    return np.sort(ctrl_depths)[index]


def _exact_sum(values):
    """Sum nonnegative integer values with bounded int64 chunks and Python totals."""
    flat = np.asarray(values).reshape(-1)
    largest = int(flat.max()) if flat.size else 0
    chunk = max(1, INT64_MAX // max(largest, 1))
    return sum(int(flat[i:i + chunk].sum(dtype=np.int64)) for i in range(0, len(flat), chunk))


def _count_issue(x):
    """Validate before casting; total safety implies row and column sum safety."""
    if x.ndim != 2:
        raise ValueError('Count matrices must be two-dimensional cells x genes arrays')
    bad, fraction = _noninteger(x)
    if bad:
        return dict(noninteger_entries=bad, noninteger_fraction=fraction,
                    reason='Counts must be finite nonnegative integers')
    if x.size and np.any(x > MAX_COUNT):
        return dict(reason=f'Count exceeds safe per-entry limit {MAX_COUNT} (2**50)')
    # Only cast after finite, sign, integer and per-entry checks have passed.
    if _exact_sum(x.astype(np.int64)) > INT64_MAX:
        return dict(reason='Count total exceeds int64 accumulation limit; row/column sums are unsafe')
    return None


def _noninteger(x):
    bad = ~np.isfinite(x) | (x < 0) | (x != np.floor(x))
    return int(bad.sum()), float(bad.mean()) if bad.size else 0.0


def _distribution_gate(rows, max_jensen, min_dispersion, max_bridge_drift):
    """Certify every block; medians describe the collection, never its acceptance."""
    def stat(key, fn):
        values = [r[key] for r in rows if r.get(key) is not None]
        return float(fn(values)) if values else None
    failing = [r['label'] for r in rows if (
        abs(r['jensen_delta']) > max_jensen or
        (r['dispersion_ratio'] is not None and r['dispersion_ratio'] < min_dispersion) or
        (r['near_null_bridge_drift'] is not None and r['near_null_bridge_drift'] > max_bridge_drift))]
    unassessed = [r['label'] for r in rows if r.get('dispersion_evaluated') is False]
    return dict(passed=False if failing else None if unassessed else True, failing_blocks=failing,
        dispersion_unevaluated_blocks=unassessed,
        jensen_abs_median=stat('jensen_delta', lambda v: np.median(np.abs(v))),
        jensen_abs_worst=stat('jensen_delta', lambda v: np.max(np.abs(v))),
        dispersion_ratio_median=stat('dispersion_ratio', np.median),
        dispersion_ratio_min=stat('dispersion_ratio', np.min),
        near_null_bridge_drift_median=stat('near_null_bridge_drift', np.median),
        near_null_bridge_drift_worst=stat('near_null_bridge_drift', np.max),
        message='Every block must pass log1p Jensen shift, dispersion retention and near-null drift checks')


def _block_rows(x, ctrl, ctrl_log, ctrl_gap, ctrl_var, ctrl_mean_log, ctrl_depths, ctrl_cols,
                scale, is_null, ref_x):
    n = len(x)
    ref_cols = None if ref_x is None else ref_x.sum(0)
    base_gap, base_var = ctrl_gap, ctrl_var
    if ref_x is not None and len(ref_x) > 1:
        # A measured block of the same perturbation is the right baseline for Jensen and dispersion.
        ref_log = _log(ref_x, scale)
        base_gap, base_var = _gap(ref_x, ref_log, scale), ref_log.var(0, ddof=1)
    depth = x.sum(1)
    expected = _expected_depths(ctrl_depths, n)
    row_err = np.abs(np.sort(depth) - expected)
    row_l1 = _exact_sum(row_err)
    row = dict(cells=n, row_l1=row_l1, row_max_err=int(row_err.max()),
               row_rel_l1=float(row_l1 / max(_exact_sum(expected), 1)), equal_cells=n == len(ctrl))
    if is_null and n == len(ctrl):
        row['null_col_l1'] = _exact_sum(np.abs(x.sum(0) - ctrl_cols))
    if ref_cols is not None:
        p, q = x.sum(0) / max(x.sum(), 1), ref_cols / max(ref_cols.sum(), 1)
        row['col_tv_vs_ref'] = float(.5 * np.abs(p - q).sum())
        control_depth = float(ctrl_depths.mean())
        ref_depth = float(ref_x.sum(1).mean())
        output_depth = float(depth.mean())
        ratio = output_depth / ref_depth if ref_depth > 0 else None
        row.update(control_mean_depth=control_depth, ref_mean_depth=ref_depth,
                   output_mean_depth=output_depth, output_vs_ref_depth_ratio=ratio)
        if ratio is None or not .8 <= ratio <= 1.25:
            row['reference_depth_warning'] = REFERENCE_DEPTH_WARNING
    logx = _log(x, scale)
    var = logx.var(0, ddof=1) if n > 1 else np.zeros(x.shape[1])
    active = base_var > 1e-12
    row['jensen_delta'] = _gap(x, logx, scale) - base_gap
    evaluated = n > 1 and (len(ref_x) > 1 if ref_x is not None else len(ctrl) > 1)
    row['dispersion_evaluated'] = bool(evaluated)
    row['dispersion_ratio'] = float(np.median(var[active] / base_var[active])) if active.any() and evaluated else None
    share_pred = x.sum(0) / max(x.sum(), 1)
    share_ctrl = ctrl_cols / max(ctrl_cols.sum(), 1)
    # Near null blocks (composition within 2 percent total variation of control) must not drift.
    row['col_tv_vs_ctrl'] = float(.5 * np.abs(share_pred - share_ctrl).sum())
    row['near_null_bridge_drift'] = (float(np.abs(logx.mean(0) - ctrl_mean_log).mean())
                                     if row['col_tv_vs_ctrl'] <= .02 else None)
    return row, logx


def _validate_parameters(*, normalization=1e4, fdr=0.05, max_null_rate=0.05,
                         max_jensen=0.05, min_dispersion=0.5, max_bridge_drift=0.05):
    _finite_number('normalization', normalization, min_inclusive=False)
    _finite_number('fdr', fdr, maximum=1, min_inclusive=False, max_inclusive=False)
    _finite_number('max_null_rate', max_null_rate, maximum=1)
    _finite_number('max_jensen', max_jensen, min_inclusive=False)
    _finite_number('min_dispersion', min_dispersion)
    _finite_number('max_bridge_drift', max_bridge_drift)


def certify(pred, ctrl, *, pred_labels=None, ref=None, ref_labels=None, ctrl_label='control',
            pred_genes=None, ctrl_genes=None, ref_genes=None, normalization=1e4, fdr=0.05,
            max_null_rate=0.05, max_jensen=0.05, min_dispersion=0.5, max_bridge_drift=0.05,
            families=None, train_genes=None, pred_templates=None, ref_obs_names=None,
            allow_gene_intersection=False):
    """Return a CertifyReport. pred may hold non integers; ctrl must be integer counts.

    pred_templates (per prediction cell control ids) and ref_obs_names (reference cell ids), when both
    given, add a template/reference overlap diagnostic to protocol; gate verdicts are unchanged.
    """
    _validate_parameters(normalization=normalization, fdr=fdr, max_null_rate=max_null_rate,
                         max_jensen=max_jensen, min_dispersion=min_dispersion,
                         max_bridge_drift=max_bridge_drift)
    check_matrix_memory(pred)
    check_matrix_memory(ctrl)
    if ref is not None:
        check_matrix_memory(ref)
    pred_x, ctrl_x = dense(pred), dense(ctrl)
    groups = validated_labels(pred_labels, len(pred_x), 'pred_labels')
    if pred_templates is not None:
        pred_templates = validated_labels(pred_templates, len(pred_x), 'pred_templates')
    if pred_x.ndim != 2 or ctrl_x.ndim != 2:
        raise ValueError('Count matrices must be two-dimensional cells x genes arrays')
    original_ctrl_depths, original_pred_depths = ctrl_x.sum(1), pred_x.sum(1)
    issue = _count_issue(ctrl_x)
    if issue:
        raise ValueError('The control matrix must hold nonnegative integer counts, finite and safe: ' + issue['reason'])
    prediction_issue = _count_issue(pred_x)
    gene_info = dict(common=int(ctrl_x.shape[1]), pred_missing=0, ctrl_missing=0)
    if pred_genes is not None or ctrl_genes is not None:
        left, right, info = align_genes(ctrl_genes, pred_genes, a_width=ctrl_x.shape[1],
                                        b_width=pred_x.shape[1],
                                        allow_gene_intersection=allow_gene_intersection)
        if not len(left):
            raise ValueError('Prediction and control share no genes')
        ctrl_x, pred_x = ctrl_x[:, left], pred_x[:, right]
        gene_info = dict(common=info['common'], pred_missing=info['only_first'], ctrl_missing=info['only_second'])
        keep_names = [ctrl_genes[i] for i in left]
    else:
        if pred_x.shape[1] != ctrl_x.shape[1]:
            raise ValueError('Gene axes differ in width and carry no names')
        keep_names = None
    ctrl_x = ctrl_x.astype(np.int64)
    gene_info.update(allow_gene_intersection=bool(allow_gene_intersection),
                     normalization_denominator_policy='aligned_shared_axis_depth',
                     control_original_depths=original_ctrl_depths.tolist(),
                     control_shared_depths=ctrl_x.sum(1).tolist(),
                     prediction_original_depths=original_pred_depths.tolist(),
                     prediction_shared_depths=pred_x.sum(1).tolist(),
                     discarded_mass=dict(control=float((original_ctrl_depths-ctrl_x.sum(1)).sum()),
                                         prediction=(None if prediction_issue is not None else
                                                     float((original_pred_depths-pred_x.sum(1)).sum()))))
    protocol = dict(normalization=float(normalization), fdr=float(fdr), max_null_rate=float(max_null_rate),
                    max_jensen=float(max_jensen), min_dispersion=float(min_dispersion),
                    max_bridge_drift=float(max_bridge_drift), ctrl_label=ctrl_label,
                    prediction_cells=int(len(pred_x)), control_cells=int(len(ctrl_x)), genes=gene_info,
                    blocks=int(len(dict.fromkeys(groups))))
    issue = prediction_issue
    gates = {}
    if issue:
        gates['non_integer'] = dict(
            passed=False, **issue,
            message=(issue['reason'] + '. pertpy PyDESeq2 and edgeR require valid integer counts. '
                     f'For continuous predictions use: {REALIZE_HINT}'))
        for name in list(GATE_TITLES)[1:]:
            gates[name] = dict(passed=None, message='Skipped: the integer count gate failed first')
        return CertifyReport('FAIL (Non-Integer Matrix)', gates, (), protocol)
    pred_x = pred_x.astype(np.int64)
    if not pred_x.any() or not ctrl_x.any():
        gates['non_integer'] = dict(passed=False, noninteger_entries=0,
            message='Degenerate comparison: prediction or control has zero total counts or no nonzero gene support')
        for name in list(GATE_TITLES)[1:]:
            gates[name] = dict(passed=None, message='Skipped: no informative nonzero count support')
        return CertifyReport('FAIL (Degenerate Count Matrix)', gates, (), protocol)
    gates['non_integer'] = dict(passed=True, noninteger_entries=0, message='All entries are nonnegative integers')
    ctrl_log = _log(ctrl_x, normalization)
    ctrl_gap = _gap(ctrl_x, ctrl_log, normalization)
    ctrl_var = ctrl_log.var(0, ddof=1) if len(ctrl_x) > 1 else np.zeros(ctrl_x.shape[1])
    ctrl_mean_log = ctrl_log.mean(0)
    ctrl_depths, ctrl_cols = ctrl_x.sum(1), ctrl_x.sum(0)
    ref_blocks = {}
    if ref is not None:
        ref_x = dense(ref)
        issue = _count_issue(ref_x)
        if issue:
            raise ValueError('The reference must hold finite safe nonnegative integer counts: ' + issue['reason'])
        ref_x = ref_x.astype(np.int64)
        if ref_genes is not None and keep_names is not None:
            _, r_idx, ref_info = align_genes(keep_names, ref_genes, a_width=len(keep_names),
                                             b_width=ref_x.shape[1],
                                             allow_gene_intersection=allow_gene_intersection)
            if ref_info['only_first']:
                raise ValueError('The reference misses genes of the aligned prediction and control axis')
            ref_x = ref_x[:, r_idx]
        rl = validated_labels(ref_labels, len(ref_x), 'ref_labels')
        if ref_obs_names is not None:
            ref_obs_names = validated_labels(ref_obs_names, len(ref_x), 'ref_obs_names')
        if ref_x.shape[1] != ctrl_x.shape[1]:
            raise ValueError('The reference misses genes of the aligned prediction and control axis')
        ref_blocks = {k: ref_x[rl == k] for k in dict.fromkeys(rl)}
    rows, null_calls = [], []
    for label in dict.fromkeys(groups):
        x = pred_x[groups == label]
        is_null = label == ctrl_label
        row, logx = _block_rows(x, ctrl_x, ctrl_log, ctrl_gap, ctrl_var, ctrl_mean_log, ctrl_depths,
                                ctrl_cols, normalization, is_null, ref_blocks.get(label))
        row['label'] = str(label)
        row['null'] = bool(is_null)
        if ref is not None and label not in ref_blocks:
            row.update(control_mean_depth=float(ctrl_depths.mean()), ref_mean_depth=None,
                       output_mean_depth=float(x.sum(1).mean()), output_vs_ref_depth_ratio=None)
        if is_null and len(x) > 1:
            p = np.nan_to_num(mannwhitneyu(logx, ctrl_log, axis=0, alternative='two-sided',
                                           method='asymptotic').pvalue, nan=1.0)
            called = _bh(p) < fdr
            row.update(null_calls=int(called.sum()), null_rate=float(called.mean()))
            null_calls.append(row)
        rows.append(row)

    def stat(key, fn):
        values = [r[key] for r in rows if r.get(key) is not None]
        return fn(values) if values else None
    # margins: exact row depth multiset on equal cell counts, 2 percent relative otherwise.
    row_fail = [r['label'] for r in rows if (r['row_l1'] > 0 if r['equal_cells'] else r['row_rel_l1'] > .02)]
    gates['margin_error'] = dict(
        passed=not row_fail, row_l1_total=int(sum(r['row_l1'] for r in rows)),
        row_max_err=int(max(r['row_max_err'] for r in rows)), blocks_with_row_error=len(row_fail),
        null_col_l1_total=int(sum(r.get('null_col_l1', 0) for r in rows)),
        col_tv_vs_ref_mean=stat('col_tv_vs_ref', np.mean),
        message='Row depth multiset must equal the control depths (null_col_l1_total reports control labelled block column drift)')
    gates['jensen_and_dispersion'] = _distribution_gate(rows, max_jensen, min_dispersion, max_bridge_drift)
    if ref is not None:
        # Summaries describe matched blocks only, with each block weighted equally.
        matched = [r for r in rows if r.get('ref_mean_depth') is not None]
        for key in ('control_mean_depth', 'ref_mean_depth', 'output_mean_depth', 'output_vs_ref_depth_ratio'):
            values = [r[key] for r in matched if r[key] is not None]
            gates['margin_error'][key] = float(np.mean(values)) if values else None
        summary = gates['margin_error']
        summary['output_vs_ref_depth_ratio'] = (summary['output_mean_depth'] / summary['ref_mean_depth']
            if summary['ref_mean_depth'] is not None and summary['ref_mean_depth'] > 0 else None)
        warned = [r['label'] for r in rows if 'reference_depth_warning' in r]
        gates['margin_error']['reference_depth_warning_blocks'] = warned
        gates['margin_error']['reference_depth_unmatched_blocks'] = [
            r['label'] for r in rows if r.get('ref_mean_depth') is None]
        if warned:
            gates['margin_error']['reference_depth_warning'] = REFERENCE_DEPTH_WARNING
    if null_calls:
        rate = float(np.mean([r['null_rate'] for r in null_calls]))
        gates['null_fp_burden'] = dict(
            passed=rate <= max_null_rate, empty_de_rate=rate, null_discoveries=int(sum(r['null_calls'] for r in null_calls)),
            null_any_discovery_rate=float(np.mean([r['null_calls'] > 0 for r in null_calls])),
            null_blocks=len(null_calls), message='Control-null FP burden: mean R/G across control-labelled blocks after BH correction; not FDR')
    else:
        gates['null_fp_burden'] = dict(passed=None, message=f'No prediction block labelled {ctrl_label!r}; feed held out control cells to enable')
    if families is not None and train_genes is not None:
        test = [str(r['label']) for r in rows if not r['null']]
        overlap = check_family_overlap(list(train_genes), test, families)
        gates['family_overlap'] = dict(passed=bool(overlap['passed']), overlapping_test_genes=overlap['overlapping_test_genes'],
                                       message='Transitive HGNC family overlap between train genes and predicted targets')
    else:
        gates['family_overlap'] = dict(passed=None, message='Supply families and train genes to evaluate')
    failed = [GATE_TITLES[k] for k, g in gates.items() if g['passed'] is False]
    badge = 'PASS' if not failed else f'FAIL ({" / ".join(failed)})'
    if pred_templates is not None and ref_obs_names is not None:
        shared = set(map(str, pred_templates)) & set(map(str, ref_obs_names))
        protocol['template_reference_overlap_count'] = len(shared)
        if shared:
            protocol['template_reference_overlap_warning'] = (
                f'{len(shared)} control template cells are also reference cells; reference-based '
                'checks are not independent of the template')
    return CertifyReport(badge, gates, tuple(rows), protocol)


def certify_files(pred_path, ctrl_path, *, ref_path=None, pert_key='perturbation', ctrl_label='control',
                  layer=None, ctrl_layer=None, pred_layer=None, ref_layer=None,
                  families_path=None, train_path=None, ctrl_key=None, **kwargs):
    """File level entry used by the CLI: .h5ad, .npz and .npy inputs."""
    numeric = {'normalization', 'fdr', 'max_null_rate', 'max_jensen',
               'min_dispersion', 'max_bridge_drift'}
    _validate_parameters(**{k: v for k, v in kwargs.items() if k in numeric})
    pred = load_table(pred_path, pred_layer if pred_layer is not None else layer, backed=True,
                      fallback_to_x=pred_layer is None)
    ctrl = ref = None
    try:
        ctrl = load_table(ctrl_path, ctrl_layer if ctrl_layer is not None else layer, backed=True)
        if ctrl.obs is not None:
            mask = labels(ctrl, ctrl_key or pert_key) == ctrl_label
            if not mask.any():
                raise ValueError(f'No control cells with {pert_key} == {ctrl_label!r}')
            ctrl_x = _rows(ctrl.x, np.flatnonzero(mask))
        else:
            ctrl_x = ctrl.x
        ref = load_table(ref_path, ref_layer if ref_layer is not None else layer, backed=True) if ref_path else None
        families = json.loads(Path(families_path).read_text()) if families_path else None
        train = json.loads(Path(train_path).read_text()) if train_path else None
        return certify(pred.x, ctrl_x, pred_labels=labels(pred, pert_key, 'all'),
                       ref=None if ref is None else ref.x, ref_labels=None if ref is None else labels(ref, pert_key),
                       ctrl_label=ctrl_label, pred_genes=pred.var_names, ctrl_genes=ctrl.var_names,
                       ref_genes=None if ref is None else ref.var_names, families=families, train_genes=train,
                       pred_templates=(np.asarray(pred.obs['celldatum_template'])
                                       if pred.obs is not None and 'celldatum_template' in pred.obs else None),
                       ref_obs_names=None if ref is None or ref.obs is None else np.asarray(ref.obs.index),
                       **kwargs)
    finally:
        pred.close()
        if ctrl is not None:
            ctrl.close()
        if ref is not None:
            ref.close()
