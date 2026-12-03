"""Native .h5ad, .npz and .npy tables for the command line gates."""
from dataclasses import dataclass
import json
import numpy as np
from scipy import sparse
from .adapters import wrap_state_predictions
from ._core.margins import integer_counts
from .realize import realize_counts
from ._validation import (finite_real, check_matrix_memory, validated_labels,
                          align_gene_axes)

_finite_number = finite_real


@dataclass
class Table:
    x: object
    obs: object = None
    var_names: object = None
    owner: object = None

    def close(self):
        if self.owner is not None and self.owner.isbacked:
            self.owner.file.close()


def dense(x):
    check_matrix_memory(x)
    if hasattr(x, 'to_memory'):
        x = x.to_memory()
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def load_table(path, layer=None, *, backed=False, fallback_to_x=False):
    """Load a table; backed H5AD keeps prediction counts on disk until block selection."""
    path = str(path)
    if path.endswith('.h5ad'):
        try:
            import anndata as ad
        except ImportError as exc:
            raise ImportError('Install celldatum[anndata] to read .h5ad files') from exc
        adata = ad.read_h5ad(path, backed='r' if backed else None)
        try:
            x = (adata.X if layer is None or (fallback_to_x and layer not in adata.layers)
                 else adata.layers[layer])
            return Table(x, adata.obs, [str(v) for v in adata.var_names], adata)
        except BaseException:
            if adata.isbacked:
                adata.file.close()
            raise
    value = np.load(path, allow_pickle=False, mmap_mode='r')
    if isinstance(value, np.lib.npyio.NpzFile):
        with value:
            return Table(value['counts'].copy())
    return Table(value)


def labels(table, key, default='all'):
    if table.obs is None:
        return validated_labels(None, table.x.shape[0], default=default)
    if key not in table.obs:
        raise KeyError(f'obs key {key!r} is missing; available columns: {list(table.obs.columns)!r}')
    return validated_labels(np.asarray(table.obs[key]), table.x.shape[0], name=f'obs[{key!r}]')


def align_genes(a_names, b_names, *, a_width=None, b_width=None, allow_gene_intersection=False):
    """Align unique axes in first-axis order; intersection requires explicit consent."""
    return align_gene_axes(a_names, b_names, a_width=a_width, b_width=b_width,
                           allow_gene_intersection=allow_gene_intersection)


def _rows(matrix, indices):
    """Select rows while a backed matrix is still on disk, before any dense conversion."""
    shape = (len(indices), matrix.shape[1])
    class Shape:
        pass
    planned = Shape()
    planned.shape, planned.dtype = shape, getattr(matrix, 'dtype', np.float64)
    check_matrix_memory(planned)
    return matrix[indices]


def realize_h5ad(control_path, prediction_path, output_path, *, pert_key='perturbation',
                 ctrl_key=None, ctrl_label='control', layer=None, ctrl_layer=None, pred_layer=None, normalization=1e4,
                 preserve_cell_structure=False, clip_outliers=False, template_cells=None,
                 template_seed=0, allow_gene_intersection=False, prediction_space='log1p'):
    """Compile prediction blocks with disk-backed input and bounded dense workspaces.

    Gene sets match by default. Explicit intersection projects counts onto shared
    genes and renormalizes each prediction row in linear normalized space onto
    the shared axis; all discarded mass and denominator choices are recorded.
    """
    finite_real('normalization', normalization, min_inclusive=False)
    if prediction_space not in ('log1p', 'cpm'):
        raise ValueError("prediction_space must be 'log1p' or 'cpm'")
    if prediction_space == 'cpm' and (preserve_cell_structure or clip_outliers):
        raise ValueError('CPM input does not support log-cloud structure or log clipping')
    if template_cells is not None and (isinstance(template_cells, (bool, np.bool_))
            or not isinstance(template_cells, (int, np.integer)) or template_cells < 1):
        raise ValueError('template_cells must be a positive non-boolean integer')
    if (isinstance(template_seed, (bool, np.bool_)) or not isinstance(template_seed, (int, np.integer))
            or template_seed < 0):
        raise ValueError('template_seed must be a non-negative non-boolean integer')
    try:
        import anndata as ad
    except ImportError as exc:
        raise ImportError('Install celldatum[anndata] to realize .h5ad files') from exc
    if layer is not None and ctrl_layer is not None and layer != ctrl_layer:
        raise ValueError('--layer and --ctrl-layer must agree when both are specified')
    ctrl = load_table(control_path, ctrl_layer if ctrl_layer is not None else layer, backed=True)
    pred = None
    try:
        pred = load_table(prediction_path, pred_layer, backed=True)
        if len(pred.x.shape) == 1:
            pred.x = pred.x.reshape(1, -1)
        for name, table in (('Control', ctrl), ('Prediction', pred)):
            if len(table.x.shape) != 2 or not all(table.x.shape):
                raise ValueError(f'{name} input must be a nonempty cells x genes matrix')
        ctrl_mask = labels(ctrl, pert_key if ctrl_key is None else ctrl_key, ctrl_label) == ctrl_label
        if not ctrl_mask.any():
            raise ValueError(f'No control cells with {ctrl_key or pert_key} == {ctrl_label!r}')
        ctrl_rows = np.flatnonzero(ctrl_mask)
        if template_cells is not None and template_cells < len(ctrl_rows):
            ctrl_rows = np.sort(np.random.default_rng(int(template_seed)).choice(
                ctrl_rows, size=int(template_cells), replace=False))
        alignment = align_genes(ctrl.var_names, pred.var_names, a_width=ctrl.x.shape[1],
                                b_width=pred.x.shape[1], allow_gene_intersection=allow_gene_intersection)
        if alignment is None:
            if ctrl.x.shape[1] != pred.x.shape[1]:
                raise ValueError('Prediction and control gene axes differ and carry no names')
            left = right = np.arange(ctrl.x.shape[1])
            report = dict(common=len(left), only_first=0, only_second=0)
        else:
            left, right, report = alignment
        x_full = integer_counts(dense(_rows(ctrl.x, ctrl_rows)))
        original_depths = x_full.sum(1)
        x = x_full[:, left]
        shared_depths = x.sum(1)
        if np.any(shared_depths <= 0):
            raise ValueError('Every control cell needs positive depth on the shared gene axis')
        names = None if ctrl.var_names is None else [ctrl.var_names[i] for i in left]
        groups = labels(pred, pert_key, 'prediction')
        unique = list(dict.fromkeys(groups))
        # Sparse output, vstack and the counts layer all remain live at output assembly.
        output_estimate = len(unique) * x.shape[0] * x.shape[1] * 16 * 4
        if output_estimate + x.nbytes * 32 > int(3.5 * 1024**3):
            raise MemoryError('Estimated H5AD output plus realization workspace exceeds the memory budget')
        template_ids = (np.asarray(ctrl.obs.index)[ctrl_rows] if ctrl.obs is not None
                        else np.arange(len(x)).astype(str))
        blocks, obs_rows, certificates, coupling_modes = [], [], {}, []
        prediction_depths, prediction_shared, discarded = [], [], []
        projected = report['only_first'] > 0 or report['only_second'] > 0
        for label in unique:
            value_full = dense(_rows(pred.x, np.flatnonzero(groups == label))).astype(float)
            if not np.isfinite(value_full).all():
                raise ValueError('Predictions must be finite')
            value = value_full[:, right]
            if projected:
                if prediction_space == 'log1p':
                    if not clip_outliers and (np.any(value_full < -1e-6)
                            or np.any(value_full > np.log1p(normalization) + 1e-3)):
                        raise ValueError('Log1p predictions outside supported range; set clip_outliers=True')
                    linear = np.expm1(np.clip(value_full, 0, np.log1p(normalization)))
                else:
                    if np.any(value_full < 0):
                        raise ValueError('CPM predictions must be nonnegative')
                    linear = value_full
                full_depth, shared_depth = linear.sum(1), linear[:, right].sum(1)
                if np.any(shared_depth <= 0):
                    raise ValueError('Prediction has zero mass on the shared gene axis')
                prediction_depths.extend(full_depth.tolist())
                prediction_shared.extend(shared_depth.tolist())
                discarded.extend((full_depth-shared_depth).tolist())
                if prediction_space == 'log1p':
                    value = np.log1p(linear[:, right] / shared_depth[:, None] * normalization)
            actual_preserve = preserve_cell_structure and len(value) > 1
            if prediction_space == 'cpm':
                result = realize_counts(x, target_cpm=value.mean(0), normalization=normalization)
            else:
                result = wrap_state_predictions(value, x, normalization=normalization,
                                                clip_outliers=clip_outliers,
                                                preserve_cell_structure=actual_preserve)
            blocks.append(sparse.csr_matrix(result.counts))
            obs_rows += [(f'{label}__{cell}', label, cell) for cell in template_ids]
            certificates[str(label)] = result.to_dict()
            coupling_modes.append('reference_cloud_rank' if actual_preserve else 'control_copula')
        import pandas as pd
        obs = pd.DataFrame({pert_key: [r[1] for r in obs_rows], 'celldatum_template': [r[2] for r in obs_rows]},
                           index=[r[0] for r in obs_rows])
        var = pd.DataFrame(index=names if names is not None else [str(i) for i in range(x.shape[1])])
        out = ad.AnnData(X=sparse.vstack(blocks).tocsr(), obs=obs, var=var)
        out.layers['counts'] = out.X.copy()
        report.update(allow_gene_intersection=bool(allow_gene_intersection),
                      normalization_denominator_policy=('shared_axis_per_cell_linear_renormalization'
                                                        if projected else 'unchanged_full_axis'),
                      control_original_depths=original_depths.tolist(),
                      control_shared_depths=shared_depths.tolist(),
                      discarded_mass=int((original_depths-shared_depths).sum()),
                      prediction_original_normalized_depths=prediction_depths,
                      prediction_shared_normalized_depths=prediction_shared,
                      prediction_discarded_normalized_mass=discarded)
        modes = set(coupling_modes)
        out.uns['celldatum'] = dict(
            schema='celldatum.realize.v1',
            method=('arithmetic_cpm' if prediction_space == 'cpm' else 'inverse_control_calibrated')+'+nb_dcdot_v2',
            coupling=next(iter(modes)) if len(modes) == 1 else 'mixed',
            prediction_space=prediction_space,
            n_perturbations=len(certificates), template_cells=int(len(x)), genes=int(x.shape[1]),
            template_cells_used=int(len(x)), template_seed=int(template_seed),
            row_depth_max_err=max(c['row_depth_max_err'] for c in certificates.values()),
            col_sum_max_err=max(c['col_sum_max_err'] for c in certificates.values()),
            gene_alignment=report, certificate_json=json.dumps(certificates, allow_nan=False))
        out.write_h5ad(str(output_path))
        return out
    finally:
        ctrl.close()
        if pred is not None:
            pred.close()
