"""Small array and AnnData protocols for external perturbation predictors."""
from functools import wraps
from pathlib import Path
import numpy as np
from scipy import sparse
from .realize import realize_counts
from ._validation import finite_real, check_matrix_memory, align_gene_axes


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    check_matrix_memory(value)
    return value.toarray() if sparse.issparse(value) else np.asarray(value)


def wrap_state_predictions(predictions, control_counts, *, prediction_genes=None,
                           control_genes=None, allow_gene_intersection=False, preserve_cell_structure=False,
                           clip_outliers=False, **kwargs):
    """Compile STATE mean log profiles or per-cell log predictions.

    preserve_cell_structure passes a per-cell prediction matrix to
    realize_counts as reference_cloud, keeping cell level covariance.

    Optional explicit gene names reorder predictions to the count template.
    Gene sets must match exactly. Arrays use log1p library normalization with
    the normalization passed to realize_counts. No model framework is loaded.
    By default every value must lie in the log1p range (with numerical tolerance).
    clip_outliers=True explicitly enables clipping of the aggregate gene mean;
    raw residual clouds retain their ranks and do not acquire rectification bias.
    """
    value = _array(predictions.X if hasattr(predictions, 'X') else predictions)
    control = control_counts.X if hasattr(control_counts, 'X') else control_counts
    if prediction_genes is None and hasattr(predictions, 'var_names'):
        prediction_genes = list(predictions.var_names)
    if control_genes is None and hasattr(control_counts, 'var_names'):
        control_genes = list(control_counts.var_names)
    if (prediction_genes is None) != (control_genes is None):
        raise ValueError('Supply both prediction and control gene axes')
    if value.ndim not in (1, 2) or not value.size or not np.isfinite(value).all():
        raise ValueError('Predictions must be a finite gene vector or cell matrix')
    normalization = kwargs.get('normalization', 1e4)
    finite_real('normalization', normalization, min_inclusive=False)
    alignment = None
    if prediction_genes is not None:
        left, indices, alignment = align_gene_axes(control_genes, prediction_genes,
                                                  a_width=control.shape[1], b_width=value.shape[-1],
                                                  allow_gene_intersection=allow_gene_intersection)
        projected = alignment['only_first'] > 0 or alignment['only_second'] > 0
        if projected:
            full_control = _array(control)
            original_depths = full_control.sum(1)
            control = full_control[:, left]
            shared_depths = control.sum(1)
            if np.any(shared_depths <= 0):
                raise ValueError('Every control cell needs positive shared-axis depth')
            if not clip_outliers and (np.any(value < -1e-6)
                    or np.any(value > np.log1p(normalization)+1e-3)):
                raise ValueError('Log1p predictions outside supported range; set clip_outliers=True')
            linear = np.expm1(np.clip(value, 0, np.log1p(normalization)))
            full_depth, shared_depth = linear.sum(-1), linear[..., indices].sum(-1)
            if np.any(shared_depth <= 0):
                raise ValueError('Prediction has zero mass on the shared gene axis')
            value = np.log1p(linear[..., indices] / np.expand_dims(shared_depth, -1) * normalization)
            alignment.update(control_original_depths=original_depths.tolist(),
                             control_shared_depths=shared_depths.tolist(),
                             discarded_mass=int((original_depths-shared_depths).sum()),
                             prediction_original_normalized_depths=np.asarray(full_depth).tolist(),
                             prediction_shared_normalized_depths=np.asarray(shared_depth).tolist(),
                             prediction_discarded_normalized_mass=np.asarray(full_depth-shared_depth).tolist(),
                             normalization_denominator_policy='shared_axis_per_cell_linear_renormalization')
        else:
            value = value[..., indices]
            alignment['normalization_denominator_policy'] = 'unchanged_full_axis'

    upper = np.log1p(normalization)
    if not clip_outliers:
        if np.any(value < -1e-6) or np.any(value > upper + 1e-3):
            raise ValueError('Log1p predictions must be in [0, log1p(normalization)] '
                             'within tolerances -1e-6 and +1e-3; '
                             'set clip_outliers=True to clip aggregate gene means explicitly')
        value = np.clip(value, 0.0, upper)
    raw_mean = value.mean(0) if value.ndim == 2 else value
    mean_1d = np.clip(raw_mean, 0.0, upper)
    if preserve_cell_structure:
        if value.ndim != 2:
            raise ValueError('preserve_cell_structure needs a per-cell prediction matrix')
        result = (realize_counts(control, mean_1d, reference_cloud=value, **kwargs) if len(value) > 1
                  else realize_counts(control, mean_1d, **kwargs))
    else:
        result = realize_counts(control, mean_1d, **kwargs)
    if alignment is not None:
        result.diagnostics['gene_alignment'] = alignment
    return result


def wrap_anndata_predictor(predictor, *, layer=None, count_layer=None, **realization_options):
    """Wrap a callable returning log profiles into a count AnnData predictor."""
    @wraps(predictor)
    def wrapped(control, *args, **kwargs):
        prediction = predictor(control, *args, **kwargs)
        counts = control.X if layer is None else control.layers[layer]
        result = wrap_state_predictions(prediction, counts,
                                       prediction_genes=list(prediction.var_names) if hasattr(prediction, 'var_names') else None,
                                       control_genes=list(control.var_names) if hasattr(prediction, 'var_names') and hasattr(control, 'var_names') else None,
                                       **realization_options)
        if result.counts.shape[1] != counts.shape[1]:
            left, _, _ = align_gene_axes(list(control.var_names), list(prediction.var_names),
                                         a_width=control.shape[1], b_width=prediction.shape[1],
                                         allow_gene_intersection=True)
            output = control[:, left].copy()
        else:
            output = control.copy()
        output.X = result.counts
        if not hasattr(output, 'layers'):
            output.layers = {}
        if 'counts' in output.layers:
            output.layers['counts'] = result.counts.copy()
        if count_layer is not None:
            output.layers[count_layer] = result.counts.copy()
        if not hasattr(output, 'uns'):
            output.uns = {}
        output.uns['celldatum'] = result.to_dict()
        return output
    return wrapped


def export_celleval_h5ad(adata, path, *, certificate=None, count_layer='counts'):
    """Write realized counts in X and a named layer for cell evaluation tools."""
    from ._core.margins import integer_counts
    obj = adata.copy()
    counts = integer_counts(obj.X)
    obj.X = counts
    if not hasattr(obj, 'layers'):
        obj.layers = {}
    obj.layers[count_layer] = counts.copy()
    if not hasattr(obj, 'uns'):
        obj.uns = {}
    if certificate is not None:
        # JSON keeps nullable metrics portable through HDF5 implementations.
        obj.uns['celldatum_certificate_json'] = certificate.to_json()
    if not hasattr(obj, 'write_h5ad'):
        raise TypeError('The object must expose write_h5ad; install celldatum[anndata] for HDF5 export')
    obj.write_h5ad(str(path))
    return Path(path)
