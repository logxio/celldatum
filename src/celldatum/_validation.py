"""Shared public input validation, before conversion or statistical work."""
from numbers import Real
import numpy as np

MAX_WORKING_BYTES = int(3.5 * 1024**3)


def finite_real(name, value, *, minimum=0, maximum=None,
                min_inclusive=True, max_inclusive=True):
    lower = '>=' if min_inclusive else '>'
    upper = '<=' if max_inclusive else '<'
    bounds = f'{lower} {minimum}'
    if maximum is not None:
        bounds += f' and {upper} {maximum}'
    message = f'{name} must be a finite non-boolean real number {bounds}'
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(message)
    try:
        valid = np.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(message) from None
    if (not valid or (value < minimum if min_inclusive else value <= minimum)
            or (maximum is not None and (value > maximum if max_inclusive else value >= maximum))):
        raise ValueError(message)
    return value


def check_matrix_memory(x, *, arrays=32, max_bytes=MAX_WORKING_BYTES):
    """Bound estimated dense workspace from shape/dtype/nnz, before toarray()."""
    shape = getattr(x, 'shape', np.shape(x))
    if len(shape) not in (1, 2) or not all(shape):
        raise ValueError('Input must be a nonempty gene vector or cells x genes matrix')
    dtype = np.dtype(getattr(x, 'dtype', np.float64))
    elements = int(np.prod(shape, dtype=object))
    nnz = int(getattr(x, 'nnz', 0))
    estimate = elements * max(dtype.itemsize, 8) * arrays + nnz * (dtype.itemsize + 16)
    finite_real('max_working_bytes', max_bytes, min_inclusive=False)
    if estimate > min(max_bytes, MAX_WORKING_BYTES):
        raise MemoryError(f'Estimated dense workspace {estimate} bytes exceeds the memory budget')
    return estimate


def validated_labels(values, n, name='labels', default='all'):
    if values is None:
        return np.full(n, default, object)
    value = np.asarray(values, dtype=object)
    if value.ndim != 1 or len(value) != n:
        raise ValueError(f'{name} must be one-dimensional with {n} entries')
    for item in value:
        if item is None or item is np.ma.masked or type(item).__name__ in ('NAType', 'NaTType'):
            raise ValueError(f'{name} must not contain missing labels')
        try:
            missing = bool(item != item)
        except (TypeError, ValueError):
            raise ValueError(f'{name} must contain scalar, nonmissing labels') from None
        if missing:
            raise ValueError(f'{name} must not contain missing labels')
        try:
            hash(item)
        except TypeError:
            raise ValueError(f'{name} must contain scalar, hashable labels') from None
    return value


def validate_gene_axis(names, width=None, name='gene axis'):
    if names is None:
        return None
    value = validated_labels(names, len(names), name)
    if width is not None and len(value) != width:
        raise ValueError(f'{name} names must match array width {width}')
    if len(set(value)) != len(value):
        raise ValueError(f'{name} must contain unique gene names; duplicate genes are ambiguous')
    if not len(value):
        raise ValueError(f'{name} must be nonempty')
    return value.tolist()


def align_gene_axes(a, b, *, a_width=None, b_width=None, allow_gene_intersection=False):
    a = validate_gene_axis(a, a_width, 'First gene axis')
    b = validate_gene_axis(b, b_width, 'Second gene axis')
    if a is None and b is None:
        return None
    if a is None or b is None:
        raise ValueError('Supply both named gene axes')
    index = {g: i for i, g in enumerate(b)}
    pairs = [(i, index[g]) for i, g in enumerate(a) if g in index]
    if not pairs:
        raise ValueError('Prediction and control share no genes')
    if not allow_gene_intersection and set(a) != set(b):
        raise ValueError('Gene sets must match; set allow_gene_intersection=True to project onto shared genes')
    return (np.array([p[0] for p in pairs], dtype=np.int64),
            np.array([p[1] for p in pairs], dtype=np.int64),
            dict(common=len(pairs), only_first=len(a)-len(pairs), only_second=len(b)-len(pairs)))
