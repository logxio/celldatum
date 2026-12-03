"""Public deterministic count synthesis API."""
import time
import numpy as np
from .margins import integer_counts, apportion, allocate_columns, swap_transport, verify_dual_conservation
from .rook import rook_polish, vector_rank_template
from .ranks import rank_pvalues, transactional_bh_guard
from .._validation import finite_real, check_matrix_memory


def dcdot_emit(ntc_counts, target_cpm, target_z=None, called_mask=None, tested_mask=None, *, method='auto', column_totals=None, polish=True, bh_guard=True, max_polish_genes=32, return_diagnostics=False):
    """Realize predicted gene mass while retaining empirical cell depths.

    target_cpm is normalized to one million before largest remainder column
    allocation, while explicit integer column_totals take precedence. Output
    counts satisfy exact integer row and column conservation. Optional target_z
    guides depth stratified rank refinement under transactional BH protection.
    With target_z=None the default is method='nb'. Select method='copula' to
    reproduce the historical empirical operator. The compatibility names
    'nb_dcdot_v2' and 'legacy_copula' select the same respective algorithms.
    The NB model is conditioned
    on exact margins; its final entries are dependent rather than iid NB draws.
    """
    check_matrix_memory(ntc_counts)
    finite_real('max_polish_genes', max_polish_genes)
    if int(max_polish_genes) != max_polish_genes:
        raise ValueError('max_polish_genes must be a nonnegative integer')
    max_polish_genes = int(max_polish_genes)
    method = {'nb': 'nb_dcdot_v2', 'copula': 'legacy_copula'}.get(method, method)
    start=time.perf_counter()
    ref=integer_counts(ntc_counts)
    n,g=ref.shape
    if method not in ('auto', 'nb_dcdot_v2', 'legacy_copula'):
        raise ValueError('Unknown synthesis method')
    if method == 'nb_dcdot_v2' and target_z is not None:
        raise ValueError('Explicit rank targets use method auto or legacy_copula')
    depth=ref.sum(1)
    if np.any(depth<=0):
        raise ValueError('Every template cell needs positive depth')
    cpm=np.asarray(target_cpm,float)
    if cpm.shape!=(g,) or not np.isfinite(cpm).all() or np.any(cpm<0) or cpm.sum()<=0:
        raise ValueError('Invalid target CPM vector')
    tested=np.ones(g,bool) if tested_mask is None else np.asarray(tested_mask,bool)
    if tested.shape!=(g,):
        raise ValueError('Invalid tested mask')
    columns=apportion(cpm,int(depth.sum())) if column_totals is None else np.asarray(column_totals)
    use_nb = target_z is None and method != 'legacy_copula'
    nb_info = {}
    if use_nb:
        from .nb import NBDCDOT
        x, nb_info = NBDCDOT(ref, reservoir_mask=~tested).emit(columns, return_diagnostics=True)
    else:
        x=allocate_columns(ref,columns)
    if target_z is not None:
        zz=np.asarray(target_z,float)
        if zz.shape!=(g,) or not np.isfinite(zz).all():
            raise ValueError('Invalid target z vector')
        x=vector_rank_template(x,ref,zz,tested)
    if not use_nb:
        x=swap_transport(x,depth,~tested)
    diagnostic=dict(cflip=0,proposed_cflip=0,moves=0,optimized_genes=0,bh_evaluated=False,
                    method='nb_dcdot_v2' if use_nb else 'legacy_copula', **nb_info)
    if called_mask is not None and np.asarray(called_mask).shape!=(g,):
        raise ValueError('Invalid called mask')
    if target_z is not None:
        z=np.asarray(target_z,float)
        if z.shape!=(g,) or not np.isfinite(z).all():
            raise ValueError('Invalid target z vector')
        if polish:
            candidate,info=rook_polish(x,ref,z,tested,max_genes=max_polish_genes)
            diagnostic.update(info)
            if bh_guard and info['moves']:
                x,guard=transactional_bh_guard(x,candidate,lambda a:rank_pvalues(a,ref,tested)[1])
                diagnostic.update(guard,bh_evaluated=True)
            else:
                x=candidate
            if 'rank_error_before' in diagnostic:
                diagnostic['rank_error_after'] = diagnostic['rank_error_proposed'] if diagnostic.get('accepted', True) else diagnostic['rank_error_before']
    if called_mask is not None:
        from scipy.stats import false_discovery_control
        measured=false_discovery_control(rank_pvalues(x,ref,tested)[1])<.05
        diagnostic['requested_call_mismatches']=int(np.count_nonzero(measured!=np.asarray(called_mask,bool)[tested]))
    diagnostic.update(verify_dual_conservation(x,depth,columns),seconds=time.perf_counter()-start)
    if not diagnostic['passed']:
        raise RuntimeError('Dual margin conservation failed')
    return (x,diagnostic) if return_diagnostics else x
