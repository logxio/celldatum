import itertools
import numpy as np
import pytest
from scipy.stats import nbinom, poisson
from celldatum._core.api import dcdot_emit
from celldatum._core.nb import balance_nb, nll_increment
from celldatum._core.moments import expected_log1p_nb, invert_log_mean


def test_default_selects_nb_and_null_is_exact():
    x=np.random.default_rng(91).poisson(2,(31,23))
    y,diag=dcdot_emit(x,x.sum(0),return_diagnostics=True)
    assert diag['method']=='nb_dcdot_v2'
    assert np.array_equal(x,y)
    assert diag['row_l1']==diag['column_l1']==0


def test_changed_target_deterministic_and_both_margins():
    x=np.random.default_rng(4).poisson(1,(41,27))
    w=x.sum(0)*np.linspace(.2,3,27)
    a,d=dcdot_emit(x,w,return_diagnostics=True)
    b=dcdot_emit(x,w)
    assert np.array_equal(a,b)
    assert d['row_l1']==d['column_l1']==0
    assert np.issubdtype(a.dtype,np.integer) and a.min()>=0


def test_reservoir_preserves_other_columns_when_capacity_suffices():
    y=np.array([[8,2,6],[2,3,4]])
    out,moves=balance_nb(y,y.sum(1)+[-5,5],np.ones(y.shape)*4,np.ones(3)*.2,[True,False,False])
    assert moves==5 and np.array_equal(out[:,1:],y[:,1:])
    assert np.array_equal(out.sum(0),y.sum(0))


@pytest.mark.parametrize('alpha',[0.,.2,1.,3.])
def test_increment_equals_exact_log_probability(alpha):
    k=np.arange(12);mu=np.full(12,2.5)
    dist=poisson(mu) if alpha==0 else nbinom(1/alpha,1/(1+alpha*mu))
    np.testing.assert_allclose(nll_increment(k,mu,alpha),dist.logpmf(k)-dist.logpmf(k+1),atol=1e-12)


def test_convex_pair_allocation_matches_exhaustive_optimum():
    y=np.array([[4,3,2],[1,2,1]])
    mu=np.array([[3.,2.,2.],[2.,3.,1.]])
    alpha=np.array([.2,.5,.8])
    out,_=balance_nb(y,[6,7],mu,alpha,[False]*3)
    def loss(z):
        return -nbinom.logpmf(z,1/alpha,1/(1+alpha*mu)).sum()
    candidates=[]
    for take in itertools.product(range(5),range(4),range(3)):
        if sum(take)==3:
            z=y.copy();z[0]-=take;z[1]+=take;candidates.append(loss(z))
    assert loss(out)==pytest.approx(min(candidates))


@pytest.mark.parametrize('alpha',[0.,.2,2.])
def test_log_moment_matches_sum_and_inverse(alpha):
    mu=3.7;k=np.arange(2000)
    p=poisson.pmf(k,mu) if alpha==0 else nbinom.pmf(k,1/alpha,1/(1+alpha*mu))
    y=expected_log1p_nb(mu,alpha)
    assert y==pytest.approx(float(p @ np.log1p(k)),abs=1e-9)
    assert invert_log_mean(y,alpha)==pytest.approx(mu,rel=1e-8)
    assert np.expm1(y)<mu


def test_normalized_depth_mixture_inverse():
    depths=np.array([800.,2000.,8000.]);q=750.;alpha=.8
    y=expected_log1p_nb(depths*q/1e6,alpha,1e4/depths)
    assert invert_log_mean(y,alpha,depths,1e4)==pytest.approx(q,rel=1e-8)


def test_explicit_rank_compatibility():
    x=np.random.default_rng(9).poisson(3,(20,12));w=np.arange(1,13);z=np.zeros(12)
    assert np.array_equal(dcdot_emit(x,w,z),dcdot_emit(x,w,z,method='legacy_copula'))
    with pytest.raises(ValueError):dcdot_emit(x,w,method='unknown')


def test_previously_unexpressed_gene_can_receive_mass():
    x=np.random.default_rng(19).poisson(2,(40,12));x[:,-1]=0
    columns=x.sum(0);columns[0]-=30;columns[-1]=30
    y,proof=dcdot_emit(x,np.ones(12),column_totals=columns,return_diagnostics=True)
    assert y[:,-1].sum()==30 and np.count_nonzero(y[:,-1])>1
    assert proof['row_l1']==proof['column_l1']==0


def test_nb_column_validation():
    x=np.ones((4,6),dtype=int)
    with pytest.raises(ValueError):dcdot_emit(x,np.ones(6),column_totals=np.full(6,np.nan))


def test_original_coexpression_neighbours_preserved():
    from celldatum._core.nb import cdf, NBDCDOT
    rng = np.random.default_rng(246)
    x = rng.poisson(rng.uniform(.1, 8, (1, 129)), (47, 129))
    model = NBDCDOT(x)
    norm = x / x.sum(1)[:, None]
    centered = norm - norm.mean(0)
    standardized = centered / np.maximum(np.linalg.norm(centered, axis=0), 1e-15)
    mu = x.sum(1)[:, None] * x.sum(0)[None, :] / x.sum()
    expected = np.empty_like(norm)
    for k in range(x.shape[1]):
        cor = standardized[:, k] @ standardized
        cor[k] = 0
        neighbours = np.argsort(-abs(cor), kind='stable')[:int(np.sqrt(x.shape[1]))]
        score = standardized[:, neighbours] @ cor[neighbours]
        order = np.lexsort((np.arange(len(x)), x.sum(1), score, norm[:, k]))
        within = np.empty(len(x))
        for value in np.unique(x[:, k]):
            tied = order[x[order, k] == value]
            within[tied] = (np.arange(len(tied)) + .5) / len(tied)
        lo = cdf((x[:, k]-1)[:, None], mu[:, k, None], model.alpha[k])[:, 0]
        hi = cdf(x[:, k, None], mu[:, k, None], model.alpha[k])[:, 0]
        expected[:, k] = lo + (hi-lo)*within
    assert np.array_equal(model.u, np.clip(expected, np.finfo(float).eps, 1-np.finfo(float).eps))
