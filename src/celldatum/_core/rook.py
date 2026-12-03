"""Zero sum two by two transport through a non tested gene reservoir."""
import numpy as np
from .ranks import wilcoxon_z
from .._validation import finite_real


def rook_move(counts, r, s, g, h, amount):
    """Apply [[-k,+k],[+k,-k]] to cells r,s and genes g,h."""
    x = np.asarray(counts)
    finite_real('amount', amount)
    if r == s or g == h or amount < 0 or int(amount) != amount:
        raise ValueError('Invalid rook move')
    k = int(amount)
    if x[r, g] < k or x[s, h] < k:
        raise ValueError('Insufficient rook capacity')
    out = x.copy()
    out[r, g] -= k
    out[s, g] += k
    out[r, h] += k
    out[s, h] -= k
    return out


def rook_polish(counts, reference_counts, target_z, tested_mask, *, max_genes=32, steps=4):
    """Improve selected signed rank targets using depth neighbouring cell pairs.

    Every 2 by 2 zero sum exchange preserves exact row depths and column totals
    while monotonically reducing signed Wilcoxon rank target discrepancy.
    """
    for name, value in (('max_genes', max_genes), ('steps', steps)):
        finite_real(name, value)
        if int(value) != value:
            raise ValueError(f'{name} must be a nonnegative integer')
    max_genes, steps = int(max_genes), int(steps)
    x = np.asarray(counts, dtype=np.int64).copy()
    ref = np.asarray(reference_counts)
    zt = np.asarray(target_z, float)
    tested = np.asarray(tested_mask, bool)
    depth = x.sum(1)
    rd = ref.sum(1)
    reservoir = np.flatnonzero(~tested & (x.sum(0) > 0))
    if not len(reservoir) or not max_genes:
        return x, dict(moves=0, optimized_genes=0)
    h = int(reservoir[np.argmax(x[:, reservoir].sum(0))])
    order = np.argsort(depth, kind='stable')
    moves = 0
    error_before = error_after = 0.
    gs = np.flatnonzero(tested & np.isfinite(zt) & (zt != 0))
    gs = gs[np.argsort(-abs(zt[gs]), kind='stable')[:max_genes]]
    for g in gs:
        refs = np.sort(np.log1p(ref[:, g] * (1e6 / rd)))
        def objective(v):
            return abs(wilcoxon_z(np.log1p(v * (1e6 / depth)), refs) - zt[g])
        current = objective(x[:, g])
        error_before += current
        for _ in range(steps):
            best = None
            # Concentrate or disperse mass within nearby depth strata.
            pairs = []
            for offset in (0, 1):
                local = order[offset:len(order) - (len(order) - offset) % 2]
                pairs.extend([(local[::2],local[1::2]),(local[1::2],local[::2])])
            for a,b in pairs:
                valid = (x[a, g] > 0) & (x[b, h] > 0) & (abs(depth[a] - depth[b]) <= .02 * np.maximum(depth[a], depth[b]))
                aa=a[valid]
                bb=b[valid]
                if not len(aa):
                    continue
                capacity=np.minimum(x[aa,g],x[bb,h])
                for divisor in (1, 2, 4, 8):
                    k=np.maximum(1,capacity//divisor)
                    drift=np.cumsum(k * (1. / depth[bb] - 1. / depth[aa]))
                    prefixes=np.unique(np.r_[1, np.minimum([4, 16, 64], len(aa)), len(aa)])
                    for size in prefixes:
                        # Preserve arithmetic CPM means as well as integer margins.
                        if abs(drift[size-1]) * 1e6 / len(x) > 1e-12:
                            continue
                        av=aa[:size]
                        bv=bb[:size]
                        kv=k[:size]
                        v=x[:,g].copy()
                        v[av]-=kv
                        v[bv]+=kv
                        error=objective(v)
                        if error < current - 1e-12 and (best is None or error < best[0]):
                            best=(error,av,bv,kv,v)
            if best is None:
                break
            current,aa,bb,k,v=best
            x[:,g]=v
            x[aa,h]+=k
            x[bb,h]-=k
            moves+=len(aa)
        error_after += current
    return x, dict(moves=moves, optimized_genes=len(gs), rank_error_before=error_before,
                   rank_error_proposed=error_after)




def vector_rank_template(counts, reference_counts, target_z, tested_mask):
    """Choose occupancy jointly for all tested columns with a vector rank model.

    The occupancy search approximates positive value ties as distinct and
    retains the exact pooled zero tie term. Actual integer statistics remain
    authoritative in the subsequent BH transaction and benchmark.
    """
    x=np.asarray(counts,dtype=np.int64).copy()
    ref=np.asarray(reference_counts)
    depth=ref.sum(1)
    n=len(x)
    m=len(ref)
    rd=ref.sum(1)
    genes=np.flatnonzero(np.asarray(tested_mask,bool)&(x.sum(0)>0)&np.isfinite(target_z)&(np.asarray(target_z)!=0))
    order=np.argsort(depth,kind='stable')
    row_rank=np.argsort(order)
    for lo in range(0,len(genes),256):
        gs=genes[lo:lo+256]
        total=x[:,gs].sum(0)
        mu=total/depth.sum()*1e6
        reference=ref[:,gs]*(1e6/rd[:,None])
        zero=(reference==0).sum(0)
        goal=np.asarray(target_z)[gs]
        best_error=np.full(len(gs),np.inf)
        best_k=np.full(len(gs),n,np.int64)
        grid=np.unique(np.r_[1,np.linspace(1,n,64).astype(int)])
        for kk in grid:
            k=np.minimum(kk,total)
            level=mu*n/np.maximum(k,1)
            below=(reference<level[None,:]).sum(0)
            equal=(reference==level[None,:]).sum(0)
            u=k*(below+.5*equal)+(n-k)*zero*.5
            ties=(zero+n-k).astype(float)**3-(zero+n-k)
            variance=n*m/12*(n+m+1-ties/((n+m)*(n+m-1)))
            delta=u-n*m/2
            z=np.sign(delta)*np.maximum(abs(delta)-.5,0)/np.sqrt(np.maximum(variance,1e-20))
            error=abs(z-goal)
            better=error<best_error
            best_error[better]=error[better]
            best_k[better]=k[better]
        # Uniform quantile placement avoids confounding occupancy with depth.
        previous=np.floor(row_rank[:,None]*best_k[None,:]/n)
        following=np.floor((row_rank[:,None]+1)*best_k[None,:]/n)
        active=following>previous
        weights=active*depth[:,None]
        ideal=weights/weights.sum(0)*total[None,:]
        values=np.floor(ideal).astype(np.int64)
        left=total-values.sum(0)
        sorted_rows=np.argsort(-(ideal-values),axis=0,kind='stable')
        rr,cc=np.nonzero(np.arange(n)[:,None]<left[None,:])
        values[sorted_rows[rr,cc],cc]+=1
        x[:,gs]=values
    return x
