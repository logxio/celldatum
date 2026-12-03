"""Create three mean-log predictions from bundled measured Adamson counts."""
from pathlib import Path
import anndata as ad
import numpy as np
from scipy import sparse
root=Path(__file__).resolve().parent
h5=root/'examples/adamson_upr_mini.h5ad'
mini=ad.read_h5ad(h5 if h5.is_file() else root/'celldatum/examples/adamson_upr_mini.h5ad')
x=mini.X.toarray() if sparse.issparse(mini.X) else np.asarray(mini.X)
log=np.log1p(x/np.maximum(x.sum(1,keepdims=True),1)*1e4)
perts=['ERN1','HSPA5','control']
ad.AnnData(np.vstack([log[mini.obs.perturbation==p].mean(0) for p in perts]),
           obs={'perturbation':perts},var=mini.var).write_h5ad(root/'mini_predictions.h5ad')
print('Prepared three measured mean-log profiles')
