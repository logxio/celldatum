# CellDatum

CellDatum converts continuous single-cell perturbation predictions into integer UMI counts with exact cell depths and target gene totals. Use the output with PyDESeq2 or edgeR through pertpy while keeping the upstream predictor frozen.

## Run the bundled Perturb-seq example

Run this example from the source distribution or source checkout. The real
`examples/adamson_upr_mini.h5ad` file is included in the source package;
examples and documentation are outside the wheel. Install the AnnData extra
in a dependency-ready environment with `pip install "celldatum[anndata]"`.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import anndata as ad, numpy as np
from scipy import sparse
from celldatum import realize_h5ad, certify_files

h5 = "examples/adamson_upr_mini.h5ad"  # 403 cells x 303 genes (200 control + 3 UPR targets)
mini = ad.read_h5ad(h5)
counts = mini.X.toarray() if sparse.issparse(mini.X) else np.asarray(mini.X)
log_cp10k = np.log1p(counts / np.maximum(counts.sum(1, keepdims=True), 1) * 1e4)
perts = ["ERN1", "HSPA5", "control"]
with TemporaryDirectory(prefix="celldatum-") as work:
    raw_path, count_path = Path(work) / "pred.h5ad", Path(work) / "counts.h5ad"
    ad.AnnData(np.vstack([log_cp10k[mini.obs.perturbation == p].mean(0) for p in perts]),
               obs={"perturbation": perts}, var=mini.var).write_h5ad(raw_path)
    print(certify_files(raw_path, h5).badge)
    out = realize_h5ad(h5, raw_path, count_path)
    rep = certify_files(count_path, h5, ref_path=h5)
    print(rep.badge, out.shape, {k: v["passed"] for k, v in rep.gates.items()})
# FAIL (Non-Integer Matrix)
# PASS (600, 303) {'non_integer': True, 'margin_error': True, 'jensen_and_dispersion': True, 'null_fp_burden': True, 'family_overlap': None}
```

Passing `--preserve-cell-structure` permutes control NB quantiles within cell-depth strata for single-cell clouds (`CellFlow-style CFM`, `Squidiff-style DDPM`, `scGen`); top-2 PC cell correlation reaches 0.772 on sci-Plex2 and 0.902 on Adamson at exact 0 row and gene L1 error.

The smoke test realizes ERN1, HSPA5 and control profiles; the bundled measured file also contains EIF2AK3.


<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quickstart_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/quickstart_light.svg">
  <img alt="False differentially expressed genes on unperturbed H1 human controls: random count samplers versus CellDatum" src="docs/quickstart_light.svg">
</picture>

```bash
pip install "celldatum[anndata]"
celldatum realize CTRL.h5ad PRED.h5ad COUNTS.h5ad
celldatum certify COUNTS.h5ad --ctrl CTRL.h5ad -o report.md --json cert.json
```

`PRED.h5ad` holds continuous `log1p(10000 * counts / cell_depth)` profiles or single-cell clouds; `CTRL.h5ad` supplies raw integer control counts.

## Benchmarks on frozen upstream models

Identical frozen model outputs realized via stochastic count sampling versus `celldatum realize` (`benchmarks/comparisons.csv`, `benchmarks/bio_decision_summary.json`):

| Frozen upstream model or screen | Stochastic count sampler | With `celldatum realize` | Scope |
| :- | :- | :- | :- |
| Unperturbed H1 true null (10,777 genes) | False G2-M Checkpoint in 31 to 32 of 32 seeds | 0 false Hallmark, Reactome or GO-BP pathways (exact identity by construction) | 400-cell template from 18,400 H1 controls |
| 14 fixed predictors (STATE, scGPT, GEARS, CPA-style, LPMs, linear) | 1.254 mean Energy Distance (NB) | 0.800 mean Energy Distance (lower in 134 of 134 pairs) | 134 predictor-setting pairs across 5 Perturb-seq screens (128 genes + reservoir) |
| STATE (*Cell* 2026, frozen official checkpoints) | 1.590 mean Energy Distance (NB) | 0.964 mean Energy Distance (-0.626, lower in 6 of 6 settings) | 6 settings across K562, Jurkat and RPE1 (control-anchored transfer and STATE-shared) |
| 95 external pairs vs empirical template baselines (11 frozen models, 5 screens) | Calibrated `seqgendiff` thinning (shared exact column totals) and unmodified control copy | Outperforms thinning on W1 (95/95), MMD (93/95) and Energy Distance (87/95; STATE 6/6); outperforms control copy on Energy Distance (87/95), Pearson delta (92/95) and directional DE F1 (91/95) | 10,203 target-model panels (128 genes + reservoir; Supplementary Table 7) |
| 3 generative clouds (scGen, CellFlow-style CFM, Squidiff-style DDPM) | 1,236 to 1,889 zero-input false DEGs on sci-Plex2 | 1.0 to 8.2 zero-input false DEGs; lower W1 in 6 of 6 benchmarks | 28 sci-Plex2 doses and 30 Adamson targets (5-fold CV) |
| Adamson UPR CRISPRi (matched 64 vs 64 cells; measured training-half means) | 0.216 to 0.246 DEG F1; 66.6 to 110.8 false Reactome terms | 0.503 DEG F1; 15.3 false Reactome terms (emission upper bound) | 84 targets with >= 64 held-out cells across 23,374 genes |
| Adamson UPR CRISPRi (unmatched 64 vs full pool; measured training-half means) | 0.277 DEG F1 for NB (precision 0.390, recall 0.325) | 0.257 DEG F1 (precision 0.777, recall 0.189) | Same 84 targets against unsubsampled reference pools |
| A549 sci-Plex2 chemical screen (4 drugs, 7 doses) | 768.3 to 1,861.2 DMSO-null false DEGs; 0.440 to 0.581 F1 | 0.19 false DEGs (exact identity at 0.19 DMSO floor); 0.661 F1 | 16 disjoint 1,000 vs 1,000 DMSO splits; 84 dose holdouts |
| sci-Plex2 pseudobulk (PyDESeq2 0.7.0) | Non-identity DMSO null (16 three-way disjoint splits, 2,000 genes): uncalibrated samplers 274.3 to 354.4 false DEGs; calibrated samplers 12.6 to 14.6; `seqgendiff` thinning 2.56 | 2.31 false DEGs (real-vs-real floor 0.13; output differs from its template in about 1,984 gene totals per split); 5-seed perturbed DEG F1 0.734 versus 0.730 for thinning | Nutlin-3a, SAHA, Dexamethasone; four 64-cell pseudobulks per arm; full tables in Supplementary Table 6 |

Point estimates favor `celldatum realize` in 669 of 670 five-metric evaluations against NB sampling (2,000 family-clustered bootstrap replicates); the lone negative point estimate is Norman unseen-double CPA-style HVG Energy Distance (-0.0217, 95% CI -0.113 to +0.280).

## Input and AnnData conventions

For STATE or CellFlow exports using `obs['condition']` and an `NTC` control label:

```bash
celldatum realize CTRL.h5ad PRED.h5ad OUT.h5ad --obs-key condition --control-label NTC --layer counts
celldatum certify OUT.h5ad --ctrl CTRL.h5ad --obs-key condition --control-label NTC --layer counts
```

`--obs-key` and `--control-label` select the perturbation column and control label (`--pert-key` and `--ctrl-label` are supported aliases). For `realize`, `--ctrl-layer` (or `--layer`) selects raw integer control counts, and `--pred-layer` selects continuous predictions in log1p CP10K units (default: `X`, normalization scale set via `-s`). For `certify`, `--ctrl-layer`, `--pred-layer` and `--ref-layer` select per-file layers independently, or `--layer` sets a shared layer name. Output counts are written to both `X` and `layers['counts']`, with numerical summaries and gene alignment stored in `uns['celldatum']`.

Unconstrained external predictions with minor negative boundary excursions or signed residual clouds can pass `--clip-outliers` (`wrap_state_predictions(..., clip_outliers=True)` or `realize_h5ad(..., clip_outliers=True)`), which clips gene means after averaging while preserving unclipped per-cell ranks. Predictions defined on an HVG subset can pass `--allow-gene-intersection` to align onto the shared gene set and record the retained count fraction.

### Large control pools and reference depth diagnostics

`realize_h5ad` evaluates prediction conditions block by block while reusing the fitted control template within a configurable workspace budget (default 3.5 GiB). When realizing counts from large control pools (such as 18,400 H1 cells), pass `--template-cells N --template-seed S` to draw a fixed template subset, and keep downstream differential-expression reference cells disjoint from the template (`celldatum certify` warns if `obs['celldatum_template']` overlaps `--ref`).

When `--ref` supplies measured perturbed cells, `celldatum certify` also compares output and reference mean library sizes across matched conditions, recording `reference_depth_warning` if the output-to-reference depth ratio falls outside `[0.8, 1.25]` (for example under severe cytotoxic RNA capture loss).

## Standalone `.h5ad` diagnostics

`celldatum certify` (`celldatum.certify`) evaluates four default diagnostic checks and exits with status `1` if any active check fails (checks lacking required inputs are marked unevaluated):

1. `non_integer`: verifies finite nonnegative integer counts and nonempty gene support.
2. `margin_error`: verifies sorted cell-depth multiset conservation (`0` L1 error at matched cell counts; `<= 0.02` relative L1 otherwise).
3. `jensen_and_dispersion`: checks that every condition satisfies absolute log1p mean shift `<= --max-jensen` (default `0.05`), dispersion retention `>= --min-dispersion` (default `0.5`) and near-null drift `<= --max-bridge-drift` (default `0.05`).
4. `null_fp_burden`: bounds the mean fraction `R / G` of Benjamini-Hochberg significant genes (`q < --fdr`, default `0.05`) across control-labelled blocks (`<= --max-null-rate`, default `0.05`). Note that `R / G` measures the called-gene fraction per control block rather than classical `FDR = E[V / max(R, 1)]`.

Supplying `--families` and `--train-genes` activates an optional fifth check (`family_overlap`) that verifies zero overlap across transitive HGNC gene-family components.

## Downstream differential expression

Realized `.h5ad` files store cells by genes with nonnegative integer counts in `X` and `layers['counts']`, compatible with [pertpy](https://pertpy.readthedocs.io/) and [PyDESeq2](https://pydeseq2.readthedocs.io/en/stable/). Aggregate raw counts by condition and biological replicate before fitting negative binomial generalized linear models.

Cells realized from a single control template share empirical library sizes and baseline ranks and do not constitute independent biological replicates. In the sci-Plex2 pseudobulk benchmark, partitioning one 256-cell realization into four 64-cell technical pseudobulks preserved treated-only `CV^2` ratios relative to held-out cells (`0.931` to `1.103`), whereas realizing four disjoint 64-cell templates against the same fixed target mean contracted variance (`0.503` to `0.624`). Multi-donor or multi-replicate biological inference still requires independent biological replicates.

## Installation, dependencies and testing

CellDatum 0.2.0 runs on Python 3.10+ with NumPy (`>= 1.24`) and SciPy (`>= 1.11`) as its sole core dependencies (no PyTorch or JAX required; 0.47 to 0.79 s warm log1p inversion and 1.89 to 4.83 s end-to-end realization per 800-cell by 2,000-gene condition on one CPU thread within 186 MiB peak RSS). Optional extras provide AnnData I/O (`celldatum[anndata]`), linear and LightGBM cis-trans predictors (`celldatum[basis]`) and TabPFN residual models (`celldatum[tabpfn]`).

```bash
pip install -e ".[dev,anndata]"
python -m pytest -q
```

MIT License. Author: Yan Su `<hi@yansu.me>`.
