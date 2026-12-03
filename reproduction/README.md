# Reproducing CellDatum 0.2.0 Analyses and Figures

Place the extracted `Supplementary_Data_CellDatum_0.2.0/` archive beside this repository checkout (or pass `CELLDATUM_FIGURE_INPUTS=/path/to/figure_inputs`). All six main figures (Fig. 1 to Fig. 6), Extended Data Fig. 1 and archived benchmark verifications run offline without network access or model training.

## Installation, unit tests and figure generation

Use Python 3.10+ with `NumPy`, `SciPy`, `AnnData`, `pandas`, `Matplotlib` and `pytest` installed (`pyCirclize`, `Marsilea`, `PyMuPDF` and `Pillow` are also used by the figure scripts; Arial is the default figure font with automatic fallback to system sans-serif fonts). From the repository root:

```sh
pip install -e ".[dev,anndata]"
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -p no:cacheprovider tests -q
python prepare_mini_adamson.py
celldatum realize examples/adamson_upr_mini.h5ad mini_predictions.h5ad mini_counts.h5ad
celldatum certify mini_counts.h5ad --ctrl examples/adamson_upr_mini.h5ad --ref examples/adamson_upr_mini.h5ad --json mini_certificate.json -o mini_certificate.md
CELLDATUM_FIGURE_INPUTS=../Supplementary_Data_CellDatum_0.2.0/figure_inputs sh editorial_figures/run.sh
```

- The test suite passes `649` tests with `anndata` installed (`613 passed, 14 skipped` in a minimal `NumPy + SciPy` environment).
- The mini Adamson example generates a `600 x 303` integer count matrix with zero cell-depth and gene-total error.
- `editorial_figures/run.sh` builds `fig1.pdf` through `fig6.pdf` and `ext_fig1_basis.pdf` (plus 300 DPI PNGs) in `editorial_figures/`. A custom data location can be passed via `CELLDATUM_FIGURE_INPUTS=/path/to/figure_inputs sh editorial_figures/run.sh`.

## Minimal NumPy/SciPy numerical and Table S6 / S7 verification

In a minimal environment containing only `NumPy` and `SciPy` (plus `pandas` for CSV table checks), run from `CellDatum_0.2.0/`:

```sh
python reproduction/verify_quadrature_and_timing.py --json quadrature_and_timing.json
python reproduction/external95_template_baselines/run_external95_template_baselines.py --verify-archived ../Supplementary_Data_CellDatum_0.2.0
```

`reproduction/operator_ablation_and_nonidentity_pydeseq2/exact_w1.py` provides the exact rational-breakpoint empirical Wasserstein-1 implementation and 27 independent `scipy.stats.wasserstein_distance` oracle checks underlying Supplementary Table 6. `Supplementary_Data_CellDatum_0.2.0/figure_inputs/FIGURE_INPUTS.json` and `CSV_FALLBACKS.json` index all figure source tables. Optional file integrity lists (`SHA256_MANIFEST.txt`) are included at each archive root.

## Full upstream recomputation from public Perturb-seq and sci-Plex2 datasets

Re-running upstream model fitting and full-screen differential-expression pipelines uses public single-cell datasets outside the compact supplementary archives:

| Analysis script | Upstream public inputs | Archived outputs in Supplementary Data |
| :--- | :--- | :--- |
| `pydeseq_experiments.py` | Full A549 sci-Plex2 counts and split indices on the control-selected 2,000-gene axis (`PyDESeq2 0.7.0`) | `additional_benchmarks/` PyDESeq2 summaries |
| `operator_ablation_and_nonidentity_pydeseq2/*.py` | Five-fold generator clouds (`scGen`, `PCA-CFM`, `Latent-DDPM` on Adamson and sci-Plex2) and sci-Plex2 2,000-gene counts (`CELLDATUM_S6_GENERATIVE_DIR`, `CELLDATUM_S6_SCIPLEX_DIR`, `CELLDATUM_S6_OUT`) | `Supplementary_Table_6.csv` and `operator_ablation_and_nonidentity_pydeseq2/` |
| `vcc_fano_and_log1p_baseline/experiment.py` | Full Adamson UPR `.h5ad`, sci-Plex2 inputs, five-fold scGen clouds and archived Enrichr GMT libraries (`MSigDB_Hallmark_2020`, `Reactome_2022`, `GO_Biological_Process_2023`) | `vcc_fano_and_log1p_baseline/` |
| `external95_template_baselines/run_external95_template_baselines.py` | Frozen predictor panels (`--run --panel-bundle` and `--s12-dir`) across five Perturb-seq screens | `Supplementary_Table_7_external95_template_baselines.csv` and `external95_template_baselines/` |
| `continuity.py`, `transfer.py`, `run_bio_decision_validation.py` | Bundled H1 control subset, zero-shot transfer projections and archived biological-decision inputs (`reproduction/BIO_DECISION_INPUTS.md`) | `additional_benchmarks/` and `figure_inputs/` |

Public dataset sources:
- Adamson UPR Perturb-seq: `https://exampledata.scverse.org/pertpy/adamson_2016_upr_perturb_seq.h5ad`
- Replogle K562/RPE1, Norman CRISPRa, Nadig Jurkat and Srivatsan sci-Plex2: `https://pertpy.scverse.org/en/stable/api/data.html` and original study accessions listed in the manuscript Data Availability statement.
- Enrichr GMT libraries: `https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=LIBRARY` (`MSigDB_Hallmark_2020`, `Reactome_2022`, `GO_Biological_Process_2023`).
