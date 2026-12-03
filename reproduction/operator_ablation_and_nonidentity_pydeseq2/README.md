# Table S6 benchmark drivers

Programs behind `Supplementary_Table_6.csv`. Their stored outputs are in
`../../../Supplementary_Data_CellDatum_0.2.0/operator_ablation_and_nonidentity_pydeseq2/`; the scripts rebuild the same files when the frozen inputs below are present.

| Script | Produces | Table S6 content |
| --- | --- | --- |
| `pillar1.py <adamson\|sciplex> <scgen\|pca_cfm\|latent_ddpm>` | `p1_rows_*.csv`, `p1_runtime_*.json` | seven count operators on the frozen 2,000 gene, 5 fold generator clouds |
| `pillar2a.py` | `pillar2_nonidentity_pydeseq2_null.csv`, `pillar2_null_split_checks.csv` | 16 three way disjoint non-identity DMSO splits, PyDESeq2 0.7.0 |
| `pillar2b.py` | `pillar2_perturbed_multiseed_pydeseq2.csv` | 5 seed perturbed recovery for Nutlin-3a, SAHA and Dexamethasone |
| `pillar3.py` | `pillar3_hamilton_by_condition.csv`, `pillar3_deadzone_by_condition.csv`, `pillar3_alpha_sensitivity_rows.csv` | Hamilton rounding, dead zone and NB dispersion sensitivity of the compiler |
| `aggregate_p1.py`, `aggregate_p23.py` | `pillar1_*`, `pillar2_*_summary.json`, `pillar3_*` summaries | pooled tables and bootstrap summaries |
| `finalize.py` | checks all runtime files, reports missing files with nonzero exit, then runs both aggregators | |

`common.py` and `pyd.py` hold the shared operators and the PyDESeq2 wrapper.

## Usage

Install the bundled wheel (see `../../REVIEWER_OFFLINE_INSTALL.md`), PyDESeq2 0.7.0, pandas, SciPy and NumPy, then run from this directory:

```sh
export CELLDATUM_S6_GENERATIVE_DIR=/path/to/generative   # generative_inputs/gen_{adamson,sciplex}.npz and generative_predictions/{dataset}_fold{0-4}_{scgen,pca_cfm,latent_ddpm}.npz
export CELLDATUM_S6_SCIPLEX_DIR=/path/to/sciplex          # sciplex_g2000_counts.npz, sciplex_obs.csv, sciplex_pool_indices.npz
export CELLDATUM_S6_OUT=./table_s6_outputs                # default; every script writes only here
python pillar2a.py && python pillar2b.py && python pillar3.py
for d in adamson sciplex; do for m in scgen pca_cfm latent_ddpm; do python pillar1.py $d $m; done; done
python finalize.py
```

All runs use one BLAS thread and fixed seeds. `pillar2a.py` and `pillar2b.py` resume from existing output CSVs.

## Required inputs

The generator clouds are the archived frozen predictions of the scGen, PCA-CFM and latent DDPM generators on 2,000 genes (Adamson UPR CRISPRi and sci-Plex2, 5 folds). The sci-Plex2 tables are the 2,000 gene count matrix, its observation table and the vehicle and treated pool indices drawn from the public sci-Plex2 A549 screen. These archived inputs are not part of the compact software supplement, so the scripts cannot run from the ZIP alone; the Table S6 CSV and all stored summaries are complete in the data supplement and are checked offline by the sandbox validation.
