# Biological-decision validation input contract

`run_bio_decision_validation.py` runs the original biological-decision analyses
with archived local inputs. It performs no downloads. The compact supplement
contains results and figure inputs; full H1 and Adamson analyses additionally
require the raw inputs below. Missing resources raise an explicit error.

Run `python reproduction/run_bio_decision_validation.py --help` for stages.
`--data-dir /path/to/Supplementary_Data_CellDatum_0.2.0` or
`--data-dir /path/to/Supplementary_Data_CellDatum_0.2.0/figure_inputs` selects the figure
input root. By default the script discovers `figure_inputs/` in the software
root or sibling `Supplementary_Data_CellDatum_0.2.0/figure_inputs/`. It resolves:

- `data/s4b_null.json`: archived null draws indexed by operator and seed.
- `data/s4b_reference_ties.npz`: `keep` gene indices, per-reference-row
  `ties = sum(t**3-t)`, and `stamp` (reference bytes and mtime in ns). This full
  reference artifact is additional to the compact figure inputs. Its stamp must
  identify the same frozen reference used to create it.
- `measured_microstructure/fig1_real_microdata.json`: measured H1 gene-phase snapshot.
- `predictor_benchmarks/tableB_all_sota_orthog_gain_5datasets.csv`:
  frozen five-dataset metric table.
- `s8_all_sota_crush/adamson_pilot.h5ad` and the original
  `analysis/s4b_null.py`, `analysis/emitter_experiment.py`: inspection/provenance
  inputs for the full original checkout layout.

The software root (the parent of `reproduction/`) additionally needs:

| Relative path | Required contents |
| --- | --- |
| `inputs/v8-def/series18-h1-memory/full300/prepared10.npz` | `template` raw nonnegative integer H1 counts, `tested` gene mask, `genes` unique identifiers |
| `inputs/series38-astra-monopoly-def900/reference/sorted-control-log.npy` | gene-by-control-cell sorted log1p(CPM) reference, same `keep` order as tie receipt |
| `out/cert/atlas/H1-VCC-2025-training.h5ad` | supplied atlas for inspection; not a replacement for the full reference |
| `reproduction/adamson_2016_upr_perturb_seq.h5ad` | full Adamson UPR counts, perturbation labels, construct annotations and genes for B-prepare |
| `reproduction/gmt/{MSigDB_Hallmark_2020,Reactome_2022,GO_Biological_Process_2023}.gmt` | exact archived, tab-delimited pathway libraries with original hashes |

Stages B-target/B-collect/report consume the preceding stage outputs beside
the driver, including `adamson_common.npz`, per-target `adamson_jobs/`, control
fit, protocol and experiment receipts. Stage C uses the complete frozen Table B.
Report assembly reads saved experiments and does not rerun them. `inspect`
requires the provenance source checkout inputs listed by `provenance()`;
rebuilding six figures from archived figure inputs uses the separate figure
scripts and does not require this full-screen driver.

The optional native kernel is
`inputs/series71-anti-jinyuanquan-pure-shield-def900/s6-native/exchange-*.dylib`.
If the C++ source `scripts/s257_exchange_kernel.cpp` is present, its SHA prefix
selects the matching library. If the library is absent or cannot be loaded,
the driver reports the choice and uses the portable SciPy/NumPy Wilcoxon
fallback. It retains pooled tie correction, half-unit continuity correction,
signed z scores, two-sided normal tails and the same BH family. Receipts record
which backend ran and hash its implementation. This changes portability and
runtime; no archived measurement is overwritten by a claimed rerun.

The full H1 path retains the historical numerical equality checks against the
archived null draws. A portable fallback is available computation, not a claim
that missing raw datasets were reconstructed from compact figure receipts.
