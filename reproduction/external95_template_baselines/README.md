# External-pair template baselines

Run the complete archived verification from the software root:

```sh
python reproduction/external95_template_baselines/run_external95_template_baselines.py --verify-archived ../Supplementary_Data_CellDatum_0.2.0
```

This mode needs only the extracted data supplement, the installed CellDatum wheel, NumPy and SciPy. It checks 95 rows and 355 columns, the byte-identical wide CSV, 3,990 long comparisons, eight summary subsets, all Table S5.1 statistics, 6 STATE pairs, 59 deterministic and 36 neural pair ledgers, and all 10,203 target parity rows. It also exercises four real numerical operators on a synthetic 200-cell template with 128 response genes and a reservoir, validates exact CellDatum row and column margins, and independently checks order-1 sliced Wasserstein distance using 128 fixed projections and seed 20261130.

The frozen SHA-256 seed domain key is `'s55|dataset|fold|target|model'`. The first eight digest bytes, interpreted little-endian, seed thinning. This literal domain is retained for bit-exact reproduction. Track is excluded so STATE companion evaluations use the same panel random stream. No other historical execution names are needed.

## Replay original panels

```sh
python reproduction/external95_template_baselines/run_external95_template_baselines.py --run --panel-bundle /path/to/panels.json --s12-dir /path/to/upstream_cache
```

`panels.json` has `{"panels": [{"file": "panel_001.npz"}]}`. Each NPZ contains `x` and `ctrl` (200 by 129), `truth` (n by 129), `prediction` (128,), `rowtot` (200,), scalar `scale`, `alpha`, `control_log` and `mass` (128,), scalar `reservoir`, and scalar JSON `identity_json` containing dataset, track, fold, target, family and model. The final column is the reservoir. Supply original cached panel dtypes and row order to reproduce recorded arithmetic. The upstream cache supplies the frozen `s13_complete_baseline/tableB_all_sota_orthog_gain_5datasets.csv` and five `raw_outputs/<screen>/results/raw_scores.csv.gz` files for identity and Energy Distance parity. Outputs are written under this driver directory, including the 355-column wide CSV and long comparison CSV. The frozen target-weighted family bootstrap uses 2,000 draws and seed 20261121.

For optional single-screen predictor regeneration, use `--run --rebuild-external --datasets Adamson --s12-dir /path/to/upstream_cache`. This needs the original dataset-stage assets and already cached raw data; it performs no downloads. The compact review archive supports the cache-free archived mode directly.

CellDatum and thinning receive identical calibrated integer column totals. Control copy returns the unchanged template. Uncalibrated NB uses the frozen naive inverse and seed-0 gamma-Poisson law. The shipped numerical kernels are extracted from the original scorer without experiment startup code. SWD, seed derivation, transport, thinning, scoring and bootstrap arithmetic retain the frozen implementations. All execution is sequential with one BLAS/OpenMP thread.

## Display precision

All Table S5.1 mean and median gains match direct single-stage three-significant-figure rounding of the exact released CSV values (for example, the exact STATE MMD mean gain over thinning is 0.0028649489191295064, displayed as +0.00286). The verifier checks both the three-significant-figure table entries and the full-precision CSV independently.
