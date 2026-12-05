# Calibrated Cross-City Transfer of Tree-Ensemble Models for City-Level Hourly Bike-Sharing Demand Forecasting (May–Sep 2022)

This repository contains the code, notebooks, saved result tables, run logs, and figures for evaluating calibrated cross-city bike-sharing demand transfer between NYC (Citi Bike) and Chicago (Divvy) over May–September 2022, extended to Boston (Bluebikes) as a third-city check under the same frozen protocol.

## Repository Structure
- `PROTOCOL.md`: Frozen evaluation protocol (selection windows, metrics, and reporting rules).
- `config.json`: Central experiment configuration (paths can be overridden via the `MM_PROJECT_DIR` environment variable).
- `requirements.txt`: Exact Python package versions from the Colab environment (`Python 3.13.18`).
- `code/mm_core.py`: Shared preprocessing, rolling-origin engine, aligners, bootstrap CI, and plotting utilities.
- `tests/test_mm_core.py`: Boundary, leakage, and data-integrity sanity checks.
- `notebooks/`: Numbered notebooks (`00` through `12`).
- `results/`: Evaluation CSVs, run logs, and `results/paper/` LaTeX tables, manifest, and figures.
- `figures/`: Generated PNG and PDF figures.
- `processed/`: Excluded via `.gitignore`; generated locally by running `01_Preprocessing_and_QC.ipynb`.

## Raw Data Sources (Not Redistributed)
Download raw trip files directly from the official open-data portals and place them under `<raw_dir>/NYC`, `<raw_dir>/Chicago`, and `<raw_dir>/Boston`:
- **NYC Citi Bike:** https://s3.amazonaws.com/tripdata/index.html (May–Sep 2022: `202205`–`202209`)
- **Chicago Divvy:** https://divvy-tripdata.s3.amazonaws.com/index.html (May–Sep 2022: `202205`–`202209`)
- **Boston Bluebikes (third-city extension):** https://s3.amazonaws.com/hubway-data/index.html (May–Sep 2022)
- **Hourly Weather:** Open-Meteo Historical Weather API (`https://archive-api.open-meteo.com/v1/archive`), variables `temperature_2m`, `precipitation`, `windspeed_10m` in local time (`America/New_York` for NYC/Boston, `America/Chicago` for Chicago).

## Notebook Run Order
1. `00_Setup_Drive_and_Config.ipynb`: Mount Drive, set `PROJECT_DIR`, and run preflight checks.
2. `01_Preprocessing_and_QC.ipynb`: Raw trip QC, hourly aggregation, weather QC, and EDA (regenerates `processed/`).
3. `02_Phase1_Station_Level.ipynb`: Sparse and dense station-level transfer and feature-poverty ablation.
4. `03_Phase2_CityWide_Rolling_Origin.ipynb`: Main 17-window (4 selection + 13 test) rolling-origin evaluation.
5. `04_Phase3_KMeans_Clusters.ipynb`: Spatial K-Means station clustering (supplementary).
6. `05_Calibration_Budget_and_Scaler_Ablation.ipynb`: Calibration budgets (24h–336h), plateau, crossover budget, and aligner ablation.
7. `06_Month_to_Month_Transfer.ipynb`: Causal vs. non-causal month-to-month transfer matrix.
8. `07_SHAP_Explainability.ipynb`: Cross-city vs. in-domain SHAP feature-importance alignment.
9. `09_Weather_Free_Ablation.ipynb`: Calendar-only vs. calendar + observed weather ablation.
10. `10_InCity_Lag_Competitor.ipynb`: In-city LightGBM with `lag_24` and `lag_168` + weather vs. cross-city transfer.
11. `11_Boston_Feasibility_Check.ipynb`: Go/No-Go schema and weather check for Boston Bluebikes May–Sep 2022.
12. `12_Boston_3City_Transfer.ipynb`: 3-city (NYC, Chicago, Boston) 3x3 calibrated transfer matrix (UTC-to-EDT aligned).
13. `08_Paper_Tables_Figures_Claims.ipynb`: Run last to package all updated LaTeX/CSV tables, claim-evidence checks, `paper_manifest.json`, and figures into `results/paper/`.

## Running Sanity Tests
`tests/test_mm_core.py` checks hourly completeness, alignment, rolling-origin boundaries, and selection/test splits. Because `processed/` is not included in this repository, run `01_Preprocessing_and_QC.ipynb` first to regenerate `processed/`, then run:

```bash
python3 tests/test_mm_core.py

```
