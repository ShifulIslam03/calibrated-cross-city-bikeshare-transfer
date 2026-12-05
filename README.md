# Cross-City Bike-Sharing Demand Transfer & Calibration Study (May–Sep 2022)

This repository contains the code, notebooks, processed hourly datasets, saved result tables, and publication figures for evaluating **calibrated cross-city bike-sharing demand transfer** between **NYC (Citi Bike)** and **Chicago (Divvy)** over May–September 2022 (with optional extension notebooks for weather-free ablation, in-city lag baselines, and Boston feasibility).

## Repository Structure
- `PROTOCOL.md` — Frozen evaluation protocol (selection windows, metrics, and reporting rules).
- `config.json` — Central experiment configuration (paths can be overridden via the `MM_PROJECT_DIR` environment variable).
- `requirements.txt` — Exact Python package versions from the Colab environment (`Python 3.13.18`).
- `code/mm_core.py` — Shared preprocessing, rolling-origin engine, aligners, bootstrap CI, and plotting utilities.
- `tests/test_mm_core.py` — Automated boundary, leakage, and data-integrity sanity checks.
- `notebooks/` — Numbered notebooks (`00` through `11`).
- `processed/` — Preprocessed city-hour CSVs, station-hour Parquets, and weather QC JSONs.
- `results/` — All evaluation CSVs, run logs, and `results/paper/` LaTeX tables & figures.

## Raw Data Sources (Not Redistributed)
Download raw trip files directly from the official open-data portals and place them under `<raw_dir>/NYC`, `<raw_dir>/Chicago`, and optionally `<raw_dir>/Boston`:
- **NYC Citi Bike:** https://s3.amazonaws.com/tripdata/index.html (May–Sep 2022: `202205`–`202209`)
- **Chicago Divvy:** https://divvy-tripdata.s3.amazonaws.com/index.html (May–Sep 2022: `202205`–`202209`)
- **Boston Bluebikes (optional Step 4):** https://s3.amazonaws.com/hubway-data/index.html (May–Sep 2022)
- **Hourly Weather:** Open-Meteo Historical Weather API (`https://archive-api.open-meteo.com/v1/archive`), variables `temperature_2m`, `precipitation`, `windspeed_10m` in local time (`America/New_York`, `America/Chicago`).

## Notebook Run Order & Approximate Runtime (Google Colab CPU)
1. `00_Setup_Drive_and_Config.ipynb` (~1 min) — Mount Drive, set `PROJECT_DIR`, run preflight checks.
2. `01_Preprocessing_and_QC.ipynb` (~4 min) — Raw trip QC, hourly aggregation, weather QC, EDA.
3. `02_Phase1_Station_Level.ipynb` (~10–15 min) — Sparse/dense station-level transfer & feature-poverty ablation.
4. `03_Phase2_CityWide_Rolling_Origin.ipynb` (~10–15 min) — Main 17-window (4 selection + 13 test) rolling-origin evaluation.
5. `04_Phase3_KMeans_Clusters.ipynb` (~5 min) — Spatial K-Means station clustering (supplementary).
6. `05_Calibration_Budget_and_Scaler_Ablation.ipynb` (~10 min) — Calibration budgets (24h–336h), plateau, crossover budget, aligner ablation.
7. `06_Month_to_Month_Transfer.ipynb` (~5 min) — Causal vs. non-causal month-to-month transfer matrix.
8. `07_SHAP_Explainability.ipynb` (~5 min) — Cross-city vs. in-domain SHAP feature-importance alignment.
9. `08_Paper_Tables_Figures_Claims.ipynb` (~2 min) — Paper tables (CSV + LaTeX), claim-evidence audit, and `paper_manifest.json`.
10. `09_Weather_Free_Ablation.ipynb` (~3 min) — Calendar-only vs. calendar + observed weather ablation.
11. `10_InCity_Lag_Competitor.ipynb` (~5 min) — In-city LightGBM with `lag_24` & `lag_168` + weather vs. cross-city transfer.
12. `11_Boston_Feasibility_Check.ipynb` (~2 min) — Go/No-Go schema & weather check for Boston Bluebikes May–Sep 2022.

## Running Sanity Tests
```bash
python3 tests/test_mm_core.py
```
