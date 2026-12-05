# Frozen Evaluation Protocol (v2 — Lock Before Any New Experiments)

This document locks the experimental rules before running Notebooks 09, 10, or 11 (Boston).
Do **not** alter these settings after inspecting test-window results.

## 1. Study Window & Cities
- **Primary period:** May 1, 2022 – September 30, 2022 (153 days = **3,672 hours**, no DST transitions).
- **Systems:** NYC (Citi Bike), Chicago (Divvy), and optionally Boston (Bluebikes, conditional on Notebook 11 feasibility check).
- **Statistical reporting note:** A 3-city matrix produces 6 directed transfer pairs, which represent **3 independent urban systems** (not 6 independent samples). All calibrated transfers must be labeled **calibrated cross-city transfer**, never zero-shot.

## 2. Rolling-Origin Split (City-Wide Main Protocol)
- **Minimum source training history:** `720 h` (30 days, strictly causal `source[:t]`).
- **Target calibration window:** `168 h` (`target[t - 168 : t]`).
- **Target test window:** `168 h` (`target[t : t + 168]`), non-overlapping step `168 h`.
- **Total windows (May–Sep 2022):** 17 rolling windows.
  - **Selection windows:** First **4** windows (`window 0..3`) used *only* to select `(model, aligner)` per direction by **mean R²**.
  - **Held-out test windows:** Remaining **13** windows (`window 4..16`), untouched during selection.

## 3. Models, Aligners, and Fixed Default
- **Ensemble models:** RandomForest (100 trees), XGBoost (100 trees, max_depth=5, lr=0.1), LightGBM (100 trees, max_depth=5, lr=0.1), `seed=42`.
- **Target aligners:** `Standard`, `MinMax`, `Robust`, `MeanRatio` (fitted *only* on the target calibration slice).
- **Fixed default aligner reported alongside val-selected:** `Standard` (for stability across small calibration budgets).

## 4. Primary Metrics & Inference
- **Metrics:** Pooled `R²`, `WAPE (%)`, `MAE`, and `RMSE`.
- **Confidence intervals:** Paired 24-hour moving-block bootstrap (`n_boot=1000`, `block=24h`, `seed=42`) on pooled test-window predictions.
- **Calibration budget plateau:** Evaluated using the **validation-selected** model from Notebook 03 (never re-selected on test windows), reporting both 95% of plateau R² and 95% of gain over Naive hourly average, plus the crossover budget where in-city calibration-only overtakes cross-city.

## 5. Post-Hoc Extension Note
- **Boston (Bluebikes) and Notebook 12:** Added as a post-hoc third-city extension after the NYC-Chicago protocol above was fixed, using the same window settings (4 selection + 13 held-out test), models, and aligners.
