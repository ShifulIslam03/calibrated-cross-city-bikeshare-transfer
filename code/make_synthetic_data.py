"""
make_synthetic_data.py -- builds a SMALL fake dataset with the same folder/file/column layout as the real
Citi Bike / Divvy / Open-Meteo files, so you can smoke-test the whole workflow (all notebooks) in minutes
before running on the real May-September data.

Usage (Colab or local):
    import make_synthetic_data as sd
    sd.make("/content/synthetic_raw", months=[5,6,7,8,9], year=2022)
then set cfg.raw_dir = "/content/synthetic_raw" and cfg.project_dir to a scratch folder.
NEVER mix synthetic outputs with real results.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December"]


def _weather(idx, rng, mean_t, amp):
    t = mean_t + amp * np.sin((idx.dayofyear.values - 110) / 365 * 2 * np.pi) \
        + 5 * np.sin((idx.hour.values - 9) / 24 * 2 * np.pi) + rng.normal(0, 1.5, len(idx))
    precip = np.where(rng.random(len(idx)) < 0.07, rng.exponential(1.5, len(idx)), 0.0)
    wind = np.abs(rng.normal(12, 5, len(idx)))
    return pd.DataFrame({"datetime": idx, "temperature_2m": t.round(1), "precipitation": precip.round(1),
                         "windspeed_10m": wind.round(1)})


def _intensity(idx, temp, precip, scale):
    h, dow = idx.hour.values, idx.dayofweek.values
    wk = dow >= 5
    commute = np.exp(-0.5 * ((h - 8) / 1.5) ** 2) + 1.4 * np.exp(-0.5 * ((h - 17.5) / 2) ** 2)
    leisure = 1.2 * np.exp(-0.5 * ((h - 14) / 3.5) ** 2)
    diurnal = np.where(wk, 0.2 + leisure, 0.2 + commute + 0.3 * leisure)
    return scale * diurnal * np.clip(0.4 + (temp - 5) / 25, 0.1, 1.4) * np.where(precip > 0.3, 0.5, 1.0)


def make(raw_dir, months=(5, 6, 7, 8, 9), year=2022, seed=0, nyc_stations=40, chi_stations=25):
    rng = np.random.default_rng(seed)
    raw = Path(raw_dir)
    (raw / "Weather").mkdir(parents=True, exist_ok=True)
    spec = {"NYC": dict(n=nyc_stations, scale=1.1, lat=40.73, lng=-73.99, mean_t=14, amp=13, sub="NYC"),
            "Chicago": dict(n=chi_stations, scale=0.45, lat=41.88, lng=-87.63, mean_t=11, amp=15, sub="Chicago")}
    first = pd.Timestamp(year, min(months), 1)
    last = pd.Timestamp(year, max(months), 1) + pd.offsets.MonthBegin(1)
    for city, s in spec.items():
        idx_all = pd.date_range(first, last, freq="h", inclusive="left")
        w = _weather(idx_all, rng, s["mean_t"], s["amp"])
        # plant a few exact-zero temperature artifacts + a few NaNs to exercise the QC code
        z = rng.choice(len(w), 8, replace=False)
        w.loc[z, "temperature_2m"] = 0.0
        w.loc[rng.choice(len(w), 5, replace=False), "windspeed_10m"] = np.nan
        fname = "weather_nyc_2022.csv" if city == "NYC" else "weather_chicago_2022.csv"
        w.to_csv(raw / "Weather" / fname, index=False)
        ids = [f"S{city[:1]}{i:03d}" for i in range(s["n"])]
        pop = rng.lognormal(0, 0.9, s["n"])
        pop /= pop.mean()
        lat = s["lat"] + rng.normal(0, 0.03, s["n"])
        lng = s["lng"] + rng.normal(0, 0.04, s["n"])
        for m in months:
            mdir = raw / s["sub"] / MONTH_NAMES[m - 1]
            mdir.mkdir(parents=True, exist_ok=True)
            idx = pd.date_range(pd.Timestamp(year, m, 1), pd.Timestamp(year, m, 1) + pd.offsets.MonthBegin(1),
                                freq="h", inclusive="left")
            wm = w.set_index("datetime").loc[idx]
            temp = wm["temperature_2m"].fillna(15).values
            lam = _intensity(idx, temp, wm["precipitation"].values, s["scale"] * (0.8 + 0.1 * (m - 5)))
            counts = rng.poisson(np.outer(pop, lam))                                  # stations x hours
            si, hi = np.nonzero(counts)
            reps = counts[si, hi]
            si, hi = np.repeat(si, reps), np.repeat(hi, reps)
            start = idx.values[hi] + (rng.integers(0, 3600, len(hi)) * 1_000_000_000).astype("timedelta64[ns]")
            df = pd.DataFrame({"ride_id": [f"{city[:1]}{m}{i:08d}" for i in range(len(si))],
                               "started_at": pd.to_datetime(start).strftime("%Y-%m-%d %H:%M:%S"),
                               "start_station_id": np.array(ids)[si],
                               "start_lat": lat[si], "start_lng": lng[si]})
            # some dockless trips without a station id (as in real Divvy data)
            dockless = rng.random(len(df)) < (0.12 if city == "Chicago" else 0.01)
            df.loc[dockless, ["start_station_id", "start_lat", "start_lng"]] = np.nan
            if city == "NYC":                       # NYC monthly data comes in several files
                half = len(df) // 2
                df.iloc[:half].to_csv(mdir / f"{year}{m:02d}-citibike-tripdata_1.csv", index=False)
                df.iloc[half:].to_csv(mdir / f"{year}{m:02d}-citibike-tripdata_2.csv", index=False)
            else:
                df.to_csv(mdir / f"{year}{m:02d}-divvy-tripdata.csv", index=False)
    print(f"Synthetic dataset written to {raw}")
