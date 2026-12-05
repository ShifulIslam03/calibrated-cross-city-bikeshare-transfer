"""
mm_core.py  --  Shared library for the multi-month cross-city micromobility study
(NYC <-> Chicago, hourly demand, calendar + weather features only).

Design goals
------------
* ONE place to choose months / features / models: the Config object (config.json on Drive).
* Resumable: preprocessing is cached per (city, month); re-running only processes what is missing.
* Strictly chronological evaluation (rolling origin), no random shuffling, no test-set selection.
* Every function returns plain pandas objects so results can be saved, inspected and re-plotted.

Sections
--------
1. Config + Drive/environment helpers
2. Raw file discovery, trip reading, per-month preprocessing, weather QC
3. Hourly dataset builders (city-wide + station-level)
4. Target aligners, models, metrics, block bootstrap
5. City-wide rolling-origin engine, selection, comparison tables, budget curve, month matrix
6. Station-level engine (Phase 1) + spatial clustering (Phase 3)
7. SHAP helpers, plotting helpers, LaTeX/table export
"""
from __future__ import annotations

import json
import math
import os
import platform
import sys
import time
import warnings
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# 1. CONFIG + ENVIRONMENT
# =============================================================================
CITIES = ("NYC", "Chicago")
DIRECTIONS = (("NYC", "Chicago"), ("Chicago", "NYC"))
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]
MONTH_ABBR = [m[:3] for m in MONTH_NAMES]

WEATHER_COLS = ["temperature_2m", "precipitation", "windspeed_10m"]
CAL_COLS = ["hour", "day_of_week", "is_weekend"]
FEATURE_SETS = {
    # "base" == the 6 features used in the July study (keeps results comparable)
    "base": CAL_COLS + WEATHER_COLS,
    # "extended" adds a holiday flag and cyclic hour encoding (ablation only)
    "extended": CAL_COLS + WEATHER_COLS + ["is_holiday", "hour_sin", "hour_cos"],
}


@dataclass
class Config:
    # ---- locations -------------------------------------------------------
    project_dir: str = "/content/drive/MyDrive/ML_Project_MaySep"      # NEW outputs (July work untouched)
    raw_dir: str = "/content/drive/MyDrive/ML_Project/Datasets"        # where your downloaded data lives
    nyc_folder: str = "NYC"
    chicago_folder: str = "Chicago"
    weather_folder: str = "Weather"
    weather_files: dict = field(default_factory=lambda: {
        "NYC": "weather_nyc_2022.csv", "Chicago": "weather_chicago_2022.csv"})
    # ---- study window ----------------------------------------------------
    year: int = 2022
    months: list = field(default_factory=lambda: [5, 6, 7, 8, 9])      # <-- add/remove months HERE
    citywide_target: str = "station_trips"      # "station_trips" (as July study) | "all_trips"
    zero_temp_months: list = field(default_factory=lambda: [5, 6, 7, 8, 9])  # exact 0.0 degC => artifact
    extra_holidays: list = field(default_factory=lambda: ["2022-06-20"])     # Juneteenth (observed)
    # ---- modelling -------------------------------------------------------
    feature_set: str = "base"
    models: list = field(default_factory=lambda: ["RandomForest", "XGBoost", "LightGBM"])
    aligners: list = field(default_factory=lambda: ["Standard", "MinMax", "Robust", "MeanRatio"])
    seed: int = 42
    rf_trees: int = 100
    # ---- rolling-origin protocol ----------------------------------------
    cal_h: int = 168            # calibration hours immediately before each test window (1 week)
    test_h: int = 168           # test window length (1 week => balanced weekdays)
    min_train_h: int = 720      # minimum source history before the first origin
    source_mode: str = "past"   # "past" = source data strictly before test start (causal) | "all"
    n_selection_windows: int = 4  # first windows are used ONLY to pick model/aligner
    n_boot: int = 1000
    boot_block_h: int = 24
    # ---- calibration budget curve ---------------------------------------
    budgets: list = field(default_factory=lambda: [24, 48, 72, 96, 120, 168, 240, 336])
    budget_models: list = field(default_factory=lambda: ["LightGBM"])
    # ---- station-level / clustering -------------------------------------
    station_models: list = field(default_factory=lambda: ["LightGBM", "XGBoost"])
    station_max_train_rows: int = 400_000
    station_rf_min_leaf: int = 20
    kmeans_k: list = field(default_factory=lambda: [2, 3, 5, 8, 12])
    # ---- misc ------------------------------------------------------------
    overwrite_processed: bool = False

    # ------------------------------------------------------------------
    def __post_init__(self):
        self.months = sorted({int(m) for m in self.months})
        if not self.months:
            raise ValueError("cfg.months is empty")
        if any(m < 1 or m > 12 for m in self.months):
            raise ValueError("months must be 1..12")
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"feature_set must be one of {list(FEATURE_SETS)}")
        if self.citywide_target not in ("station_trips", "all_trips"):
            raise ValueError("citywide_target must be 'station_trips' or 'all_trips'")
        if self.source_mode not in ("past", "all"):
            raise ValueError("source_mode must be 'past' or 'all'")

    # --- derived -----------------------------------------------------------
    @property
    def features(self) -> list:
        return list(FEATURE_SETS[self.feature_set])

    def path(self, *parts) -> Path:
        return Path(self.project_dir).joinpath(*parts)

    def dir(self, name: str) -> Path:
        p = self.path(name)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def config_path(self) -> Path:
        return self.path("config.json")

    def save(self):
        Path(self.project_dir).mkdir(parents=True, exist_ok=True)
        with open(self.config_path, "w") as f:
            json.dump(asdict(self), f, indent=2)
        print(f"Config saved -> {self.config_path}")

    def city_raw_dir(self, city: str) -> Path:
        folder = {"NYC": self.nyc_folder, "Chicago": self.chicago_folder}[city]
        return Path(self.raw_dir) / folder

    def month_tag(self, month: int) -> str:
        return f"{self.year}{month:02d}"


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def mount_drive():
    """Mount Google Drive when running in Colab; no-op elsewhere."""
    if in_colab() and not os.path.ismount("/content/drive"):
        from google.colab import drive
        drive.mount("/content/drive")


def init(project_dir: str | None = None, **overrides) -> Config:
    """Mount Drive (Colab), load config.json if present else create a default one.

    Any keyword override (e.g. months=[5,6,7]) is applied and saved.
    """
    mount_drive()
    project_dir = project_dir or os.environ.get("MM_PROJECT_DIR", "/content/drive/MyDrive/ML_Project_MaySep")
    cfg_path = Path(project_dir) / "config.json"
    if cfg_path.exists():
        with open(cfg_path) as f:
            data = json.load(f)
        known = {k: v for k, v in data.items() if k in Config.__dataclass_fields__}
        cfg = Config(**known)
        cfg.project_dir = project_dir
    else:
        cfg = Config(project_dir=project_dir)
        print("No config.json found -> creating a default one.")
    for k, v in overrides.items():
        if k not in Config.__dataclass_fields__:
            raise KeyError(f"Unknown config key: {k}")
        setattr(cfg, k, v)
    cfg.__post_init__()
    for sub in ("processed", "results", "figures"):
        cfg.dir(sub)
    if overrides or not cfg_path.exists():
        cfg.save()
    np.random.seed(cfg.seed)
    print(f"Project: {cfg.project_dir}\nRaw data: {cfg.raw_dir}\n"
          f"Months: {[MONTH_NAMES[m-1] for m in cfg.months]} {cfg.year} | features: {cfg.feature_set}")
    return cfg


def log_run(cfg: Config, name: str, extra: dict | None = None):
    """Write library versions + config next to the results (reproducibility)."""
    info = {"notebook": name, "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "python": platform.python_version(), "config": asdict(cfg)}
    for pkg in ("numpy", "pandas", "sklearn", "xgboost", "lightgbm", "shap", "scipy"):
        try:
            info[pkg] = __import__(pkg).__version__
        except Exception:
            info[pkg] = None
    if extra:
        info.update(extra)
    p = cfg.dir("results") / f"run_log_{name}.json"
    with open(p, "w") as f:
        json.dump(info, f, indent=2, default=str)
    print(f"Run log -> {p}")


# ---- small IO helpers ---------------------------------------------------------
def save_table(cfg: Config, df: pd.DataFrame, name: str, index: bool = False, show: bool = True):
    p = cfg.dir("results") / f"{name}.csv"
    df.to_csv(p, index=index)
    print(f"Saved table -> {p}  ({len(df)} rows)")
    return p


def load_table(cfg: Config, name: str, **kw) -> pd.DataFrame:
    p = cfg.path("results", f"{name}.csv")
    if not p.exists():
        raise FileNotFoundError(f"{p} not found - run the notebook that produces '{name}' first.")
    return pd.read_csv(p, **kw)


def _write_df(df: pd.DataFrame, base: Path):
    """Parquet if pyarrow exists, otherwise gzip-CSV. Returns the path written."""
    try:
        import pyarrow  # noqa: F401
        p = base.with_suffix(".parquet")
        df.to_parquet(p, index=False)
    except ImportError:
        p = base.with_suffix(".csv.gz")
        df.to_csv(p, index=False)
    return p


def _read_df(base: Path, **csv_kw) -> pd.DataFrame:
    pq, cz = base.with_suffix(".parquet"), base.with_suffix(".csv.gz")
    if pq.exists():
        return pd.read_parquet(pq)
    if cz.exists():
        return pd.read_csv(cz, **csv_kw)
    raise FileNotFoundError(base)


def _exists(base: Path) -> bool:
    return base.with_suffix(".parquet").exists() or base.with_suffix(".csv.gz").exists()


# =============================================================================
# 2. RAW DATA DISCOVERY, PER-MONTH PREPROCESSING, WEATHER
# =============================================================================
def _is_csv(p: Path) -> bool:
    n = p.name.lower()
    return p.is_file() and n.endswith((".csv", ".csv.gz")) and "__macosx" not in str(p).lower() \
        and not n.startswith(".")


def extract_zips(city_dir: Path, verbose: bool = True) -> int:
    """Unzip every *.zip under city_dir next to the zip (csv files only). Skips existing files."""
    n = 0
    for zp in sorted(Path(city_dir).rglob("*.zip")):
        if "__MACOSX" in str(zp):
            continue
        try:
            with zipfile.ZipFile(zp) as z:
                for member in z.namelist():
                    if member.endswith("/") or "__MACOSX" in member:
                        continue
                    if not member.lower().endswith((".csv", ".zip")):
                        continue
                    out = zp.parent / Path(member).name
                    if not out.exists():
                        with z.open(member) as src, open(out, "wb") as dst:
                            dst.write(src.read())
                        n += 1
        except zipfile.BadZipFile:
            print(f"  [warn] bad zip skipped: {zp}")
    if verbose:
        print(f"Extracted {n} new file(s) from zips in {city_dir}")
    return n


def find_month_files(city_dir: Path, year: int, month: int) -> list:
    """Find the trip CSVs for a month. Accepts folders named May / May / 05 / 5 / 2022-05 / 202205,
    otherwise falls back to any csv under city_dir whose name contains YYYYMM."""
    city_dir = Path(city_dir)
    if not city_dir.exists():
        return []
    tag = f"{year}{month:02d}"
    names = {MONTH_NAMES[month - 1].lower(), MONTH_ABBR[month - 1].lower(), f"{month:02d}",
             str(month), f"{year}-{month:02d}", tag}
    files = []
    for d in city_dir.iterdir():
        if d.is_dir() and d.name.lower() in names:
            files += [p for p in d.rglob("*") if _is_csv(p)]
    if not files:
        files = [p for p in city_dir.rglob("*") if _is_csv(p) and tag in p.name]
    return sorted(set(files))


def resolve_weather_file(cfg: Config, city: str) -> Path:
    wdir = Path(cfg.raw_dir) / cfg.weather_folder
    p = wdir / cfg.weather_files[city]
    if p.exists():
        return p
    keys = {"NYC": ["nyc", "new_york", "newyork", "new york"], "Chicago": ["chi"]}[city]
    cands = [q for q in wdir.glob("*.csv") if any(k in q.name.lower() for k in keys)]
    if len(cands) == 1:
        print(f"[info] weather file {p.name} not found; using {cands[0].name}")
        return cands[0]
    raise FileNotFoundError(
        f"Weather file for {city} not found at {p}. Candidates: {[c.name for c in cands]}. "
        f"Set cfg.weather_files['{city}'] to the right file name.")


def inventory(cfg: Config, peek: bool = True) -> pd.DataFrame:
    """Table of which raw files exist for every city x month (+ header check)."""
    rows = []
    for city in CITIES:
        for m in cfg.months:
            files = find_month_files(cfg.city_raw_dir(city), cfg.year, m)
            size = sum(f.stat().st_size for f in files) / 1e6
            cols_ok, sample = None, None
            if files and peek:
                try:
                    head = pd.read_csv(files[0], nrows=3)
                    cols_ok = all(c in head.columns for c in ["started_at", "start_station_id"])
                    sample = str(head["started_at"].iloc[0]) if "started_at" in head else None
                except Exception as e:  # pragma: no cover
                    cols_ok, sample = False, f"ERR {e}"
            rows.append({"city": city, "month": MONTH_NAMES[m - 1], "n_files": len(files),
                         "size_MB": round(size, 1), "schema_ok": cols_ok, "first_started_at": sample,
                         "status": "OK" if files and cols_ok in (True, None) else "MISSING/CHECK"})
    inv = pd.DataFrame(rows)
    for city in CITIES:
        try:
            wp = resolve_weather_file(cfg, city)
            w = pd.read_csv(wp, nrows=5)
            print(f"Weather {city}: {wp.name} columns={list(w.columns)}")
        except Exception as e:
            print(f"Weather {city}: PROBLEM -> {e}")
    return inv


def read_trip_file(path: Path) -> pd.DataFrame:
    header = list(pd.read_csv(path, nrows=0).columns)
    need = ["started_at", "start_station_id"]
    miss = [c for c in need if c not in header]
    if miss:
        raise ValueError(f"{path.name}: missing columns {miss}. Found {header}. "
                         "(Pre-2020 Citi Bike files use a different schema: 'starttime' etc.)")
    use = [c for c in ["ride_id", "started_at", "start_station_id", "start_lat", "start_lng"] if c in header]
    dtypes = {"start_station_id": str}
    if "ride_id" in use:
        dtypes["ride_id"] = str
    df = pd.read_csv(path, usecols=use, dtype=dtypes, low_memory=False)
    df["started_at"] = pd.to_datetime(df["started_at"], errors="coerce", format="mixed")
    return df


def process_month(cfg: Config, city: str, month: int, force: bool = False) -> dict:
    """Trips -> (station,hour) demand, city-hour totals, station coordinates, QC.  Cached on Drive."""
    tag = cfg.month_tag(month)
    pdir = cfg.dir("processed")
    base_sh = pdir / f"{city}_{tag}_station_hour"
    f_city, f_st, f_qc = (pdir / f"{city}_{tag}_city_hour.csv", pdir / f"{city}_{tag}_stations.csv",
                          pdir / f"{city}_{tag}_qc.json")
    if _exists(base_sh) and f_city.exists() and f_qc.exists() and not (force or cfg.overwrite_processed):
        with open(f_qc) as f:
            return json.load(f)

    files = find_month_files(cfg.city_raw_dir(city), cfg.year, month)
    if not files:
        raise FileNotFoundError(f"No trip files for {city} {MONTH_NAMES[month-1]} {cfg.year} under "
                                f"{cfg.city_raw_dir(city)}. Run mm.extract_zips(...) or check folder names.")
    t0 = time.time()
    trips = pd.concat([read_trip_file(f) for f in files], ignore_index=True)
    n_raw = len(trips)
    n_dup = 0
    if "ride_id" in trips:
        before = len(trips)
        trips = trips.drop_duplicates(subset="ride_id")
        n_dup = before - len(trips)
    trips = trips.dropna(subset=["started_at"])
    start = pd.Timestamp(cfg.year, month, 1)
    end = start + pd.offsets.MonthBegin(1)
    trips = trips[(trips["started_at"] >= start) & (trips["started_at"] < end)].copy()
    n_in = len(trips)
    trips["datetime"] = trips["started_at"].dt.floor("h")
    has_station = trips["start_station_id"].notna()

    city_all = trips.groupby("datetime").size().rename("demand_all")
    st = trips[has_station]
    sh = (st.groupby(["start_station_id", "datetime"]).size().rename("demand").reset_index()
            .rename(columns={"start_station_id": "station_id"}))
    city_station = sh.groupby("datetime")["demand"].sum().rename("demand_station")
    city_hour = pd.concat([city_station, city_all], axis=1).fillna(0).astype(int).reset_index()
    city_hour = city_hour.rename(columns={"index": "datetime"})

    if {"start_lat", "start_lng"} <= set(st.columns):
        stc = (st.dropna(subset=["start_lat", "start_lng"]).groupby("start_station_id")
                 .agg(lat=("start_lat", "median"), lng=("start_lng", "median"), trips=("start_lat", "size"))
                 .reset_index().rename(columns={"start_station_id": "station_id"}))
    else:
        stc = pd.DataFrame(columns=["station_id", "lat", "lng", "trips"])

    _write_df(sh, base_sh)
    city_hour.to_csv(f_city, index=False)
    stc.to_csv(f_st, index=False)
    qc = {"city": city, "month": month, "files": [f.name for f in files], "rows_raw": int(n_raw),
          "rows_duplicate_ride_id": int(n_dup), "rows_in_month": int(n_in),
          "pct_trips_with_station_id": round(100 * has_station.mean(), 2) if n_in else None,
          "n_stations": int(sh["station_id"].nunique()), "station_hour_rows": int(len(sh)),
          "hours_with_trips": int(city_hour["datetime"].nunique()),
          "hours_in_month": int((end - start) / pd.Timedelta(hours=1)),
          "seconds": round(time.time() - t0, 1)}
    with open(f_qc, "w") as f:
        json.dump(qc, f, indent=2)
    return qc


def month_hours(cfg: Config) -> pd.DatetimeIndex:
    """Hourly timestamps of all configured months (chronological, gaps allowed between months)."""
    parts = []
    for m in cfg.months:
        s = pd.Timestamp(cfg.year, m, 1)
        e = s + pd.offsets.MonthBegin(1)
        parts.append(pd.date_range(s, e, freq="h", inclusive="left"))
    return parts[0].append(parts[1:]) if len(parts) > 1 else parts[0]


def process_weather(cfg: Config, city: str, force: bool = False) -> dict:
    """Read raw weather, standardise columns, strict month filter, QC, impute short gaps."""
    out, f_qc = cfg.dir("processed") / f"weather_{city}.csv", cfg.dir("processed") / f"weather_{city}_qc.json"
    if out.exists() and f_qc.exists() and not (force or cfg.overwrite_processed):
        with open(f_qc) as f:
            return json.load(f)
    raw = pd.read_csv(resolve_weather_file(cfg, city))
    ren = {}
    for c in raw.columns:
        cl = c.strip().lower()
        if cl in ("datetime", "time", "date", "timestamp"):
            ren[c] = "datetime"
        for w in WEATHER_COLS:
            if cl.startswith(w):
                ren[c] = w
    raw = raw.rename(columns=ren)
    miss = [c for c in ["datetime"] + WEATHER_COLS if c not in raw.columns]
    if miss:
        raise ValueError(f"Weather file for {city} lacks {miss}; columns = {list(raw.columns)}")
    raw["datetime"] = pd.to_datetime(raw["datetime"], errors="coerce")
    if getattr(raw["datetime"].dt, "tz", None) is not None:
        raw["datetime"] = raw["datetime"].dt.tz_localize(None)   # keep local wall-clock time
    raw = raw.dropna(subset=["datetime"]).drop_duplicates("datetime").sort_values("datetime")
    idx = month_hours(cfg)
    w = raw.set_index("datetime")[WEATHER_COLS].reindex(idx)
    n_missing_before = int(w.isna().any(axis=1).sum())
    # exact 0.0 degC in summer months is a known export artifact (July study: "0 degC bug")
    zmask = (w["temperature_2m"] == 0) & (w.index.month.isin(cfg.zero_temp_months))
    n_zero = int(zmask.sum())
    w.loc[zmask, "temperature_2m"] = np.nan
    imputed = w.isna().any(axis=1)
    w["temperature_2m"] = w["temperature_2m"].ffill(limit=6).bfill(limit=6)
    w["windspeed_10m"] = w["windspeed_10m"].ffill(limit=6).bfill(limit=6)
    w["precipitation"] = w["precipitation"].ffill(limit=6).fillna(0.0)
    still = int(w[["temperature_2m", "windspeed_10m"]].isna().any(axis=1).sum())
    if still:
        raise ValueError(f"{city}: {still} hours still lack temperature/wind after short-gap imputation. "
                         "Re-download weather for those dates.")
    w["weather_imputed"] = imputed.values.astype(int)
    # timezone sanity check: warmest hour of the day should be early/mid afternoon (local time)
    hmax = int(w.groupby(w.index.hour)["temperature_2m"].mean().idxmax())
    qc = {"city": city, "hours_expected": int(len(idx)), "hours_missing_raw": n_missing_before,
          "zero_temp_artifacts_removed": n_zero, "hours_imputed": int(imputed.sum()),
          "warmest_hour_of_day": hmax, "timezone_plausible": bool(12 <= hmax <= 18)}
    if not qc["timezone_plausible"]:
        warnings.warn(f"{city}: warmest hour is {hmax}:00 -> weather may be in UTC, not local time!")
    w.reset_index().rename(columns={"index": "datetime"}).to_csv(out, index=False)
    with open(f_qc, "w") as f:
        json.dump(qc, f, indent=2)
    return qc


def qc_summary(cfg: Config) -> pd.DataFrame:
    rows = []
    for city in CITIES:
        wq = {}
        p = cfg.path("processed", f"weather_{city}_qc.json")
        if p.exists():
            wq = json.load(open(p))
        for m in cfg.months:
            p = cfg.path("processed", f"{city}_{cfg.month_tag(m)}_qc.json")
            if p.exists():
                q = json.load(open(p))
                q["month"] = MONTH_NAMES[m - 1]
                q.update({"weather_" + k: v for k, v in wq.items() if k not in ("city",)})
                rows.append(q)
    return pd.DataFrame(rows)


# =============================================================================
# 3. DATASET BUILDERS
# =============================================================================
def holiday_dates(cfg: Config) -> set:
    from pandas.tseries.holiday import USFederalHolidayCalendar
    h = USFederalHolidayCalendar().holidays(start=f"{cfg.year}-01-01", end=f"{cfg.year}-12-31")
    dates = {d.date() for d in h}
    dates |= {pd.Timestamp(d).date() for d in cfg.extra_holidays}
    return dates


def add_time_features(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    dt = df["datetime"]
    df["hour"] = dt.dt.hour
    df["day_of_week"] = dt.dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = dt.dt.month
    hol = holiday_dates(cfg)
    df["is_holiday"] = dt.dt.date.map(lambda d: int(d in hol))
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    return df


def load_weather(cfg: Config, city: str) -> pd.DataFrame:
    p = cfg.path("processed", f"weather_{city}.csv")
    if not p.exists():
        raise FileNotFoundError(f"{p} missing - run notebook 01 first.")
    w = pd.read_csv(p, parse_dates=["datetime"])
    return w


def build_city_hourly(cfg: Config, city: str) -> pd.DataFrame:
    """Chronological city-wide hourly table (one row per hour of every configured month)."""
    parts = []
    for m in cfg.months:
        p = cfg.path("processed", f"{city}_{cfg.month_tag(m)}_city_hour.csv")
        if not p.exists():
            raise FileNotFoundError(f"{p} missing - run notebook 01 for {city} {MONTH_NAMES[m-1]}.")
        parts.append(pd.read_csv(p, parse_dates=["datetime"]))
    ch = pd.concat(parts, ignore_index=True)
    col = "demand_station" if cfg.citywide_target == "station_trips" else "demand_all"
    idx = month_hours(cfg)
    ch = ch.set_index("datetime")[[col]].rename(columns={col: "demand"}).reindex(idx)
    ch["no_trips_hour"] = ch["demand"].isna().astype(int)
    ch["demand"] = ch["demand"].fillna(0).astype(float)
    ch.index.name = "datetime"
    ch = ch.reset_index()
    w = load_weather(cfg, city)
    ch = ch.merge(w, on="datetime", how="left")
    if ch[WEATHER_COLS].isna().any().any():
        raise ValueError(f"{city}: weather missing for some hours after merge")
    ch = add_time_features(ch, cfg)
    return ch.sort_values("datetime").reset_index(drop=True)


def load_station_hour(cfg: Config, city: str) -> pd.DataFrame:
    """Sparse station-hour demand for all configured months (only hours with >=1 trip)."""
    parts = []
    for m in cfg.months:
        base = cfg.path("processed", f"{city}_{cfg.month_tag(m)}_station_hour")
        d = _read_df(base, dtype={"station_id": str}, parse_dates=["datetime"])
        d["station_id"] = d["station_id"].astype(str)
        parts.append(d)
    sh = pd.concat(parts, ignore_index=True)
    sh["datetime"] = pd.to_datetime(sh["datetime"])
    return sh.sort_values("datetime").reset_index(drop=True)


def station_table(cfg: Config, city: str) -> pd.DataFrame:
    """Unique stations with coordinates and distance to the city centre (centre = mean station location)."""
    parts = []
    for m in cfg.months:
        p = cfg.path("processed", f"{city}_{cfg.month_tag(m)}_stations.csv")
        if p.exists():
            parts.append(pd.read_csv(p, dtype={"station_id": str}))
    st = pd.concat(parts, ignore_index=True)
    st = (st.groupby("station_id").agg(lat=("lat", "median"), lng=("lng", "median"), trips=("trips", "sum"))
            .reset_index())
    st["station_id"] = st["station_id"].astype(str)
    clat, clng = st["lat"].mean(), st["lng"].mean()
    r = 6371.0
    la1, lo1, la2, lo2 = map(np.radians, [st["lat"], st["lng"], clat, clng])
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    st["dist_km"] = 2 * r * np.arcsin(np.sqrt(a))
    rad95 = st["dist_km"].quantile(0.95)
    st["dist_norm"] = st["dist_km"] / rad95                     # city-size-free radial coordinate
    st["x_norm"] = (st["lng"] - clng) * 111.32 * np.cos(np.radians(clat)) / rad95
    st["y_norm"] = (st["lat"] - clat) * 110.57 / rad95
    return st


def fit_station_clusters(st_src: pd.DataFrame, st_tgt: pd.DataFrame, k: int, mode: str = "dist",
                         seed: int = 42):
    """K-Means fitted ONLY on the source city's stations; target stations are assigned by predict()."""
    from sklearn.cluster import KMeans
    cols = {"dist": ["dist_norm"], "xy": ["x_norm", "y_norm"]}[mode]
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(st_src[cols])
    src_map = pd.Series(km.labels_, index=st_src["station_id"].values)
    tgt_map = pd.Series(km.predict(st_tgt[cols]), index=st_tgt["station_id"].values)
    return src_map, tgt_map


# =============================================================================
# 4. ALIGNERS, MODELS, METRICS, BOOTSTRAP
# =============================================================================
class Aligner:
    """Affine target alignment  z = (y - loc) / scale.

    Because all aligners are affine, a tree model trained on aligned source demand and mapped back with
    the *target* calibration statistics only differs between aligners through WHICH location/scale
    statistics are used (mean/std, min/range, median/IQR, 0/mean).  This is what the "scaler ablation"
    really measures.
    """
    KINDS = ("Standard", "MinMax", "Robust", "MeanRatio", "Uncalibrated")

    def __init__(self, kind: str):
        if kind not in self.KINDS:
            raise ValueError(f"unknown aligner {kind}")
        self.kind, self.loc_, self.scale_ = kind, 0.0, 1.0

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        k = self.kind
        if k == "Standard":
            self.loc_, self.scale_ = y.mean(), y.std()
        elif k == "MinMax":
            self.loc_, self.scale_ = y.min(), y.max() - y.min()
        elif k == "Robust":
            q1, q3 = np.percentile(y, [25, 75])
            self.loc_, self.scale_ = np.median(y), q3 - q1
        elif k == "MeanRatio":
            self.loc_, self.scale_ = 0.0, y.mean()
        else:
            self.loc_, self.scale_ = 0.0, 1.0
        if not np.isfinite(self.scale_) or abs(self.scale_) < 1e-9:
            self.scale_ = 1.0
        return self

    def transform(self, y):
        return (np.asarray(y, dtype=float) - self.loc_) / self.scale_

    def inverse(self, z):
        return np.asarray(z, dtype=float) * self.scale_ + self.loc_


def _import_model(name):
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor
    if name == "LightGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor
    raise KeyError(name)


def available_models(names) -> list:
    """Keep only the models whose libraries are importable (warns about the rest)."""
    ok = []
    for n in names:
        try:
            if n in ("XGBoost", "LightGBM"):
                _import_model(n)
            ok.append(n)
        except Exception:
            warnings.warn(f"Model '{n}' not available in this environment - skipped.")
    return ok


def make_model(name: str, cfg: Config, station_level: bool = False):
    s = cfg.seed
    if name == "RandomForest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=cfg.rf_trees, random_state=s, n_jobs=-1,
                                     min_samples_leaf=cfg.station_rf_min_leaf if station_level else 1)
    if name == "XGBoost":
        return _import_model(name)(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=s, n_jobs=-1)
    if name == "LightGBM":
        return _import_model(name)(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=s,
                                   n_jobs=-1, verbose=-1)
    if name == "HistGB":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_depth=5, random_state=s)
    raise KeyError(f"Unknown model {name}")


def make_ridge_ohe(feats: list, seed: int = 42):
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    cat = [c for c in ["hour", "day_of_week"] if c in feats]
    num = [c for c in feats if c not in cat]
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                             ("num", StandardScaler(), num)])
    return Pipeline([("pre", pre), ("ridge", Ridge(alpha=1.0))])


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, None)
    err = y - p
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {"R2": 1 - (err ** 2).sum() / ss_tot if ss_tot > 0 else np.nan,
            "RMSE": float(np.sqrt((err ** 2).mean())), "MAE": float(np.abs(err).mean()),
            "WAPE": float(np.abs(err).sum() / y.sum() * 100) if y.sum() > 0 else np.nan,
            "Bias_pct": float((p.sum() - y.sum()) / y.sum() * 100) if y.sum() > 0 else np.nan}


def _boot_indices(n: int, block: int, n_boot: int, seed: int) -> np.ndarray:
    block = max(1, min(block, n))
    nb = int(math.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    return idx


def block_bootstrap_compare(y, preds: dict, ref: str | None, n_boot: int = 1000, block: int = 24,
                            seed: int = 42) -> pd.DataFrame:
    """Moving-block bootstrap (same resamples for every method => paired).

    Returns, per method: point R2/WAPE, 95% CIs and (if ref is given) the paired difference
    dR2 = R2(ref) - R2(method) with its CI and share of resamples where ref is better.
    """
    y = np.asarray(y, float)
    n = len(y)
    idx = _boot_indices(n, block, n_boot, seed)
    yt = y[idx]
    ss_tot = ((yt - yt.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    sy = yt.sum(axis=1)
    r2b, wb = {}, {}
    for name, p in preds.items():
        pp = np.clip(np.asarray(p, float), 0, None)[idx]
        r2b[name] = 1 - ((yt - pp) ** 2).sum(axis=1) / ss_tot
        wb[name] = np.abs(yt - pp).sum(axis=1) / sy * 100
    rows = []
    for name, p in preds.items():
        m = metrics(y, p)
        lo, hi = np.nanpercentile(r2b[name], [2.5, 97.5])
        wlo, whi = np.nanpercentile(wb[name], [2.5, 97.5])
        row = {"method": name, "R2": m["R2"], "R2_lo": lo, "R2_hi": hi,
               "WAPE": m["WAPE"], "WAPE_lo": wlo, "WAPE_hi": whi, "RMSE": m["RMSE"], "MAE": m["MAE"]}
        if ref is not None and name != ref:
            d = r2b[ref] - r2b[name]
            dl, dh = np.nanpercentile(d, [2.5, 97.5])
            row.update({"dR2_ref_minus_method": m_ref_diff(y, preds[ref], p), "dR2_lo": dl, "dR2_hi": dh,
                        "P_ref_better": float((d > 0).mean()),
                        "ref_better_sig": bool(dl > 0)})
        rows.append(row)
    return pd.DataFrame(rows)


def m_ref_diff(y, p_ref, p_other):
    return metrics(y, p_ref)["R2"] - metrics(y, p_other)["R2"]


def bootstrap_mean_ci(values, n_boot: int = 2000, seed: int = 42):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return v.mean(), *np.percentile(means, [2.5, 97.5])


# =============================================================================
# 5. CITY-WIDE ROLLING-ORIGIN ENGINE
# =============================================================================
def make_origins(dt: pd.Series, cal_h: int, test_h: int, min_train_h: int, first: int | None = None,
                 step: int | None = None) -> list:
    """Indices t where a test window [t, t+test_h) starts. Windows tile the series (step=test_h).
    Origins whose calibration+test span crosses a gap between months are dropped."""
    n, step = len(dt), step or test_h
    first = first if first is not None else max(cal_h, min_train_h)
    out = []
    dtv = pd.to_datetime(dt).reset_index(drop=True)
    for t in range(first, n - test_h + 1, step):
        span = (dtv.iloc[t + test_h - 1] - dtv.iloc[t - cal_h]) / pd.Timedelta(hours=1)
        if abs(span - (cal_h + test_h - 1)) < 1e-6:
            out.append(t)
    return out


def _check_aligned(src, tgt):
    if len(src) != len(tgt) or not (src["datetime"].values == tgt["datetime"].values).all():
        raise ValueError("Source and target hourly tables must cover identical timestamps.")


def run_rolling(src: pd.DataFrame, tgt: pd.DataFrame, feats: list, origins: list, cal_h: int, test_h: int,
                models: list, aligners: list, cfg: Config, direction: str = "", source_mode: str | None = None,
                incity_models: list | None = None, include_expanding: bool = True,
                include_baselines: bool = True, include_ridge: bool = True, verbose: bool = True):
    """Evaluate every method on every rolling test window.

    For window w (origin t):  calibration = target[t-cal_h : t], test = target[t : t+test_h],
    source training = source[:t] (causal) or all source hours (source_mode='all').
    Returns (results, predictions) as long DataFrames.
    """
    source_mode = source_mode or cfg.source_mode
    _check_aligned(src, tgt)
    incity_models = models if incity_models is None else incity_models
    dts = tgt["datetime"].reset_index(drop=True)
    ys, yt_all = src["demand"].values.astype(float), tgt["demand"].values.astype(float)
    Xs_df, Xt_df = src[feats].reset_index(drop=True), tgt[feats].reset_index(drop=True)
    Xs, Xt = Xs_df.values.astype(float), Xt_df.values.astype(float)
    hour, wkend = tgt["hour"].values, tgt["is_weekend"].values
    s_hour, s_wk = src["hour"].values, src["is_weekend"].values
    res, pr_rows = [], []

    def add(w, t, method, family, model, aligner, y, p):
        assert len(p) == len(y), f"Prediction length mismatch: {len(p)} vs {len(y)}"
        m = metrics(y, p)
        res.append({"direction": direction, "window": w, "origin": t, "origin_dt": dts.iloc[t],
                    "method": method, "family": family, "model": model, "aligner": aligner,
                    "cal_h": cal_h, **m})
        pr_rows.append((direction, w, method, np.arange(t, t + len(y)), y, np.clip(p, 0, None)))

    t_start = time.time()
    for w, t in enumerate(origins):
        c0, t1 = t - cal_h, t + test_h
        s_end = t if source_mode == "past" else len(src)
        assert 0 <= c0 < t < t1 <= len(tgt), f"Invalid window bounds: c0={c0}, t={t}, t1={t1}"
        if source_mode == "past":
            assert s_end <= t, f"Temporal leakage: source train end {s_end} > test start {t}"
        assert not np.isnan(Xs[:s_end]).any(), "NaN detected in source training features"
        assert not np.isnan(Xt[c0:t1]).any(), "NaN detected in target calibration/test features"
        Xtr, ytr = Xs[:s_end], ys[:s_end]
        Xc, yc = Xt[c0:t], yt_all[c0:t]
        Xte, yte = Xt[t:t1], yt_all[t:t1]

        if include_baselines:
            hm = pd.Series(yc).groupby(hour[c0:t]).mean()
            p = pd.Series(hour[t:t1]).map(hm).fillna(yc.mean()).values
            add(w, t, "Naive hourly avg", "baseline", "-", "-", yte, p)
            if cal_h >= 168:
                last = yc[-168:]
                add(w, t, "Seasonal naive (168h)", "baseline", "-", "-", yte, last[np.arange(test_h) % 168])
            prof = pd.DataFrame({"y": ytr, "h": s_hour[:s_end], "wk": s_wk[:s_end]}).groupby(["h", "wk"])["y"].mean()
            def lookup(hh, ww):
                return np.array([prof.get((a, b), prof.mean()) for a, b in zip(hh, ww)])
            fac = yc.sum() / max(lookup(hour[c0:t], wkend[c0:t]).sum(), 1e-9)
            add(w, t, "Source profile rescaled", "baseline", "-", "-", yte, lookup(hour[t:t1], wkend[t:t1]) * fac)

        if include_ridge:
            al_s, al_t = Aligner("Standard").fit(ytr), Aligner("Standard").fit(yc)
            rp = make_ridge_ohe(feats).fit(Xs_df.iloc[:s_end], al_s.transform(ytr))
            add(w, t, "Ridge OHE cross-city", "linear", "Ridge", "Standard", yte,
                al_t.inverse(rp.predict(Xt_df.iloc[t:t1])))

        for mn in models:
            for an in aligners:
                al_s, al_t = Aligner(an).fit(ytr), Aligner(an).fit(yc)
                mdl = make_model(mn, cfg).fit(Xtr, al_s.transform(ytr))
                add(w, t, f"Cross-city {mn} | {an}", "xcity", mn, an, yte, al_t.inverse(mdl.predict(Xte)))

        for mn in incity_models:
            mdl = make_model(mn, cfg).fit(Xc, yc)
            add(w, t, f"In-city {mn} (cal-only)", "incity_cal", mn, "-", yte, mdl.predict(Xte))
            if include_expanding:
                mdl = make_model(mn, cfg).fit(Xt[:t], yt_all[:t])
                add(w, t, f"In-city {mn} (expanding)", "incity_exp", mn, "-", yte, mdl.predict(Xte))
        if verbose and (w % 4 == 0 or w == len(origins) - 1):
            print(f"  [{direction}] window {w+1}/{len(origins)} done ({time.time()-t_start:.0f}s)")

    res = pd.DataFrame(res)
    pr = pd.DataFrame({
        "direction": np.concatenate([[r[0]] * len(r[3]) for r in pr_rows]),
        "window": np.concatenate([[r[1]] * len(r[3]) for r in pr_rows]).astype(np.int32),
        "method": np.concatenate([[r[2]] * len(r[3]) for r in pr_rows]),
        "pos": np.concatenate([r[3] for r in pr_rows]).astype(np.int32),
        "y_true": np.concatenate([r[4] for r in pr_rows]),
        "y_pred": np.concatenate([r[5] for r in pr_rows])})
    return res, pr


def select_by_validation(res: pd.DataFrame, sel_windows, family: str, by=("model", "aligner")) -> pd.Series:
    """Pick the configuration with the highest mean R2 over the SELECTION windows only."""
    sub = res[(res["family"] == family) & (res["window"].isin(sel_windows))]
    g = sub.groupby(list(by))["R2"].mean().sort_values(ascending=False)
    best = g.index[0]
    best = best if isinstance(best, tuple) else (best,)
    row = sub[(sub[list(by)] == pd.Series(dict(zip(by, best)))).all(axis=1)].iloc[0]
    return pd.Series({"method": row["method"], "val_R2": g.iloc[0], **dict(zip(by, best))})


def split_windows(res: pd.DataFrame, n_sel: int):
    w = sorted(res["window"].unique())
    if len(w) < n_sel + 3:
        raise ValueError(f"Only {len(w)} windows; need at least n_selection_windows+3 = {n_sel+3}. "
                         "Add months or reduce cfg.n_selection_windows / test_h.")
    return w[:n_sel], w[n_sel:]


def build_comparison(res: pd.DataFrame, preds: pd.DataFrame, tgt: pd.DataFrame, direction: str, cfg: Config):
    """Final comparison on TEST windows only (selection windows excluded).

    Returns (comparison_table, chosen_methods dict, per_month_table, window_level_table).
    """
    r = res[res["direction"] == direction]
    pdir = preds[preds["direction"] == direction]
    sel_w, test_w = split_windows(r, cfg.n_selection_windows)
    chosen = {
        "Cross-city (val-selected)": select_by_validation(r, sel_w, "xcity")["method"],
        "In-city same-budget (val-selected)": select_by_validation(r, sel_w, "incity_cal", by=("model",))["method"],
    }
    if (r["family"] == "incity_exp").any():
        chosen["In-city expanding (val-selected)"] = select_by_validation(r, sel_w, "incity_exp", by=("model",))["method"]
    for m in ["Naive hourly avg", "Seasonal naive (168h)", "Source profile rescaled", "Ridge OHE cross-city"]:
        if (r["method"] == m).any():
            chosen[m] = m
    ref = "Cross-city (val-selected)"
    arr, y = {}, None
    for label, method in chosen.items():
        d = pdir[(pdir["method"] == method) & (pdir["window"].isin(test_w))].sort_values("pos")
        arr[label] = d["y_pred"].values
        if y is None:
            y, pos = d["y_true"].values, d["pos"].values
    table = block_bootstrap_compare(y, arr, ref, cfg.n_boot, cfg.boot_block_h, cfg.seed)
    table.insert(1, "underlying", [chosen[m] for m in table["method"]])
    # window-level view (robust to pooling effects)
    wl = []
    for label, method in chosen.items():
        v = r[(r["method"] == method) & (r["window"].isin(test_w))]
        mean, lo, hi = bootstrap_mean_ci(v["R2"].values, seed=cfg.seed)
        wl.append({"method": label, "mean_window_R2": mean, "mean_R2_lo": lo, "mean_R2_hi": hi,
                   "median_window_R2": v["R2"].median(), "mean_window_WAPE": v["WAPE"].mean(),
                   "n_windows": len(v)})
    wl = pd.DataFrame(wl)
    table = table.merge(wl, on="method")
    table.insert(0, "direction", direction)
    # per month (pooled hours of test windows)
    months = pd.to_datetime(tgt["datetime"].iloc[pos]).dt.month.values
    pm = []
    for label in arr:
        for mo in sorted(set(months)):
            msk = months == mo
            if msk.sum() >= 24:
                mt = metrics(y[msk], arr[label][msk])
                pm.append({"direction": direction, "method": label, "month": MONTH_NAMES[mo - 1],
                           "hours": int(msk.sum()), "R2": mt["R2"], "WAPE": mt["WAPE"]})
    return table, chosen, pd.DataFrame(pm), wl


def legacy_split_eval(src: pd.DataFrame, tgt: pd.DataFrame, feats: list, models: list, cfg: Config,
                      scalers=("Standard", "MinMax", "Robust")) -> pd.DataFrame:
    """Re-run the ORIGINAL July protocol (20% cal / 60% val / 20% test, single month) with the new code.
    Use it on a single month's frames to check that the new pipeline reproduces the July numbers."""
    _check_aligned(src, tgt)
    n = len(tgt)
    cal_end, test_start = int(n * 0.2), int(n * 0.8)
    Xs, ys = src[feats].values.astype(float), src["demand"].values.astype(float)
    Xt, yt = tgt[feats].values.astype(float), tgt["demand"].values.astype(float)
    rows = []
    for sc in scalers:
        al_s, al_t = Aligner(sc).fit(ys), Aligner(sc).fit(yt[:cal_end])
        for mn in models:
            mdl = make_model(mn, cfg).fit(Xs, al_s.transform(ys))
            pv = al_t.inverse(mdl.predict(Xt[cal_end:test_start]))
            pt = al_t.inverse(mdl.predict(Xt[test_start:]))
            rows.append({"scaler": sc, "model": mn, "val_R2": metrics(yt[cal_end:test_start], pv)["R2"],
                         **{f"test_{k}": v for k, v in metrics(yt[test_start:], pt).items()}})
    out = pd.DataFrame(rows).sort_values("val_R2", ascending=False).reset_index(drop=True)
    out["selected_on_val"] = [True] + [False] * (len(out) - 1)
    return out


def run_budget_curve(src, tgt, feats, budgets, test_h, cfg, direction, models, aligners, verbose=True):
    """Same test windows for every calibration budget (origins start after max(budgets), min_train_h)."""
    first = max(max(budgets), cfg.min_train_h)
    origins = make_origins(tgt["datetime"], max(budgets), test_h, cfg.min_train_h, first=first)
    allres = []
    for b in budgets:
        r, _ = run_rolling(src, tgt, feats, origins, b, test_h, models, aligners, cfg, direction=direction,
                           incity_models=models[:1], include_expanding=False, verbose=False)
        allres.append(r)
        if verbose:
            print(f"  [{direction}] budget {b}h done ({len(origins)} windows)")
    return pd.concat(allres, ignore_index=True), origins


def summarize_budget(res: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rows = []
    for (d, b, method), g in res.groupby(["direction", "cal_h", "method"]):
        mean, lo, hi = bootstrap_mean_ci(g["R2"].values, seed=seed)
        rows.append({"direction": d, "cal_h": b, "method": method, "family": g["family"].iloc[0],
                     "model": g["model"].iloc[0], "aligner": g["aligner"].iloc[0], "mean_R2": mean,
                     "R2_lo": lo, "R2_hi": hi, "mean_WAPE": g["WAPE"].mean(), "n_windows": len(g)})
    return pd.DataFrame(rows)


def month_transfer_matrix(src, tgt, feats, months, model: str, aligner: str, cal_h: int, cfg: Config,
                          direction: str = "") -> pd.DataFrame:
    """Train on SOURCE month a  ->  calibrate on the first cal_h hours of TARGET month b  ->  test on the
    rest of month b. Cells with a > b use 'future' source data (descriptive, not a forecasting setup)."""
    _check_aligned(src, tgt)
    rows = []
    for a in months:
        sa = np.where(src["month"].values == a)[0]
        Xa, ya = src[feats].values[sa].astype(float), src["demand"].values[sa].astype(float)
        al_s = Aligner(aligner).fit(ya)
        mdl = make_model(model, cfg).fit(Xa, al_s.transform(ya))
        for b in months:
            ib = np.where(tgt["month"].values == b)[0]
            cal, te = ib[:cal_h], ib[cal_h:]
            if len(te) < 24:
                continue
            yc = tgt["demand"].values[cal].astype(float)
            al_t = Aligner(aligner).fit(yc)
            p = al_t.inverse(mdl.predict(tgt[feats].values[te].astype(float)))
            yte = tgt["demand"].values[te].astype(float)
            m = metrics(yte, p)
            rows.append({"direction": direction, "src_month": MONTH_NAMES[a - 1], "tgt_month": MONTH_NAMES[b - 1],
                         "src_m": a, "tgt_m": b, "R2": m["R2"], "WAPE": m["WAPE"], "RMSE": m["RMSE"],
                         "causal": a < b, "same_month": a == b, "model": model, "aligner": aligner})
    return pd.DataFrame(rows)


def parse_xcity(method: str):
    """'Cross-city LightGBM | Standard' -> ('LightGBM', 'Standard')."""
    body = method.replace("Cross-city", "").strip()
    model, aligner = [x.strip() for x in body.split("|")]
    return model, aligner


def load_chosen(cfg: Config, direction: str, label: str = "Cross-city (val-selected)"):
    """(model, aligner) that was selected on the validation windows in notebook 03."""
    t = load_table(cfg, "comparison_table")
    row = t[(t["direction"] == direction) & (t["method"] == label)]
    if row.empty:
        raise ValueError(f"No '{label}' row for {direction} in comparison_table.csv")
    return parse_xcity(row["underlying"].iloc[0])


def dataset_summary(cfg: Config) -> pd.DataFrame:
    """Paper Table 1: one row per city."""
    q = qc_summary(cfg)
    rows = []
    for city in CITIES:
        ch = build_city_hourly(cfg, city)
        qc = q[q["city"] == city]
        rows.append({
            "City": city, "Months": f"{MONTH_NAMES[cfg.months[0]-1][:3]}-{MONTH_NAMES[cfg.months[-1]-1][:3]} {cfg.year}",
            "Hours": len(ch), "Trips (all)": int(qc["rows_in_month"].sum()),
            "% trips with station id": round(100 * qc["rows_in_month"].mul(qc["pct_trips_with_station_id"] / 100).sum()
                                             / max(qc["rows_in_month"].sum(), 1), 1),
            "Stations": int(station_table(cfg, city).shape[0]),
            "Station-hour rows": int(qc["station_hour_rows"].sum()),
            "Mean trips/h": round(ch["demand"].mean(), 1), "Peak trips/h": int(ch["demand"].max()),
            "Hours with 0 trips": int((ch["demand"] == 0).sum()),
            "Weather imputed (h)": int(ch["weather_imputed"].sum())})
    return pd.DataFrame(rows)


# =============================================================================
# 6. STATION-LEVEL ENGINE (PHASE 1) + CLUSTER FEATURE (PHASE 3)
# =============================================================================
def _lookup(keys, series_map: pd.Series, fill):
    idx = series_map.index.get_indexer(np.asarray(keys, dtype=object))
    return np.where(idx >= 0, series_map.values[np.clip(idx, 0, None)], fill)


def build_station_frame(sh: pd.DataFrame, hourly: pd.DataFrame, start: int, end: int, feats: list,
                        dense: bool = False, stations=None) -> pd.DataFrame:
    """Station-hour rows for hourly positions [start, end).  Sparse = only hours with >=1 trip (as in July
    study). Dense = full station x hour grid with zeros for the given station list."""
    h = hourly.iloc[start:end]
    if len(h) == 0:
        raise ValueError("empty hour range")
    hdt = pd.DatetimeIndex(h["datetime"].values)
    s = sh[(sh["datetime"] >= hdt[0]) & (sh["datetime"] <= hdt[-1])]
    if not dense:
        pos = hdt.get_indexer(pd.DatetimeIndex(s["datetime"].values))
        keep = pos >= 0
        s, pos = s[keep], pos[keep]
        out = {"station_id": s["station_id"].values, "datetime": s["datetime"].values,
               "demand": s["demand"].values.astype(np.float32)}
        for c in feats:
            out[c] = h[c].values.astype(np.float32)[pos]
        return pd.DataFrame(out)
    stations = np.asarray(sorted(set(stations)), dtype=object)
    S, T = len(stations), len(h)
    if S * T > 25_000_000:
        raise MemoryError(f"Dense grid would have {S*T:,} rows; restrict stations or the time range.")
    sidx = pd.Index(stations)
    s = s[s["station_id"].isin(sidx)]
    si = sidx.get_indexer(s["station_id"].values)
    ti = hdt.get_indexer(pd.DatetimeIndex(s["datetime"].values))
    mat = np.zeros((S, T), dtype=np.float32)
    mat[si, ti] = s["demand"].values
    out = {"station_id": np.repeat(stations, T), "datetime": np.tile(hdt.values, S), "demand": mat.ravel()}
    for c in feats:
        out[c] = np.tile(h[c].values.astype(np.float32), S)
    return pd.DataFrame(out)


def add_station_features(df: pd.DataFrame, ref: pd.DataFrame, st: pd.DataFrame, aware: bool,
                         cluster_map: pd.Series | None = None) -> list:
    """Adds optional station features IN PLACE and returns the list of new feature names.

    aware=True  -> station_rel_intensity (station mean / city mean, from the REFERENCE window only,
                   scale-free so it transfers across cities) and dist_norm.
    cluster_map -> station_cluster (-1 = station unknown to the clustering).
    """
    new = []
    if aware:
        city_mean = float(ref["demand"].mean())
        sm = ref.groupby("station_id")["demand"].mean() / max(city_mean, 1e-9)
        df["station_rel_intensity"] = _lookup(df["station_id"].values, sm, 1.0).astype(np.float32)
        dn = st.set_index("station_id")["dist_norm"]
        df["dist_norm"] = _lookup(df["station_id"].values, dn, float(dn.median())).astype(np.float32)
        new += ["station_rel_intensity", "dist_norm"]
    if cluster_map is not None:
        df["station_cluster"] = _lookup(df["station_id"].values, cluster_map, -1).astype(np.int32)
        new.append("station_cluster")
    return new


def station_transfer_eval(cfg: Config, sh_src, sh_tgt, hr_src, hr_tgt, st_src, st_tgt, month: int,
                          direction: str, dense: bool = False, aware: bool = False,
                          cluster: tuple | None = None, models: list | None = None,
                          aligner: str = "Standard", also_unaligned: bool = True,
                          source_mode: str | None = None) -> list:
    """Station-hour transfer for ONE target month.

    train = source rows before the month (causal) or all; calibration = first cal_h hours of the target
    month; test = remainder of that month.  Returns a list of result dicts (one per model/alignment).
    cluster = (k, mode) adds a K-Means station_cluster feature fitted on source stations only.
    """
    source_mode = source_mode or cfg.source_mode
    models = models or cfg.station_models
    feats = cfg.features
    ms = int(np.where(hr_tgt["month"].values == month)[0][0])
    me = int(np.where(hr_tgt["month"].values == month)[0][-1]) + 1
    tr_end = ms if source_mode == "past" else len(hr_src)
    if tr_end < 24:
        raise ValueError("no source history before this month; pick a later target month or source_mode='all'")
    # --- frames ---
    tr_sparse = build_station_frame(sh_src, hr_src, 0, tr_end, feats, dense=False)
    tr_st = tr_sparse["station_id"].unique() if dense else None
    tr = build_station_frame(sh_src, hr_src, 0, tr_end, feats, dense=True, stations=tr_st) if dense else tr_sparse
    cal_sparse = build_station_frame(sh_tgt, hr_tgt, ms, ms + cfg.cal_h, feats, dense=False)
    c_st = cal_sparse["station_id"].unique() if dense else None
    cal = build_station_frame(sh_tgt, hr_tgt, ms, ms + cfg.cal_h, feats, dense=True, stations=c_st) if dense else cal_sparse
    te = build_station_frame(sh_tgt, hr_tgt, ms + cfg.cal_h, me, feats, dense=dense, stations=c_st)
    if len(te) == 0 or len(cal) == 0:
        raise ValueError("empty calibration/test frame")
    # --- optional station features ---
    cmap_s = cmap_t = None
    if cluster is not None:
        cmap_s, cmap_t = fit_station_clusters(st_src, st_tgt, cluster[0], cluster[1], cfg.seed)
    f_train = feats + add_station_features(tr, tr, st_src, aware, cmap_s)
    add_station_features(cal, cal, st_tgt, aware, cmap_t)
    add_station_features(te, cal, st_tgt, aware, cmap_t)      # target stats come from the CALIBRATION window only
    # --- subsample the (possibly huge) training set ---
    y_tr_full = tr["demand"].values.astype(float)
    al_s = Aligner(aligner).fit(y_tr_full)
    al_t = Aligner(aligner).fit(cal["demand"].values.astype(float))
    if len(tr) > cfg.station_max_train_rows:
        tr = tr.sample(cfg.station_max_train_rows, random_state=cfg.seed)
    Xtr, ytr = tr[f_train].values, tr["demand"].values.astype(float)
    Xte, yte = te[f_train].values, te["demand"].values.astype(float)
    unseen = float((te["station_id"].isin(set(cal["station_id"]))).mean())
    out = []
    for mn in models:
        base = {"direction": direction, "month": MONTH_NAMES[month - 1], "grid": "dense" if dense else "sparse",
                "station_aware": aware, "cluster": f"{cluster[1]}-k{cluster[0]}" if cluster else "none",
                "model": mn, "train_rows": len(tr), "test_rows": len(te), "test_rows_known_station": unseen}
        if also_unaligned:
            mdl = make_model(mn, cfg, station_level=True).fit(Xtr, ytr)
            out.append({**base, "alignment": "none (raw)", **metrics(yte, mdl.predict(Xte))})
        mdl = make_model(mn, cfg, station_level=True).fit(Xtr, al_s.transform(ytr))
        out.append({**base, "alignment": aligner, **metrics(yte, al_t.inverse(mdl.predict(Xte)))})
    return out


# =============================================================================
# 7. SHAP, PLOTS, EXPORT
# =============================================================================
def shap_tree_values(model, X: pd.DataFrame):
    import shap
    ex = shap.TreeExplainer(model)
    sv = np.asarray(ex.shap_values(X))
    base = float(np.ravel(ex.expected_value)[0])
    return sv, base


def importance_pct(sv: np.ndarray, feats: list) -> pd.Series:
    imp = np.abs(sv).mean(axis=0)
    return pd.Series(imp / imp.sum() * 100, index=feats)


def rank_agreement(a: pd.Series, b: pd.Series) -> dict:
    from scipy.stats import kendalltau, spearmanr
    b = b.reindex(a.index)
    rho, p = spearmanr(a.values, b.values)
    tau, pt = kendalltau(a.values, b.values)
    k = min(3, len(a))
    top = len(set(a.nlargest(k).index) & set(b.nlargest(k).index)) / k
    return {"spearman": rho, "spearman_p": p, "kendall": tau, "kendall_p": pt, "top3_overlap": top}


def set_paper_style():
    import matplotlib as mpl
    mpl.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.3, "grid.linestyle": "--", "figure.dpi": 110,
                         "savefig.dpi": 300, "legend.frameon": False})


def save_fig(cfg: Config, fig, name: str):
    d = cfg.dir("figures")
    fig.savefig(d / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight")      # vector version for IEEE/LaTeX
    print(f"Saved figure -> {d / (name + '.png')} (+ .pdf)")


def plot_budget_curve(summary: pd.DataFrame, direction: str, methods: list, ax=None, title=None):
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    for m in methods:
        d = summary[(summary["direction"] == direction) & (summary["method"] == m)].sort_values("cal_h")
        if d.empty:
            continue
        ax.plot(d["cal_h"], d["mean_R2"], marker="o", label=m)
        ax.fill_between(d["cal_h"], d["R2_lo"], d["R2_hi"], alpha=0.15)
    ax.set_xlabel("Calibration budget (hours of target-city data)")
    ax.set_ylabel("Mean window R$^2$")
    ax.set_title(title or direction)
    ax.set_xscale("log")
    ax.set_xticks(sorted(summary["cal_h"].unique()))
    ax.set_xticklabels([str(int(x)) for x in sorted(summary["cal_h"].unique())])
    ax.legend(fontsize=8)
    return ax


def plot_matrix(df: pd.DataFrame, value: str, months: list, ax=None, title="", vmin=None, vmax=1.0, hatch_noncausal: bool = True):
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    names = [MONTH_NAMES[m - 1][:3] for m in months]
    M = np.full((len(months), len(months)), np.nan)
    for _, r in df.iterrows():
        M[months.index(int(r["src_m"])), months.index(int(r["tgt_m"]))] = r[value]
    im = ax.imshow(M, vmin=vmin, vmax=vmax, cmap="viridis")
    ax.set_xticks(range(len(months)), names)
    ax.set_yticks(range(len(months)), names)
    ax.set_xlabel("Target month (calibration + test)")
    ax.set_ylabel("Source month (training)")
    ax.set_title(title)
    ax.grid(False)
    for i in range(len(months)):
        for j in range(len(months)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] < (np.nanmax(M) + np.nanmin(M)) / 2 else "black")
            if hatch_noncausal and months[i] > months[j]:
                from matplotlib.patches import Rectangle
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="///", edgecolor="white", linewidth=0.8, alpha=0.85))
    return im


def to_latex(df: pd.DataFrame, caption: str, label: str, float_fmt: str = "{:.3f}") -> str:
    """Minimal booktabs LaTeX (no jinja2 needed)."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "--" if not np.isfinite(v) else float_fmt.format(v)
        return str(v).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    cols = [str(c).replace("_", r"\_") for c in df.columns]
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{" + "l" * len(cols) + "}", r"\toprule", " & ".join(cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(fmt(v) for v in r.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def preflight_check(cfg: Config) -> dict:
    """Verify environment libraries, writable folders, processed/raw files, and configured months."""
    report = {"ok": True, "checks": {}}
    # 1. Writable output dirs
    for sub in ("processed", "results", "figures"):
        p = cfg.dir(sub)
        writable = os.access(p, os.W_OK)
        report["checks"][f"writable_{sub}"] = writable
        if not writable:
            report["ok"] = False
    # 2. Required libraries
    for pkg in ("numpy", "pandas", "sklearn", "xgboost", "lightgbm", "matplotlib"):
        try:
            __import__(pkg)
            report["checks"][f"pkg_{pkg}"] = True
        except ImportError:
            report["checks"][f"pkg_{pkg}"] = False
    # 3. Processed city-hour & weather files for configured months
    missing_proc = []
    for c in CITIES:
        if not (cfg.dir("processed") / f"weather_{c}.csv").exists():
            missing_proc.append(f"weather_{c}.csv")
        for m in cfg.months:
            f = cfg.dir("processed") / f"{c}_{cfg.month_tag(m)}_city_hour.csv"
            if not f.exists():
                missing_proc.append(f.name)
    report["checks"]["missing_processed_files"] = missing_proc
    print("Preflight check:", "PASS" if report["ok"] and not missing_proc else "CHECK WARNINGS")
    for k, v in report["checks"].items():
        print(f"  - {k}: {v}")
    return report
