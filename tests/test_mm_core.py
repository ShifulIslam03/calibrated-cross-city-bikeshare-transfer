"""Boundary, temporal-leakage, and data-integrity checks for mm_core.py and processed data."""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import mm_core as mm

def run_all_tests():
    cfg = mm.init(str(ROOT))
    expected_hours = 3672

    cities = {}
    for c in mm.CITIES:
        df = mm.build_city_hourly(cfg, c)
        cities[c] = df
        assert len(df) == expected_hours, f"{c}: expected {expected_hours} rows, got {len(df)}"
        assert df["datetime"].is_unique, f"{c}: duplicate timestamps found"
        assert df["datetime"].is_monotonic_increasing, f"{c}: timestamps not sorted"
        assert (df["datetime"].diff().dropna() == pd.Timedelta(hours=1)).all(), f"{c}: hourly gap detected"
        assert (df["demand"] >= 0).all(), f"{c}: negative demand detected"
        assert not df[cfg.features].isna().any().any(), f"{c}: NaNs in base features"
        print(f"[PASS] {c} hourly data ({len(df)}h, 0 duplicates, 0 NaNs)")

    mm._check_aligned(cities["NYC"], cities["Chicago"])
    print("[PASS] NYC and Chicago timestamps aligned")

    origins = mm.make_origins(cities["NYC"]["datetime"], cfg.cal_h, cfg.test_h, cfg.min_train_h)
    assert len(origins) == 17, f"Expected 17 rolling windows, got {len(origins)}"
    for w, t in enumerate(origins):
        c0, t1 = t - cfg.cal_h, t + cfg.test_h
        assert 0 <= c0 < t < t1 <= len(cities["NYC"])
        if w > 0:
            assert origins[w - 1] + cfg.test_h <= t, f"Window {w} overlaps window {w-1}"
    print(f"[PASS] Rolling-origin boundaries verified ({len(origins)} windows, 0 overlap)")

    rwr = mm.load_table(cfg, "rolling_window_results")
    sel, tst = mm.split_windows(rwr, cfg.n_selection_windows)
    assert set(sel).isdisjoint(set(tst)) and len(sel) == 4 and len(tst) == 13
    print("[PASS] Selection/test split verified (4 selection, 13 test)")
    print("\nALL SANITY TESTS PASSED!")

if __name__ == "__main__":
    run_all_tests()
