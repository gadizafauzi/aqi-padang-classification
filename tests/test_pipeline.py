"""Smoke test & sanity check (bisa dijalankan dengan `pytest` atau `python tests/test_pipeline.py`)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.pipeline import (aqi_to_category, build_all, chronological_split, clean, load_raw, make_features,
                          to_3h_series, feature_columns)
from src.predict import predict_input, validate_input

VALID = dict(aqi_now=65, aqi_prev=64, aqi_prev2=63, aqi_prev3=62, temperature_c=26, humidity_pct=90,
             pressure_hpa=972, wind_speed_ms=1.1, wind_direction_deg=90, hour_local=12)


def raises(fn, text):
    try:
        fn()
    except ValueError as e:
        assert text in str(e), f"pesan tidak memuat {text!r}: {e}"
        return
    raise AssertionError("ValueError tidak dilempar")


# ---- kategori ----
def test_aqi_category_boundaries():
    assert aqi_to_category(0) == "Baik"
    assert aqi_to_category(50) == "Baik"
    assert aqi_to_category(51) == "Sedang"
    assert aqi_to_category(100) == "Sedang"
    assert aqi_to_category(101).startswith("Tidak Sehat bagi")
    assert aqi_to_category(151) == "Tidak Sehat"
    assert aqi_to_category(301) == "Berbahaya"


# ---- cleaning ----
def test_clean_drops_useless_columns_and_dupes():
    raw = load_raw()
    cl = clean(raw)
    for c in ["pm25_conc", "city", "state", "country", "latitude", "longitude", "main_pollutant_us"]:
        assert c not in cl.columns
    assert len(cl) < len(raw)
    assert cl.isna().sum().sum() == 0


def test_series_is_regular_3h():
    s = to_3h_series(clean(load_raw()))
    assert s["timestamp_data"].is_monotonic_increasing
    assert (s["timestamp_data"].diff().dropna() == pd.Timedelta(hours=3)).all()
    assert s["wind_direction_deg"].between(0, 360).all()


# ---- fitur & split ----
def test_target_is_next_step_without_leakage():
    s = to_3h_series(clean(load_raw()))
    sup = make_features(s)
    merged = sup.merge(s[["timestamp_data", "aqius"]].rename(columns={"timestamp_data": "t_next", "aqius": "aqi_true_next"}),
                       left_on=sup["timestamp_data"] + pd.Timedelta(hours=3), right_on="t_next")
    assert (merged["target_aqi"] == merged["aqi_true_next"]).all()
    assert "target_aqi" not in feature_columns() and "target" not in feature_columns()
    assert "aqicn" not in feature_columns()


def test_chronological_split_no_overlap():
    _, _, sup = build_all()
    tr, va, te = chronological_split(sup)
    assert tr.timestamp_data.max() < va.timestamp_data.min() <= va.timestamp_data.max() < te.timestamp_data.min()
    assert len(tr) + len(va) + len(te) == len(sup)


# ---- validasi input ----
def test_validate_ok():
    assert validate_input(dict(VALID)) is True


def test_validate_missing_column():
    d = dict(VALID); d.pop("humidity_pct")
    raises(lambda: validate_input(d), "Kolom wajib hilang")


def test_validate_empty_value():
    raises(lambda: validate_input({**VALID, "temperature_c": None}), "kosong")
    raises(lambda: validate_input({**VALID, "temperature_c": float("nan")}), "kosong")


def test_validate_wrong_type_and_range():
    raises(lambda: validate_input({**VALID, "humidity_pct": "tinggi"}), "harus angka")
    raises(lambda: validate_input({**VALID, "humidity_pct": 150}), "di luar rentang")
    raises(lambda: validate_input({**VALID, "hour_local": 24}), "di luar rentang")


# ---- inference ----
def test_predict_smoke_scenarios():
    scenarios = [
        {**VALID, "aqi_now": 30, "aqi_prev": 28, "aqi_prev2": 30, "aqi_prev3": 25},
        {**VALID, "aqi_now": 60, "aqi_prev": 62, "aqi_prev2": 58, "aqi_prev3": 55},
        {**VALID, "aqi_now": 120, "aqi_prev": 115, "aqi_prev2": 110, "aqi_prev3": 100},
        {**VALID, "aqi_now": 95, "aqi_prev": 80, "aqi_prev2": 70, "aqi_prev3": 60, "hour_local": 22},
        {**VALID, "aqi_now": 20, "aqi_prev": 25, "aqi_prev2": 40, "aqi_prev3": 45, "humidity_pct": 99},
    ]
    for sc in scenarios:
        out = predict_input(sc)
        assert out["prediction"] in out["probability"]
        assert abs(sum(out["probability"].values()) - 1) < 1e-6
    # kewajaran domain: AQI sangat rendah tidak diprediksi "Tidak Sehat"
    assert not predict_input(scenarios[0])["prediction"].startswith("Tidak Sehat")


def test_predict_rejects_invalid():
    raises(lambda: predict_input({**VALID, "aqi_now": -5}), "di luar rentang")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f(); print("OK  ", f.__name__)
    print(f"\n{len(fns)}/{len(fns)} tes lulus")
