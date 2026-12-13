"""Inference + validasi input untuk prototipe (dipakai Streamlit & tes)."""
from __future__ import annotations

from functools import lru_cache
from numbers import Real

import joblib
import numpy as np
import pandas as pd

from src.pipeline import CONFIG, ROOT, aqi_to_category

SCHEMA: dict = CONFIG["input_schema"]
REQUIRED = list(SCHEMA)


@lru_cache(maxsize=2)
def load_artifact(weather_only: bool = False) -> dict:
    """Muat artefak model milik sendiri (hasil src/train.py).

    Hanya memuat file joblib buatan sendiri; jangan memuat artefak dari sumber tak tepercaya.
    """
    key = "model_weather_only" if weather_only else "model"
    return joblib.load(ROOT / CONFIG["paths"][key])


def validate_input(data: dict) -> bool:
    """Sanity check: kolom lengkap, bukan kosong, bertipe angka, dalam rentang domain.

    Mengumpulkan SEMUA masalah lalu melempar satu ValueError agar pesannya lengkap.
    """
    errors = []
    missing = [c for c in REQUIRED if c not in data]
    if missing:
        errors.append(f"Kolom wajib hilang: {missing}")
    for c in REQUIRED:
        if c in missing:
            continue
        v = data[c]
        if v is None or (isinstance(v, float) and np.isnan(v)):
            errors.append(f"'{c}' kosong")
        elif isinstance(v, bool) or not isinstance(v, (Real, np.number)):
            errors.append(f"'{c}' harus angka, diterima: {type(v).__name__}")
        else:
            lo, hi = SCHEMA[c]["min"], SCHEMA[c]["max"]
            if not (lo <= v <= hi):
                errors.append(f"'{c}'={v} di luar rentang {lo}–{hi} {SCHEMA[c]['unit']}")
    if errors:
        raise ValueError("; ".join(errors))
    return True


def to_feature_row(data: dict, features: list[str]) -> pd.DataFrame:
    """Ubah input pengguna -> baris fitur persis seperti saat training."""
    rad_w = np.deg2rad(data["wind_direction_deg"])
    h = data["hour_local"]
    lags = [data["aqi_now"], data["aqi_prev"], data["aqi_prev2"], data["aqi_prev3"]]
    row = {
        "temperature_c": data["temperature_c"],
        "pressure_hpa": data["pressure_hpa"],
        "humidity_pct": data["humidity_pct"],
        "wind_speed_ms": data["wind_speed_ms"],
        "wind_dir_sin": np.sin(rad_w),
        "wind_dir_cos": np.cos(rad_w),
        "hour_sin": np.sin(2 * np.pi * h / 24),
        "hour_cos": np.cos(2 * np.pi * h / 24),
        "aqi_now": data["aqi_now"],
        "aqi_prev": data["aqi_prev"],
        "aqi_roll_mean_4": float(np.mean(lags)),
    }
    return pd.DataFrame([row])[features]


def predict_input(data: dict, weather_only: bool = False) -> dict:
    """Validasi -> fitur -> prediksi kategori AQI 3 jam ke depan."""
    validate_input(data)
    art = load_artifact(weather_only)
    X = to_feature_row(data, art["features"])
    model = art["model"]
    pred = str(model.predict(X)[0])
    proba = dict(zip(map(str, model.classes_), map(float, model.predict_proba(X)[0])))
    return {
        "prediction": pred,
        "probability": dict(sorted(proba.items(), key=lambda kv: -kv[1])),
        "persistence_baseline": aqi_to_category(data["aqi_now"]),
        "model_name": art["model_name"],
        "features_used": art["features"],
    }
