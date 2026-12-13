"""Pipeline data: cleaning -> agregasi 3 jam -> fitur -> split kronologis.

Semua fungsi murni (tanpa efek samping) agar mudah diuji dan dipakai ulang oleh
notebook, skrip training, dan aplikasi Streamlit.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

WEATHER_COLS = ["temperature_c", "pressure_hpa", "humidity_pct", "wind_speed_ms", "wind_direction_deg"]


def load_yaml(name: str) -> dict:
    with open(ROOT / "config" / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


CONFIG = load_yaml("config.yaml")
PARAMS = load_yaml("params.yaml")
CATEGORY_LABELS = [c["label"] for c in CONFIG["aqi_categories"]]


# --------------------------------------------------------------------------- #
# Kategori AQI
# --------------------------------------------------------------------------- #
def aqi_to_category(aqi) -> str:
    """Ubah nilai AQI-US menjadi label kategori."""
    for c in CONFIG["aqi_categories"]:
        if aqi <= c["max"]:
            return c["label"]
    return CONFIG["aqi_categories"][-1]["label"]


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    path = ROOT / (path or CONFIG["paths"]["raw_data"])
    return pd.read_csv(path)


def audit_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan kualitas data per kolom (tipe, missing, jumlah nilai unik)."""
    return pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(1),
            "n_unique": df.nunique(),
        }
    )


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Bersihkan data mentah.

    Langkah:
    1. Parse timestamp (UTC).
    2. Buang kolom tanpa informasi: semua-NaN (pm25_conc) dan konstan
       (city, state, country, latitude, longitude, main_pollutant_us).
    3. Buang baris duplikat hasil scraping ulang (nilai identik selain waktu ambil).
    4. Urutkan menurut waktu ambil.
    """
    out = df.copy()
    out["timestamp_ambil"] = pd.to_datetime(out["timestamp_ambil"])
    out["timestamp_data"] = pd.to_datetime(out["timestamp_data"], utc=True).dt.tz_localize(None)

    drop = [c for c in out.columns if out[c].isna().all() or (out[c].nunique(dropna=True) <= 1)]
    out = out.drop(columns=drop)

    subset = [c for c in out.columns if c != "timestamp_ambil"]
    out = out.drop_duplicates(subset=subset, keep="first")
    return out.sort_values("timestamp_ambil").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Agregasi ke deret waktu 3 jam
# --------------------------------------------------------------------------- #
def to_3h_series(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Satu baris per timestamp_data (AQI diperbarui tiap 3 jam).

    AQI konstan dalam satu timestamp_data, sedangkan cuaca berubah tiap jam,
    sehingga cuaca diagregasi dengan rata-rata.
    """
    g = clean_df.groupby("timestamp_data")
    agg = g[WEATHER_COLS].mean()
    agg["aqius"] = g["aqius"].first()
    agg["n_obs"] = g.size()
    agg = agg.reset_index().sort_values("timestamp_data").reset_index(drop=True)

    # Arah angin bersifat melingkar -> rata-rata vektor, bukan rata-rata sudut
    rad = np.deg2rad(clean_df["wind_direction_deg"])
    vec = pd.DataFrame(
        {"timestamp_data": clean_df["timestamp_data"], "s": np.sin(rad), "c": np.cos(rad)}
    ).groupby("timestamp_data").mean()
    ang = (np.rad2deg(np.arctan2(vec["s"], vec["c"])) % 360).rename("wind_direction_deg")
    agg["wind_direction_deg"] = agg["timestamp_data"].map(ang)
    return agg


# --------------------------------------------------------------------------- #
# Fitur
# --------------------------------------------------------------------------- #
def make_features(series: pd.DataFrame, horizon: int | None = None) -> pd.DataFrame:
    """Bangun dataset supervised: fitur saat t -> kategori AQI pada t + horizon."""
    horizon = horizon or PARAMS["horizon_steps"]
    df = series.copy().sort_values("timestamp_data").reset_index(drop=True)
    offset = CONFIG["dataset"]["timezone_offset_hours"]
    local = df["timestamp_data"] + pd.Timedelta(hours=offset)
    df["hour_local"] = local.dt.hour

    df["hour_sin"] = np.sin(2 * np.pi * df["hour_local"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_local"] / 24)
    rad = np.deg2rad(df["wind_direction_deg"])
    df["wind_dir_sin"] = np.sin(rad)
    df["wind_dir_cos"] = np.cos(rad)

    df["aqi_now"] = df["aqius"]
    df["aqi_prev"] = df["aqius"].shift(1)
    df["aqi_roll_mean_4"] = df["aqius"].rolling(4).mean()

    df["target_aqi"] = df["aqius"].shift(-horizon)
    df["target"] = df["target_aqi"].map(lambda v: aqi_to_category(v) if pd.notna(v) else np.nan)
    df["current_category"] = df["aqius"].map(aqi_to_category)
    return df.dropna(subset=["aqi_prev", "aqi_roll_mean_4", "target"]).reset_index(drop=True)


def feature_columns(with_lag: bool = True) -> list[str]:
    f = PARAMS["features"]
    cols = f["weather"] + f["time"]
    return cols + f["lag"] if with_lag else cols


def chronological_split(df: pd.DataFrame):
    """Split train/valid/test berurutan waktu (mencegah kebocoran dari masa depan)."""
    n = len(df)
    n_tr = int(n * PARAMS["split"]["train"])
    n_va = int(n * PARAMS["split"]["valid"])
    return df.iloc[:n_tr], df.iloc[n_tr : n_tr + n_va], df.iloc[n_tr + n_va :]


def build_all(raw_path: str | None = None):
    """Jalankan seluruh pipeline dari CSV mentah -> (clean, series, supervised)."""
    raw = load_raw(raw_path)
    cl = clean(raw)
    series = to_3h_series(cl)
    sup = make_features(series)
    return cl, series, sup
