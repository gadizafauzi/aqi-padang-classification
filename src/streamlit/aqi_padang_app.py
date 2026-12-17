"""Dashboard Analisis & Demo ML: Pemantauan dan Prediksi Kualitas Udara Lubukbergalung, Padang.

Jalankan dari root repo:  streamlit run src/streamlit/aqi_padang_app.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.pipeline import CATEGORY_LABELS, CONFIG, PARAMS, aqi_to_category
from src.predict import SCHEMA, predict_input

st.set_page_config(
    page_title="Sistem Pemantauan Kualitas Udara Lubukbergalung",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

OFFSET = pd.Timedelta(hours=CONFIG["dataset"]["timezone_offset_hours"])

AQI_INFO = {
    "Baik": {
        "color": "#16a34a",
        "bg": "#dcfce7",
        "range": "0 – 50",
        "saran": "Udara bersih dan segar. Aman untuk semua aktivitas luar ruangan dan olahraga.",
    },
    "Sedang": {
        "color": "#ca8a04",
        "bg": "#fef9c3",
        "range": "51 – 100",
        "saran": "Kualitas udara cukup baik. Kelompok yang sangat sensitif sebaiknya mengurangi aktivitas berat di luar.",
    },
    "Tidak Sehat bagi Kelompok Sensitif": {
        "color": "#ea580c",
        "bg": "#ffedd5",
        "range": "101 – 150",
        "saran": "Anak-anak, lansia, dan penderita asma/jantung sebaiknya membatasi aktivitas lama di luar ruangan.",
    },
    "Tidak Sehat": {
        "color": "#dc2626",
        "bg": "#fee2e2",
        "range": "151 – 200",
        "saran": "Kurangi aktivitas luar ruangan. Gunakan masker jika harus beraktivitas di luar.",
    },
    "Sangat Tidak Sehat": {
        "color": "#9333ea",
        "bg": "#f3e8ff",
        "range": "201 – 300",
        "saran": "Hindari aktivitas di luar ruangan dan tutup ventilasi jika memungkinkan.",
    },
    "Berbahaya": {
        "color": "#7f1d1d",
        "bg": "#fecaca",
        "range": "301 – 500",
        "saran": "Kondisi darurat kesehatan. Tetap berada di dalam ruangan.",
    },
}

FIELD_LABELS = {
    "aqi_now": "AQI Saat Ini",
    "aqi_prev": "AQI 3 Jam Lalu",
    "aqi_prev2": "AQI 6 Jam Lalu",
    "aqi_prev3": "AQI 9 Jam Lalu",
    "temperature_c": "Suhu Udara (°C)",
    "humidity_pct": "Kelembapan (%)",
    "pressure_hpa": "Tekanan Udara (hPa)",
    "wind_speed_ms": "Kecepatan Angin (m/s)",
    "wind_direction_deg": "Arah Angin (derajat 0–360)",
    "hour_local": "Jam Lokal (WIB, 0–23)",
}

# ----------------------------------------------------------------------------- CSS
st.markdown(
    """
    <style>
    [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
    [data-testid="stHeader"] { background: transparent; pointer-events: none; }
    [data-testid="stToolbar"] { pointer-events: auto; }
    .block-container { max-width: 1180px; padding-top: 3.4rem; padding-bottom: 3rem; }

    /* Navbar styling */
    div[data-testid="stHorizontalBlock"]:first-of-type {
        align-items: center;
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 0.75rem;
        margin-bottom: 1.5rem;
    }
    div[data-testid="stHorizontalBlock"]:first-of-type button[kind="secondary"] {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        color: #475569 !important;
        font-weight: 500 !important;
        padding: 0.35rem 0.5rem !important;
    }
    div[data-testid="stHorizontalBlock"]:first-of-type button[kind="secondary"]:hover {
        color: #0f294a !important;
        background: #f1f5f9 !important;
    }
    div[data-testid="stHorizontalBlock"]:first-of-type button[kind="primary"] {
        background: #0f294a !important;
        border: 1px solid #0f294a !important;
        color: #ffffff !important;
        border-radius: 999px !important;
        font-weight: 600 !important;
        padding: 0.4rem 1.1rem !important;
    }
    div[data-testid="stHorizontalBlock"]:first-of-type button[kind="primary"]:hover {
        background: #1e3a8a !important;
    }

    .nav-brand-sub { font-size: 0.7rem; font-weight: 700; letter-spacing: 0.06em; color: #64748b; text-transform: uppercase; line-height: 1.1; }
    .nav-brand-title { font-size: 1rem; font-weight: 700; color: #0f172a; line-height: 1.25; }

    .pill-tag {
        display: inline-block; background: #eff6ff; color: #1d4ed8;
        border: 1px solid #dbeafe; border-radius: 999px;
        padding: 0.28rem 0.85rem; font-size: 0.75rem; font-weight: 700;
        letter-spacing: 0.04em; margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 2.55rem; font-weight: 800; color: #0f172a;
        line-height: 1.15; margin: 0 0 1rem 0;
    }
    .hero-desc {
        font-size: 1.02rem; color: #475569; line-height: 1.6; margin-bottom: 1.4rem;
    }
    .stat-grid {
        display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; margin-bottom: 1.4rem;
    }
    .stat-box {
        background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px;
        padding: 0.85rem 0.9rem;
    }
    .stat-val { font-size: 1.45rem; font-weight: 800; color: #0f172a; line-height: 1.2; }
    .stat-lbl { font-size: 0.7rem; font-weight: 600; color: #64748b; text-transform: uppercase; margin-top: 0.25rem; }

    .station-card {
        background: linear-gradient(135deg, #0c4a6e 0%, #0284c7 55%, #38bdf8 100%);
        border-radius: 20px; padding: 2rem 1.8rem; color: #ffffff;
        box-shadow: 0 18px 36px rgba(14, 116, 144, 0.22);
        min-height: 290px; display: flex; flex-direction: column; justify-content: flex-end;
    }
    .station-pill {
        display: inline-block; width: fit-content;
        background: rgba(15, 23, 42, 0.55); color: #e0f2fe;
        padding: 0.25rem 0.7rem; border-radius: 6px;
        font-size: 0.72rem; font-weight: 700; letter-spacing: 0.05em; margin-bottom: 0.75rem;
    }
    .station-title { font-size: 1.35rem; font-weight: 700; line-height: 1.3; margin-bottom: 0.45rem; }
    .station-sub { font-size: 0.9rem; color: #e0f2fe; line-height: 1.5; }

    .status-card {
        border-radius: 14px; padding: 1.15rem 1.35rem; margin: 1rem 0;
        border-left: 6px solid;
    }
    .badge {
        display: inline-block; padding: 0.25rem 0.75rem; border-radius: 999px;
        font-weight: 600; font-size: 0.85rem; color: white; margin-bottom: 0.35rem;
    }
    .guide-card {
        border-radius: 12px; padding: 1rem; height: 100%;
        border: 1px solid #e2e8f0; background: #ffffff;
    }
    @media (max-width: 768px) {
        .hero-title { font-size: 1.85rem; }
        .stat-grid { grid-template-columns: repeat(2, 1fr); }
        .station-card { min-height: 220px; padding: 1.4rem 1.25rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------- data
@st.cache_data
def load_series() -> pd.DataFrame:
    df = pd.read_csv(ROOT / CONFIG["paths"]["series_data"], parse_dates=["timestamp_data"])
    df["waktu_wib"] = df["timestamp_data"] + OFFSET
    df["kategori"] = df["aqius"].map(aqi_to_category)
    df["jam"] = df["waktu_wib"].dt.hour
    return df


@st.cache_data
def load_training_log() -> dict:
    with open(ROOT / CONFIG["paths"]["metrics"], encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_dataset_counts() -> dict:
    raw_path = ROOT / CONFIG["paths"]["raw_data"]
    sup_path = ROOT / CONFIG["paths"]["supervised_data"]
    raw_n = sum(1 for _ in open(raw_path, encoding="utf-8")) - 1 if raw_path.exists() else None
    sup_n = sum(1 for _ in open(sup_path, encoding="utf-8")) - 1 if sup_path.exists() else None
    return {"raw_n": raw_n, "sup_n": sup_n}


series = load_series()
training_log = load_training_log()
dataset_counts = load_dataset_counts()
last = series.iloc[-1]
last_cat = last["kategori"]
last_info = AQI_INFO.get(last_cat, AQI_INFO["Sedang"])

# ----------------------------------------------------------------------------- TOP NAVBAR
if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Overview"

c_brand, c_sp, c_n1, c_n2, c_n3, c_n4, c_cta = st.columns([2.2, 0.2, 0.9, 1.2, 1.2, 1.0, 1.5])
with c_brand:
    st.markdown(
        """
        <div>
            <div class="nav-brand-sub">LUBUKBERGALUNG · PADANG</div>
            <div class="nav-brand-title">🌤️ Dashboard AQI &amp; Model ML</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c_n1:
    if st.button("Overview", key="nb_overview", width="stretch"):
        st.session_state.nav_page = "Overview"
        st.rerun()
with c_n2:
    if st.button("Eksplorasi Data", key="nb_eda", width="stretch"):
        st.session_state.nav_page = "Eksplorasi Data"
        st.rerun()
with c_n3:
    if st.button("Evaluasi Model", key="nb_eval", width="stretch"):
        st.session_state.nav_page = "Evaluasi Model"
        st.rerun()
with c_n4:
    if st.button("Metodologi", key="nb_metodologi", width="stretch"):
        st.session_state.nav_page = "Metodologi"
        st.rerun()
with c_cta:
    if st.button("Simulasi Prediksi →", key="nb_prediksi", type="primary", width="stretch"):
        st.session_state.nav_page = "Simulasi Prediksi"
        st.rerun()

page = st.session_state.nav_page


# ----------------------------------------------------------------------------- SECTIONS
def render_prediksi():
    st.subheader("🔮 Cek Prakiraan Kualitas Udara (3 Jam ke Depan)")
    st.caption("Masukkan kondisi udara & cuaca saat ini, atau pilih waktu pengamatan untuk melihat prakiraan 3 jam berikutnya.")

    mode = st.radio("Pilih cara pengisian:", ["Gunakan data pengamatan terakhir", "Isi kondisi secara manual"], horizontal=True)

    if mode == "Isi kondisi secara manual":
        with st.form("form_prediksi"):
            vals = {}
            cols = st.columns(2)
            for i, (name, s) in enumerate(SCHEMA.items()):
                is_int = isinstance(s["default"], int) and name != "wind_speed_ms"
                with cols[i % 2]:
                    vals[name] = st.number_input(
                        FIELD_LABELS.get(name, name),
                        min_value=float(s["min"]) if not is_int else int(s["min"]),
                        max_value=float(s["max"]) if not is_int else int(s["max"]),
                        value=float(s["default"]) if not is_int else int(s["default"]),
                    )
            submitted = st.form_submit_button("Lihat Prakiraan 3 Jam ke Depan", type="primary", width="stretch")
        data = vals if submitted else None
    else:
        opts = series.index[3:-1]
        labels = {i: f"{series.loc[i, 'waktu_wib']:%d %b %Y, %H:%M} WIB — AQI {int(series.loc[i, 'aqius'])}" for i in opts}
        idx = st.selectbox("Pilih waktu pengamatan:", list(opts), index=len(opts) - 1, format_func=lambda i: labels[i])
        r = series.loc[idx]
        data = {
            "aqi_now": int(r["aqius"]),
            "aqi_prev": int(series.loc[idx - 1, "aqius"]),
            "aqi_prev2": int(series.loc[idx - 2, "aqius"]),
            "aqi_prev3": int(series.loc[idx - 3, "aqius"]),
            "temperature_c": float(round(r["temperature_c"], 1)),
            "humidity_pct": float(round(r["humidity_pct"], 1)),
            "pressure_hpa": float(round(r["pressure_hpa"], 1)),
            "wind_speed_ms": float(round(r["wind_speed_ms"], 2)),
            "wind_direction_deg": float(round(r["wind_direction_deg"], 0)),
            "hour_local": int(r["jam"]),
        }

    if data is not None:
        try:
            out = predict_input(data)
        except ValueError as e:
            st.error(f"Data masukan tidak sesuai: {e}")
        else:
            pred_cat = out["prediction"]
            pred_info = AQI_INFO.get(pred_cat, AQI_INFO["Sedang"])
            pred_prob = out["probability"].get(pred_cat, max(out["probability"].values())) * 100

            st.markdown(
                f"""
                <div class="status-card" style="background:{pred_info['bg']}; border-left-color:{pred_info['color']}; color:#0f172a;">
                    <span class="badge" style="background:{pred_info['color']};">Prakiraan 3 Jam ke Depan: {pred_cat}</span>
                    <div style="font-size:0.95rem; margin-top:0.3rem;">
                        <b>Rekomendasi:</b> {pred_info['saran']}<br>
                        <span style="color:#475569; font-size:0.85rem;">
                            Probabilitas kelas terpilih ({out['model_name']}): <b>{pred_prob:.1f}%</b> ·
                            Baseline persistensi (AQI saat ini): <b>{out['persistence_baseline']}</b>
                        </span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.caption("Distribusi Probabilitas Prediksi Seluruh Kelas AQI-US")
            prob_items = sorted(out["probability"].items(), key=lambda kv: kv[1])
            p_cats = [k for k, _ in prob_items]
            p_vals = [v * 100 for _, v in prob_items]
            p_colors = [AQI_INFO.get(k, AQI_INFO["Sedang"])["color"] for k in p_cats]

            fig_prob = go.Figure(
                go.Bar(
                    x=p_vals,
                    y=p_cats,
                    orientation="h",
                    marker_color=p_colors,
                    text=[f"{v:.1f}%" for v in p_vals],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Probabilitas: %{x:.2f}%<extra></extra>",
                )
            )
            fig_prob.update_layout(
                height=240,
                margin=dict(l=12, r=40, t=12, b=16),
                plot_bgcolor="#ffffff",
                paper_bgcolor="#ffffff",
                font=dict(color="#0f172a"),
                xaxis=dict(title="Probabilitas (%)", range=[0, 110], gridcolor="#e2e8f0"),
                yaxis=dict(title=""),
            )
            st.plotly_chart(fig_prob, width="stretch")


def render_eda():
    st.subheader("🔍 Eksplorasi Data (EDA) — Lubukbergalung, Padang")
    min_d = series["waktu_wib"].min().date()
    max_d = series["waktu_wib"].max().date()

    c_flt, c_info = st.columns([1.4, 2])
    with c_flt:
        date_range = st.date_input(
            "Filter Rentang Tanggal (WIB):",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
        )
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_d, end_d = date_range
    else:
        start_d = end_d = date_range[0] if isinstance(date_range, (tuple, list)) else date_range

    mask = (series["waktu_wib"].dt.date >= start_d) & (series["waktu_wib"].dt.date <= end_d)
    filtered = series.loc[mask]

    if filtered.empty:
        st.warning("Tidak ada data pengamatan pada rentang tanggal tersebut.")
        return

    with c_info:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Blok 3 Jam", f"{len(filtered):,}".replace(",", "."))
        m2.metric("Rata-rata AQI", f"{filtered['aqius'].mean():.1f}")
        m3.metric("AQI Minimum", f"{int(filtered['aqius'].min())}")
        m4.metric("AQI Maksimum", f"{int(filtered['aqius'].max())}")

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        st.caption("Distribusi Kategori AQI-US pada Periode Terpilih")
        counts = filtered["kategori"].value_counts()
        cats = [c for c in CATEGORY_LABELS if c in counts.index]
        vals = [int(counts[c]) for c in cats]
        colors = [AQI_INFO[c]["color"] for c in cats]

        fig_cat = go.Figure(
            go.Bar(
                x=cats,
                y=vals,
                marker_color=colors,
                text=vals,
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Jumlah blok 3 jam: %{y}<extra></extra>",
            )
        )
        fig_cat.update_layout(
            height=330,
            margin=dict(l=12, r=12, t=20, b=16),
            plot_bgcolor="#ffffff",
            paper_bgcolor="#ffffff",
            font=dict(color="#0f172a"),
            xaxis=dict(title="", tickangle=-15),
            yaxis=dict(title="Jumlah Pengamatan", gridcolor="#e2e8f0", rangemode="tozero"),
        )
        st.plotly_chart(fig_cat, width="stretch")

    with c_right:
        st.caption("Pola Diurnal: Rata-rata AQI-US per Jam Lokal (WIB)")
        by_hour = filtered.groupby("jam")["aqius"].mean().round(1).reset_index()
        fig_hr = go.Figure(
            go.Bar(
                x=[f"{int(h):02d}:00" for h in by_hour["jam"]],
                y=by_hour["aqius"],
                marker_color="#0284c7",
                text=by_hour["aqius"],
                textposition="outside",
                hovertemplate="<b>Jam %{x} WIB</b><br>Rata-rata AQI: %{y:.1f}<extra></extra>",
            )
        )
        fig_hr.update_layout(
            height=330,
            margin=dict(l=12, r=12, t=20, b=16),
            plot_bgcolor="#ffffff",
            paper_bgcolor="#ffffff",
            font=dict(color="#0f172a"),
            xaxis=dict(title="Jam Lokal (WIB)"),
            yaxis=dict(title="Rata-rata AQI-US", gridcolor="#e2e8f0", rangemode="tozero"),
        )
        st.plotly_chart(fig_hr, width="stretch")

    st.subheader("📋 Statistik Deskriptif AQI & Variabel Cuaca")
    stat_cols = {
        "aqius": "AQI-US",
        "temperature_c": "Suhu (°C)",
        "humidity_pct": "Kelembapan (%)",
        "pressure_hpa": "Tekanan Udara (hPa)",
        "wind_speed_ms": "Kecepatan Angin (m/s)",
    }
    stats = (
        filtered[list(stat_cols)]
        .agg(["count", "min", "mean", "std", "max"])
        .T.rename(index=stat_cols, columns={"count": "N", "min": "Min", "mean": "Rata-rata", "std": "Std Dev", "max": "Maks"})
    )
    stats["N"] = stats["N"].astype(int)
    for col_name in ["Min", "Rata-rata", "Std Dev", "Maks"]:
        stats[col_name] = stats[col_name].round(2)
    st.dataframe(stats, width="stretch")


def render_panduan():
    st.subheader("🧭 Panduan Lengkap 6 Kategori Kualitas Udara (AQI-US)")
    all_cats = [c["label"] for c in CONFIG["aqi_categories"]]
    for row_start in range(0, len(all_cats), 3):
        cols = st.columns(3)
        for col, cat_name in zip(cols, all_cats[row_start : row_start + 3]):
            info = AQI_INFO[cat_name]
            with col:
                st.markdown(
                    f"""
                    <div class="guide-card" style="border-top: 4px solid {info['color']}; margin-bottom: 0.75rem;">
                        <div style="font-weight:700; color:{info['color']}; font-size:0.95rem;">{cat_name}</div>
                        <div style="font-size:0.8rem; color:#64748b; margin-bottom:0.4rem;">Indeks AQI: {info['range']}</div>
                        <div style="font-size:0.85rem; color:#334155;">{info['saran']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_metodologi():
    ds_meta = training_log["dataset"]
    split = training_log["split"]
    st.subheader("🔬 Metodologi Pipeline & Sumber Data")
    st.info(
        f"**Sumber Data:** {ds_meta['source']} · **Lokasi:** {ds_meta['location']} · "
        f"**Periode:** {series['waktu_wib'].min():%d %b %Y} – {series['waktu_wib'].max():%d %b %Y} (WIB)."
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            """
            #### 1. Pembersihan & Agregasi (`src/pipeline.py`)
            - **Pembersihan data mentah:** Menghapus kolom `pm25_conc` (100% kosong), kolom konstan, dan baris duplikat hasil scraping berulang.
            - **Pencegahan *leakage*:** Kolom `aqicn` dikecualikan sebagai fitur karena berkorelasi sangat tinggi (`r ≈ 0,99`) dengan `aqius`.
            - **Agregasi blok 3 jam:** Nilai AQI diperbarui tiap 3 jam per `timestamp_data`, variabel cuaca dirata-ratakan, dan arah angin dihitung dengan **rata-rata vektor** (`sin`/`cos` + `arctan2`).
            """
        )
    with c2:
        st.markdown(
            f"""
            #### 2. Fitur, Split Kronologis & Validasi (`src/train.py`, `src/predict.py`)
            - **Rekayasa fitur:** Penyandian siklikal jam & arah angin, serta fitur lag (`aqi_now`, `aqi_prev`, `aqi_roll_mean_4`) untuk memprediksi kategori pada `t + {PARAMS['horizon_steps']}` langkah (3 jam ke depan).
            - **Pembagian kronologis (tanpa acak):** Train `{split['train']['n']}` (`{int(PARAMS['split']['train']*100)}%`) · Validasi `{split['valid']['n']}` (`{int(PARAMS['split']['valid']*100)}%`) · Uji `{split['test']['n']}` (`{int(PARAMS['split']['test']*100)}%`).
            - **Tuning & Seed:** `TimeSeriesSplit` pada train, seleksi model terbaik pada validasi (`random_state={PARAMS['random_state']}`).
            """
        )

    st.divider()
    render_panduan()


def render_overview():
    lag_exp = training_log["experiments"]["dengan_lag_aqi"]
    sel_name = lag_exp["selected_model"]
    sel_m = lag_exp["test"][sel_name]
    pers_m = lag_exp["baselines"]["persistensi_test"]
    split = training_log["split"]
    ds_meta = training_log["dataset"]

    st.markdown(
        f"""
        <div class="pill-tag">● DASHBOARD ML · {ds_meta['location'].upper()}</div>
        <h1 class="hero-title" style="font-size:2.1rem; margin-bottom:0.5rem;">
            Prediksi Kategori Kualitas Udara (AQI-US) 3 Jam ke Depan
        </h1>
        <p class="hero-desc" style="margin-bottom:1.1rem;">
            Sumber data: {ds_meta['source']} · Periode pengamatan:
            <b>{series['waktu_wib'].min():%d %b %Y} – {series['waktu_wib'].max():%d %b %Y}</b> (WIB).
        </p>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Akurasi Uji (Test)",
        f"{sel_m['accuracy']:.2f}",
        f"{sel_m['accuracy'] - pers_m['accuracy']:+.2f} vs Persistensi ({pers_m['accuracy']:.2f})",
    )
    k2.metric(
        "Macro-F1 (Test)",
        f"{sel_m['macro_f1']:.2f}",
        f"{sel_m['macro_f1'] - pers_m['macro_f1']:+.2f} vs Persistensi ({pers_m['macro_f1']:.2f})",
    )
    k3.metric(
        "Balanced Accuracy",
        f"{sel_m['balanced_accuracy']:.2f}",
        f"{sel_m['balanced_accuracy'] - pers_m['balanced_accuracy']:+.2f} vs Persistensi ({pers_m['balanced_accuracy']:.2f})",
    )
    params_str = ", ".join(f"{k}={v}" for k, v in sel_m.get("best_params", {}).items())
    k4.metric(
        "Model Terpilih",
        f"{sel_name.upper()} + Lag AQI",
        params_str or "dengan_lag_aqi",
    )

    st.divider()

    c_ds, c_sp = st.columns([1.2, 1], gap="large")
    with c_ds:
        st.subheader("📦 Ringkasan Dataset & Pipeline")
        raw_n = dataset_counts["raw_n"]
        sup_n = dataset_counts["sup_n"] or (split["train"]["n"] + split["valid"]["n"] + split["test"]["n"])
        raw_txt = f"{raw_n:,}".replace(",", ".") if raw_n is not None else "—"
        ser_txt = f"{len(series):,}".replace(",", ".")
        sup_txt = f"{sup_n:,}".replace(",", ".")
        st.markdown(
            f"""
            <div class="stat-grid" style="grid-template-columns: repeat(3, 1fr); margin-bottom:0.8rem;">
                <div class="stat-box">
                    <div class="stat-val">{raw_txt}</div>
                    <div class="stat-lbl">Baris Mentah (1 Jam)</div>
                </div>
                <div class="stat-box">
                    <div class="stat-val">{ser_txt}</div>
                    <div class="stat-lbl">Blok 3 Jam</div>
                </div>
                <div class="stat-box">
                    <div class="stat-val">{sup_txt}</div>
                    <div class="stat-lbl">Dataset Supervised</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            f"Pembagian kronologis: **Train** {split['train']['n']} baris · "
            f"**Valid** {split['valid']['n']} baris · "
            f"**Test** {split['test']['n']} baris ({split['test']['start'][:10]} s.d. {split['test']['end'][:10]})."
        )

    with c_sp:
        st.subheader("🌤️ Kondisi Pengamatan Terakhir")
        st.markdown(
            f"""
            <div class="status-card" style="background:{last_info['bg']}; border-left-color:{last_info['color']}; color:#0f172a; margin-top:0.2rem;">
                <span class="badge" style="background:{last_info['color']};">AQI {int(last['aqius'])} · {last_cat}</span>
                <div style="font-size:0.9rem; margin-top:0.25rem;">
                    <b>Waktu:</b> {last['waktu_wib']:%d %b %Y, %H:%M} WIB<br>
                    <b>Cuaca:</b> {last['temperature_c']:.1f}°C · Kelembapan {last['humidity_pct']:.0f}% · Angin {last['wind_speed_ms']:.1f} m/s
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Simulasi Prediksi →", type="primary", width="stretch", key="ov_pred"):
                st.session_state.nav_page = "Simulasi Prediksi"
                st.rerun()
        with b2:
            if st.button("Lihat Evaluasi Model", width="stretch", key="ov_eval"):
                st.session_state.nav_page = "Evaluasi Model"
                st.rerun()

    st.subheader("📈 Tren Historis AQI-US (Blok 3 Jam)")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=series["waktu_wib"],
            y=series["aqius"],
            mode="lines",
            name="AQI-US",
            line=dict(color="#0f294a", width=2),
            customdata=series["kategori"],
            hovertemplate="<b>%{x|%d %b %Y %H:%M} WIB</b><br>AQI-US: %{y}<br>Kategori: %{customdata}<extra></extra>",
        )
    )
    thresholds = [
        (50, "#16a34a", "Batas Baik (50)"),
        (100, "#ca8a04", "Batas Sedang (100)"),
        (150, "#ea580c", "Batas Kelompok Sensitif (150)"),
    ]
    for y_val, color, label in thresholds:
        fig.add_hline(
            y=y_val,
            line_dash="dash",
            line_color=color,
            line_width=1.3,
            annotation_text=label,
            annotation_position="top left",
            annotation_font_color=color,
            annotation_font_size=11,
        )
    fig.update_layout(
        height=380,
        margin=dict(l=16, r=16, t=24, b=16),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(color="#0f172a"),
        xaxis=dict(title="Waktu (WIB)", gridcolor="#e2e8f0", showgrid=True),
        yaxis=dict(title="Indeks AQI-US", gridcolor="#e2e8f0", showgrid=True, rangemode="tozero"),
        hovermode="x unified",
    )
    st.plotly_chart(fig, width="stretch")


def render_evaluasi():
    lag_exp = training_log["experiments"]["dengan_lag_aqi"]
    wo_exp = training_log["experiments"]["hanya_cuaca_waktu"]
    split = training_log["split"]
    sel_name = lag_exp["selected_model"]
    pers_m = lag_exp["baselines"]["persistensi_test"]
    maj_m = lag_exp["baselines"]["mayoritas_test"]

    st.subheader("📈 Evaluasi Model & Perbandingan Skenario")
    st.caption(
        f"Evaluasi pada data uji kronologis (**{split['test']['n']} titik**, "
        f"{split['test']['start'][:10]} s.d. {split['test']['end'][:10]}) "
        f"setelah pemilihan model pada set validasi ({split['valid']['n']} titik)."
    )

    rows = [
        {
            "Model": "Baseline Persistensi",
            "Skenario": "baseline",
            "Akurasi": pers_m["accuracy"],
            "Balanced Acc.": pers_m["balanced_accuracy"],
            "Macro-F1": pers_m["macro_f1"],
            "Valid Macro-F1": lag_exp["baselines"]["persistensi_valid"]["macro_f1"],
        },
        {
            "Model": "Baseline Mayoritas",
            "Skenario": "baseline",
            "Akurasi": maj_m["accuracy"],
            "Balanced Acc.": maj_m["balanced_accuracy"],
            "Macro-F1": maj_m["macro_f1"],
            "Valid Macro-F1": lag_exp["baselines"]["mayoritas_valid"]["macro_f1"],
        },
    ]
    for name, m in lag_exp["test"].items():
        tag = f"{name} ★" if name == sel_name else name
        rows.append(
            {
                "Model": tag,
                "Skenario": "dengan_lag_aqi",
                "Akurasi": m["accuracy"],
                "Balanced Acc.": m["balanced_accuracy"],
                "Macro-F1": m["macro_f1"],
                "Valid Macro-F1": m["valid_macro_f1"],
            }
        )

    df_lag = pd.DataFrame(rows).sort_values(by=["Macro-F1", "Akurasi"], ascending=False).reset_index(drop=True)

    wo_rows = [
        {
            "Model": f"{name} ★" if name == wo_exp["selected_model"] else name,
            "Skenario": "hanya_cuaca_waktu",
            "Akurasi": m["accuracy"],
            "Balanced Acc.": m["balanced_accuracy"],
            "Macro-F1": m["macro_f1"],
            "Valid Macro-F1": m["valid_macro_f1"],
        }
        for name, m in wo_exp["test"].items()
    ]
    df_wo = pd.DataFrame(wo_rows).sort_values(by=["Macro-F1", "Akurasi"], ascending=False).reset_index(drop=True)
    best_wo = wo_exp["test"][wo_exp["selected_model"]]

    # Grouped bar chart perbandingan metrik utama
    chart_df = pd.concat(
        [
            df_lag,
            pd.DataFrame(
                [
                    {
                        "Model": f"Terbaik Cuaca+Jam ({wo_exp['selected_model']})",
                        "Skenario": "hanya_cuaca_waktu",
                        "Akurasi": best_wo["accuracy"],
                        "Balanced Acc.": best_wo["balanced_accuracy"],
                        "Macro-F1": best_wo["macro_f1"],
                        "Valid Macro-F1": best_wo["valid_macro_f1"],
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    fig_cmp = go.Figure()
    for metric_col, color in [("Akurasi", "#0f294a"), ("Balanced Acc.", "#0284c7"), ("Macro-F1", "#16a34a")]:
        fig_cmp.add_trace(
            go.Bar(
                name=metric_col,
                x=chart_df["Model"],
                y=chart_df[metric_col],
                marker_color=color,
                text=chart_df[metric_col].map(lambda v: f"{v:.2f}"),
                textposition="outside",
                hovertemplate=f"<b>%{{x}}</b><br>{metric_col}: %{{y:.4f}}<extra></extra>",
            )
        )
    fig_cmp.update_layout(
        barmode="group",
        height=380,
        margin=dict(l=16, r=16, t=28, b=16),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(color="#0f172a"),
        yaxis=dict(title="Skor (0 – 1)", range=[0, 1.05], gridcolor="#e2e8f0"),
        xaxis=dict(title="", tickangle=-20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_cmp, width="stretch")

    tab_lag, tab_wo = st.tabs(["📊 Skenario `dengan_lag_aqi` + Baseline", "🌦️ Skenario `hanya_cuaca_waktu` (Pembanding)"])
    with tab_lag:
        st.dataframe(
            df_lag.style.format({"Akurasi": "{:.4f}", "Balanced Acc.": "{:.4f}", "Macro-F1": "{:.4f}", "Valid Macro-F1": "{:.4f}"}),
            width="stretch",
            hide_index=True,
        )
    with tab_wo:
        wo_acc_min = df_wo["Akurasi"].min()
        wo_acc_max = df_wo["Akurasi"].max()
        wo_f1_min = df_wo["Macro-F1"].min()
        wo_f1_max = df_wo["Macro-F1"].max()
        st.caption(
            f"Tanpa fitur lag AQI, akurasi 9 model berada pada rentang **{wo_acc_min:.2f}–{wo_acc_max:.2f}** "
            f"(Macro-F1 **{wo_f1_min:.2f}–{wo_f1_max:.2f}**), menunjukkan sinyal riwayat AQI sebelumnya sangat menentukan."
        )
        st.dataframe(
            df_wo.style.format({"Akurasi": "{:.4f}", "Balanced Acc.": "{:.4f}", "Macro-F1": "{:.4f}", "Valid Macro-F1": "{:.4f}"}),
            width="stretch",
            hide_index=True,
        )

    st.divider()
    c_cm, c_note = st.columns([1.15, 1], gap="large")
    with c_cm:
        st.subheader("🧩 Confusion Matrix (Data Uji)")
        model_opts = list(lag_exp["test"].keys())
        chosen = st.selectbox(
            "Pilih model (`dengan_lag_aqi`):",
            model_opts,
            index=model_opts.index(sel_name),
            format_func=lambda m: f"{m} (Model Terpilih)" if m == sel_name else m,
        )
        m_data = lag_exp["test"][chosen]
        cm = m_data["confusion_matrix"]
        labels = m_data["labels"]

        fig_cm = go.Figure(
            go.Heatmap(
                z=cm,
                x=labels,
                y=labels,
                colorscale="Blues",
                text=cm,
                texttemplate="%{text}",
                textfont=dict(size=14),
                hovertemplate="Aktual: <b>%{y}</b><br>Prediksi: <b>%{x}</b><br>Jumlah: %{z}<extra></extra>",
            )
        )
        fig_cm.update_layout(
            height=360,
            margin=dict(l=16, r=16, t=24, b=16),
            plot_bgcolor="#ffffff",
            paper_bgcolor="#ffffff",
            font=dict(color="#0f172a"),
            xaxis=dict(title="Prediksi", side="bottom"),
            yaxis=dict(title="Aktual", autorange="reversed"),
        )
        st.plotly_chart(fig_cm, width="stretch")

    with c_note:
        st.subheader("⚠️ Catatan Kritis & Distribution Shift")
        sel_cm = lag_exp["test"][sel_name]["confusion_matrix"]
        sedang_tp = sel_cm[1][1]
        sedang_total = sum(sel_cm[1])
        sedang_recall = (sedang_tp / sedang_total * 100) if sedang_total else 0.0

        tr_counts = split["train"]["target_counts"]
        va_counts = split["valid"]["target_counts"]
        te_counts = split["test"]["target_counts"]

        st.warning(
            f"**Pergeseran Distribusi Antar-Periode (*Distribution Shift*):**\n"
            f"- **Train ({split['train']['n']} titik, {split['train']['start'][:10]} s.d. {split['train']['end'][:10]}):** "
            f"{', '.join(f'{k}: {v}' for k, v in tr_counts.items())}.\n"
            f"- **Valid ({split['valid']['n']} titik) & Test ({split['test']['n']} titik):** "
            f"hanya muncul {', '.join(f'{k}: {v}' for k, v in te_counts.items())} pada data uji "
            f"(Valid: {', '.join(f'{k}: {v}' for k, v in va_counts.items())}).\n"
            f"- Akibatnya, kelas `Tidak Sehat` dan `Tidak Sehat bagi Kelompok Sensitif` tidak teruji pada periode uji November."
        )
        st.info(
            f"**Limitasi Recall Kelas `Sedang` ({sel_name.upper()}):** "
            f"Pada data uji, model memprediksi benar **{sedang_tp} dari {sedang_total}** titik `Sedang` "
            f"(recall **{sedang_recall:.1f}%**), sementara sisanya terklasifikasi sebagai `Baik`."
        )


# ----------------------------------------------------------------------------- PAGES
if page == "Overview":
    render_overview()

elif page == "Metodologi":
    render_metodologi()

elif page == "Eksplorasi Data":
    render_eda()

elif page == "Evaluasi Model":
    render_evaluasi()

elif page == "Simulasi Prediksi":
    render_prediksi()

st.markdown("---")
st.caption(
    f"Sumber data: {training_log['dataset']['source']} ({training_log['dataset']['version']}). "
    "Prakiraan ini bersifat informatif/akademik berbasis data historis dan bukan alat peringatan kesehatan resmi; "
    "untuk keputusan medis atau kondisi darurat, rujuk informasi resmi BMKG / KLHK."
)
