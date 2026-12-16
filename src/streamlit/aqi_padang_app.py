"""Dashboard Analisis & Demo ML: Pemantauan dan Prediksi Kualitas Udara Lubukbergalung, Padang.

Jalankan dari root repo:  streamlit run src/streamlit/aqi_padang_app.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.pipeline import CONFIG, aqi_to_category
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
    [data-testid="stHeader"] { background: transparent; height: 0; }
    .block-container { max-width: 1180px; padding-top: 1.1rem; padding-bottom: 3rem; }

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


series = load_series()
training_log = load_training_log()
last = series.iloc[-1]
last_cat = last["kategori"]
last_info = AQI_INFO.get(last_cat, AQI_INFO["Sedang"])

# ----------------------------------------------------------------------------- TOP NAVBAR
if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Overview"

c_brand, c_sp, c_n1, c_n2, c_n3, c_n4, c_cta = st.columns([2.4, 0.4, 0.95, 1.2, 1.2, 1.0, 1.35])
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
    if st.button("Overview", key="nb_overview", use_container_width=True):
        st.session_state.nav_page = "Overview"
        st.rerun()
with c_n2:
    if st.button("Eksplorasi Data", key="nb_eda", use_container_width=True):
        st.session_state.nav_page = "Eksplorasi Data"
        st.rerun()
with c_n3:
    if st.button("Evaluasi Model", key="nb_eval", use_container_width=True):
        st.session_state.nav_page = "Evaluasi Model"
        st.rerun()
with c_n4:
    if st.button("Metodologi", key="nb_metodologi", use_container_width=True):
        st.session_state.nav_page = "Metodologi"
        st.rerun()
with c_cta:
    if st.button("Simulasi Prediksi →", key="nb_prediksi", type="primary", use_container_width=True):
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
            submitted = st.form_submit_button("Lihat Prakiraan 3 Jam ke Depan", type="primary", use_container_width=True)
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
            conf = max(out["probability"].values()) * 100

            st.markdown(
                f"""
                <div class="status-card" style="background:{pred_info['bg']}; border-left-color:{pred_info['color']}; color:#0f172a;">
                    <span class="badge" style="background:{pred_info['color']};">Prakiraan 3 Jam ke Depan: {pred_cat}</span>
                    <div style="font-size:0.95rem; margin-top:0.3rem;">
                        <b>Rekomendasi:</b> {pred_info['saran']}<br>
                        <span style="color:#475569; font-size:0.85rem;">Tingkat keyakinan sistem: {conf:.0f}%</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_tren():
    st.subheader("📊 Tren Kualitas Udara & Pola Harian")
    c_left, c_right = st.columns([3, 2])
    with c_left:
        st.caption("Riwayat indeks kualitas udara (AQI) di Lubukbergalung")
        st.line_chart(series.set_index("waktu_wib")["aqius"], height=280)
    with c_right:
        st.caption("Rata-rata AQI berdasarkan jam (WIB) — semakin rendah semakin bersih")
        by_hour = series.groupby("jam")["aqius"].mean().round(1)
        st.bar_chart(by_hour.rename("Rata-rata AQI"), height=280)


def render_panduan():
    st.subheader("🧭 Panduan Kategori Kualitas Udara (AQI-US)")
    g1, g2, g3, g4 = st.columns(4)
    for col, cat_name in zip([g1, g2, g3, g4], ["Baik", "Sedang", "Tidak Sehat bagi Kelompok Sensitif", "Tidak Sehat"]):
        info = AQI_INFO[cat_name]
        with col:
            st.markdown(
                f"""
                <div class="guide-card" style="border-top: 4px solid {info['color']};">
                    <div style="font-weight:700; color:{info['color']}; font-size:0.95rem;">{cat_name}</div>
                    <div style="font-size:0.8rem; color:#64748b; margin-bottom:0.4rem;">Indeks AQI: {info['range']}</div>
                    <div style="font-size:0.85rem; color:#334155;">{info['saran']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ----------------------------------------------------------------------------- PAGES
if page == "Overview":
    hero_l, hero_r = st.columns([1.25, 1], gap="large")
    with hero_l:
        st.markdown(
            f"""
            <div class="pill-tag">● STANDAR AQI-US · LUBUKBERGALUNG, PADANG</div>
            <h1 class="hero-title">Sistem Pemantauan dan Prediksi Kualitas Udara Berbasis AI</h1>
            <p class="hero-desc">
                Platform informasi kualitas udara untuk masyarakat Lubukbergalung, Padang, Sumatera Barat.
                Pantau kondisi udara terkini dan cek proyeksi risiko kesehatan <b>3 jam ke depan</b>.
            </p>
            <div class="stat-grid">
                <div class="stat-box">
                    <div class="stat-val">{int(last['aqius'])}</div>
                    <div class="stat-lbl">AQI Terakhir</div>
                </div>
                <div class="stat-box">
                    <div class="stat-val">{last['temperature_c']:.0f}°C</div>
                    <div class="stat-lbl">Suhu Udara</div>
                </div>
                <div class="stat-box">
                    <div class="stat-val">{last['humidity_pct']:.0f}%</div>
                    <div class="stat-lbl">Kelembapan</div>
                </div>
                <div class="stat-box">
                    <div class="stat-val" style="color:{last_info['color']}; font-size:1.1rem; padding-top:0.2rem;">{last_cat.split()[0]}</div>
                    <div class="stat-lbl">Status Udara</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        b1, b2, _ = st.columns([1.2, 1.1, 0.7])
        with b1:
            if st.button("Simulasi Prediksi →", type="primary", use_container_width=True):
                st.session_state.nav_page = "Simulasi Prediksi"
                st.rerun()
        with b2:
            if st.button("Eksplorasi Data", use_container_width=True):
                st.session_state.nav_page = "Eksplorasi Data"
                st.rerun()

    with hero_r:
        st.markdown(
            f"""
            <div class="station-card">
                <div class="station-pill">PUSAT DATA ATMOSFERIK</div>
                <div class="station-title">Stasiun Pemantauan Kualitas Udara Lubukbergalung</div>
                <div class="station-sub">
                    Koordinat: -0.9471° LS, 100.4172° BT · Pembaruan terakhir: {last['waktu_wib']:%d %b %Y, %H:%M} WIB.<br>
                    Status saat ini: <b>{last_cat}</b> — {last_info['saran']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    render_panduan()

elif page == "Metodologi":
    st.subheader("ℹ️ Metodologi & Sumber Data")
    st.write(
        "Layanan ini membantu warga di wilayah **Lubukbergalung, Padang, Sumatera Barat** "
        "untuk memahami kondisi kualitas udara (AQI-US) dan mengantisipasi perubahan kualitas udara "
        "dalam **3 jam ke depan** sebelum beraktivitas di luar ruangan."
    )
    st.info(
        f"Data historis yang digunakan mencakup pengamatan kualitas udara dan cuaca pada periode "
        f"**{series['waktu_wib'].min():%d %b %Y} – {series['waktu_wib'].max():%d %b %Y}**."
    )
    render_panduan()

elif page == "Eksplorasi Data":
    render_tren()

elif page == "Evaluasi Model":
    st.subheader("📈 Evaluasi Model")
    lag_exp = training_log["experiments"]["dengan_lag_aqi"]
    st.info(
        f"Model terpilih: **{lag_exp['selected_model']}** (`dengan_lag_aqi`) — "
        f"detail perbandingan lengkap, *confusion matrix*, dan analisis *distribution shift* akan dilengkapi pada Fase 4."
    )

elif page == "Simulasi Prediksi":
    render_prediksi()

st.markdown("---")
st.caption(
    "Catatan: Prakiraan ini merupakan estimasi berbasis data historis kualitas udara dan cuaca setempat, "
    "bukan alat peringatan kesehatan resmi. Untuk keputusan medis atau kondisi darurat, rujuk informasi resmi BMKG / KLHK."
)
