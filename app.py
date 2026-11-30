from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from features import DAYS, build_feature_frame

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = BASE_DIR / "artifacts" / "app_artifacts.json"
MODEL_PATH = BASE_DIR / "models" / "model_final_hybrid.joblib"

st.set_page_config(
    page_title="Flight Delay Predictor — Kelompok 4",
    page_icon="✈️",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_artifacts(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner="Memuat model ...")
def load_model(path: str):
    artifact = joblib.load(path)
    return artifact["model"]


artifacts = load_artifacts(str(ARTIFACT_PATH))
model = load_model(str(MODEL_PATH))

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
      .risk-card {
        border-radius: 14px; padding: 18px 20px; margin-bottom: 8px;
        background: #FFFFFF; border: 1px solid #E6E1D8;
        box-shadow: 0 2px 10px rgba(38,70,83,.06);
      }
      .risk-card h3 {margin: 0 0 4px 0; font-size: 1.35rem;}
      .risk-card p {margin: 0; color: #5C6B73; font-size: .95rem;}
      .small-note {color: #6B7A80; font-size: .88rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("✈️ Flight Delay Predictor")
st.caption(
    "Prediksi probabilitas keterlambatan tiba (arr_delay ≥ 15 menit) "
    "untuk penerbangan domestik AS 2024 — Kelompok 4, IS389-A."
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Input penerbangan")

    date_min = date.fromisoformat(artifacts["date_min"])
    date_max = date.fromisoformat(artifacts["date_max"])
    default_date = date(2024, 7, 12)

    if "tanggal" not in st.session_state:
        st.session_state["tanggal"] = default_date
    if "hari" not in st.session_state:
        st.session_state["hari"] = DAYS[st.session_state["tanggal"].weekday()]

    def sync_hari() -> None:
        st.session_state["hari"] = DAYS[st.session_state["tanggal"].weekday()]

    tanggal = st.date_input(
        "Tanggal penerbangan",
        min_value=date_min,
        max_value=date_max,
        key="tanggal",
        on_change=sync_hari,
        help="Model dilatih pada data 2024, jadi tanggal dibatasi ke 2024.",
    )

    hari = st.selectbox(
        "Hari penerbangan",
        DAYS,
        key="hari",
        help="Otomatis mengikuti tanggal, tetapi bisa diubah untuk skenario.",
    )
    hari_dari_tanggal = DAYS[tanggal.weekday()]
    if hari != hari_dari_tanggal:
        st.caption(
            f"⚠️ Tanggal {tanggal:%d-%m-%Y} adalah hari {hari_dari_tanggal}; "
            f"skenario memakai hari {hari}."
        )

    jam = st.slider("Jam keberangkatan (jadwal)", 0, 23, 17)
    menit = st.select_slider("Menit", options=[0, 15, 30, 45], value=0)

    carrier_codes = artifacts["carriers"]

    def carrier_label(code: str) -> str:
        name = artifacts["carrier_names"].get(code, "")
        return f"{code} — {name}" if name else code

    default_carrier = "AA" if "AA" in carrier_codes else carrier_codes[0]
    carrier = st.selectbox(
        "Maskapai",
        carrier_codes,
        index=carrier_codes.index(default_carrier),
        format_func=carrier_label,
    )

    origins = artifacts["origins"]

    def airport_label(code: str) -> str:
        city = artifacts["origin_city"].get(code) or artifacts["dest_city"].get(code) or ""
        return f"{code} — {city}" if city and city != "nan" else code

    default_origin = "JFK" if "JFK" in origins else origins[0]
    origin = st.selectbox(
        "Bandara asal",
        origins,
        index=origins.index(default_origin),
        format_func=airport_label,
    )

    dest_options = artifacts["destinations_by_origin"].get(origin) or sorted(
        artifacts["dest_city"].keys()
    )
    default_dest = "LAX" if "LAX" in dest_options else dest_options[0]
    dest = st.selectbox(
        "Bandara tujuan",
        dest_options,
        index=dest_options.index(default_dest),
        format_func=airport_label,
        key=f"dest_{origin}",
    )

    route = f"{origin}_{dest}"
    stats = artifacts["route_stats"].get(route)
    global_medians = artifacts["global_medians"]
    default_distance = stats["distance"] if stats else global_medians["distance"]
    default_elapsed = stats["elapsed"] if stats else global_medians["elapsed"]

    distance = st.number_input(
        "Jarak (mil)",
        min_value=1.0,
        max_value=10000.0,
        value=float(default_distance),
        step=10.0,
    )
    elapsed = st.number_input(
        "Durasi terjadwal (menit)",
        min_value=10.0,
        max_value=1000.0,
        value=float(default_elapsed),
        step=5.0,
    )
    if stats is None:
        st.caption("Rute ini tidak ada di data historis; dipakai median global.")

    threshold = st.slider(
        "Ambang batas risiko",
        min_value=0.05,
        max_value=0.95,
        value=float(min(max(artifacts["threshold_f1"], 0.05), 0.95)),
        step=0.01,
        help="Default berasal dari threshold F1-optimal model final.",
    )

    st.divider()
    st.markdown("**Model final**")
    st.write(artifacts["model_name"])
    st.caption(f"ROC AUC uji: {artifacts['metrics'].get('Test ROC AUC', float('nan')):.3f}")
    st.caption("Label: arr_delay ≥ 15 menit")

# ---------------------------------------------------------------- prediction
day_of_week = DAYS.index(hari) + 1
week_of_year = tanggal.isocalendar().week

X = build_feature_frame(
    carrier=carrier,
    origin=origin,
    dest=dest,
    month=tanggal.month,
    day_of_month=tanggal.day,
    day_of_week=day_of_week,
    week_of_year=week_of_year,
    hour=jam,
    minute=menit,
    distance=distance,
    elapsed=elapsed,
    artifacts=artifacts,
)
prob = float(model.predict_proba(X)[0, 1])

if prob >= threshold:
    status = "Berisiko terlambat"
    color = "#E76F51"
    desc = f"Probabilitas {prob:.1%} berada di atas ambang {threshold:.1%}."
else:
    status = "Cenderung tepat waktu"
    color = "#2A9D8F"
    desc = f"Probabilitas {prob:.1%} berada di bawah ambang {threshold:.1%}."

left, right = st.columns([1.05, 1.6], gap="large")

with left:
    st.markdown(
        f"""
        <div class="risk-card" style="border-left:6px solid {color};">
          <h3 style="color:{color};">{status}</h3>
          <p>{desc}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.metric("Probabilitas terlambat", f"{prob:.1%}")
    st.progress(min(max(prob, 0.0), 1.0))
    st.caption(
        f"{carrier_label(carrier)} · {origin} → {dest} · "
        f"{hari}, {tanggal:%d-%m-%Y} · {jam:02d}:{menit:02d}"
    )
    if stats:
        st.caption(
            f"Historis rute ini: {stats['delay_rate']:.1%} terlambat "
            f"dari {stats['n']:,} penerbangan."
        )

    st.info(
        "Dataset BTS 2024 tidak memiliki kolom terminal/gate. "
        "Lokasi yang dipakai model hanya bandara asal dan tujuan."
    )

with right:
    st.subheader("10 fitur paling berpengaruh")
    imp_df = pd.DataFrame(artifacts["top_features"])
    chart = (
        alt.Chart(imp_df)
        .mark_bar(color="#E76F51", cornerRadiusEnd=4)
        .encode(
            x=alt.X("importance:Q", title="Importance"),
            y=alt.Y("label:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("label:N", title="Fitur"),
                alt.Tooltip("importance:Q", title="Importance", format=".4f"),
            ],
        )
        .properties(height=330)
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        "Importance global dari Random Forest di dalam model stacking. "
        "Ini bukan kontribusi per penerbangan."
    )

with st.expander("Detail input dan fitur model"):
    detail = pd.DataFrame(
        {
            "Fitur": [
                "Maskapai", "Bandara asal", "Bandara tujuan", "Bulan",
                "Hari ke-", "Minggu ke-", "Jam", "Jarak (mil)",
                "Durasi (menit)", "Akhir pekan",
            ],
            "Nilai": [
                carrier_label(carrier), airport_label(origin), airport_label(dest),
                tanggal.strftime("%B"), str(day_of_week), str(week_of_year),
                f"{jam:02d}:{menit:02d}", f"{distance:,.0f}", f"{elapsed:,.0f}",
                "Ya" if day_of_week in (6, 7) else "Tidak",
            ],
        }
    )
    st.dataframe(detail, hide_index=True, width="stretch")
    st.dataframe(
        imp_df.rename(columns={"label": "Fitur", "importance": "Importance"}),
        hide_index=True,
        width="stretch",
    )

with st.expander("Tentang model dan keterbatasan"):
    metrics = artifacts["metrics"]

    def fmt(key: str, percent: bool = False) -> str:
        value = metrics.get(key)
        if value is None:
            return "—"
        return f"{value:.1%}" if percent else f"{value:.3f}"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC AUC", fmt("Test ROC AUC"))
    c2.metric("F1", fmt("Test F1"))
    c3.metric("Accuracy (thr F1)", fmt("Accuracy (thr F1)", percent=True))
    c4.metric("Recall", fmt("Recall", percent=True))

    st.markdown(
        f"""
- Model: **{artifacts['model_name']}** (HistGradientBoosting + Random Forest + Decision Tree).
- Data: sampel 2% BTS 2024, {artifacts['n_rows']:,} penerbangan bersih.
- Label: keterlambatan tiba ≥ 15 menit; laju keterlambatan {artifacts['delay_rate']:.1%}.
- Fitur hanya informasi **sebelum berangkat** (tanpa cuaca, tanpa `dep_delay`).
- Threshold default {artifacts['threshold_f1']:.3f} dipilih dari F1-optimal.
- Keterbatasan: tidak ada terminal/gate, tidak ada cuaca, dan model dilatih pada 2024.
- Prediksi ini alat bantu, bukan jaminan operasional.
"""
    )

st.divider()
st.caption(
    "Kelompok 4 — Gerry Evans Makabonga, Bulan Eka Pratiwi, "
    "Justin Lee Reinhart, Lucky Chandra · IS389-A Data Analysis."
)
