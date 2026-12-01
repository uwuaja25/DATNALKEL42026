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


# ------------------------------------------------------------------ helpers
def carrier_label(code: str) -> str:
    name = artifacts["carrier_names"].get(code, "")
    return f"{code} — {name}" if name else code


def airport_city(code: str) -> str:
    city = artifacts["origin_city"].get(code) or artifacts["dest_city"].get(code) or ""
    return city if city and city != "nan" else ""


def airport_label(code: str) -> str:
    city = airport_city(code)
    return f"{code} — {city}" if city else code


def duration_label(minutes: float) -> str:
    total = int(round(minutes))
    jam, menit = divmod(total, 60)
    if jam and menit:
        return f"{jam}j {menit}m"
    if jam:
        return f"{jam}j"
    return f"{menit}m"


def fmt_metric(key: str, percent: bool = False) -> str:
    value = artifacts["metrics"].get(key)
    if value is None:
        return "—"
    return f"{value:.1%}" if percent else f"{value:.3f}"


def risk_info(prob: float, threshold: float) -> dict:
    if prob >= threshold:
        return {
            "status": "Berisiko terlambat",
            "icon": "⚠️",
            "color": "#E76F51",
            "bg": "#FDEDE8",
            "desc": f"Probabilitas {prob:.1%} berada di atas ambang {threshold:.1%}.",
        }
    if prob >= threshold * 0.8:
        return {
            "status": "Perlu dipantau",
            "icon": "◐",
            "color": "#C77C29",
            "bg": "#FDF3E6",
            "desc": f"Probabilitas {prob:.1%} mendekati ambang {threshold:.1%}.",
        }
    return {
        "status": "Cenderung tepat waktu",
        "icon": "✅",
        "color": "#2A9D8F",
        "bg": "#E8F5F1",
        "desc": f"Probabilitas {prob:.1%} berada di bawah ambang {threshold:.1%}.",
    }


def gauge_card(prob: float, threshold: float, info: dict) -> str:
    pct = min(max(prob * 100, 0.0), 100.0)
    return f"""
    <div class="dash-card result-card">
      <div class="section-label">Hasil prediksi</div>
      <div class="gauge" style="--p:{pct:.2f}; --gcolor:{info['color']};">
        <div class="gauge-inner">
          <div class="gauge-value">{prob:.1%}</div>
          <div class="gauge-label">probabilitas</div>
        </div>
      </div>
      <div class="status-badge" style="background:{info['bg']}; color:{info['color']};">
        {info['icon']} {info['status']}
      </div>
      <div class="result-desc">{info['desc']}</div>
      <div class="threshold-line">Ambang risiko <b>{threshold:.1%}</b></div>
    </div>
    """


def route_card(
    origin: str,
    dest: str,
    carrier: str,
    tanggal: date,
    hari: str,
    jam: int,
    menit: int,
    distance: float,
    elapsed: float,
    stats: dict | None,
) -> str:
    city_a = airport_city(origin)
    city_b = airport_city(dest)
    route_note = (
        f"{stats['n']:,} penerbangan historis"
        if stats
        else "Belum ada historis untuk rute ini"
    )
    route_hist = f"{stats['delay_rate']:.1%}" if stats else "—"
    return f"""
    <div class="dash-card route-card">
      <div class="route-top">
        <div class="route-end">
          <div class="route-code">{origin}</div>
          <div class="route-city">{city_a}</div>
        </div>
        <div class="route-line"><span>✈</span></div>
        <div class="route-end right">
          <div class="route-code">{dest}</div>
          <div class="route-city">{city_b}</div>
        </div>
      </div>
      <div class="route-bottom">
        <div class="route-fact"><b>{distance:,.0f}</b><span>mil</span></div>
        <div class="route-fact"><b>{duration_label(elapsed)}</b><span>durasi</span></div>
        <div class="route-fact"><b>{route_hist}</b><span>historis rute</span></div>
        <div class="route-fact wide">
          <b>{carrier_label(carrier)}</b>
          <span>{hari}, {tanggal:%d %b %Y} · {jam:02d}:{menit:02d}</span>
        </div>
      </div>
      <div class="route-note">{route_note}</div>
    </div>
    """


def comparison_card(prob: float, global_rate: float, route_rate: float | None) -> str:
    rows = [("Model ini", prob, "#E76F51")]
    rows.append(("Rata-rata dataset", global_rate, "#9AA9B1"))
    if route_rate is not None:
        rows.append(("Historis rute ini", route_rate, "#2A9D8F"))

    bars = []
    for label, value, color in rows:
        width = min(max(value * 100, 0.0), 100.0)
        bars.append(
            f'<div class="cmp-row">'
            f'<div class="cmp-top"><span>{label}</span><b>{value:.1%}</b></div>'
            f'<div class="cmp-track"><div class="cmp-fill" '
            f'style="width:{width:.1f}%; background:{color};"></div></div>'
            f'</div>'
        )
    diff = (prob - global_rate) * 100
    diff_text = f"{diff:+.1f} poin persen vs rata-rata dataset"
    return (
        '<div class="dash-card compare-card">'
        '<div class="section-label">Konteks prediksi</div>'
        '<div class="compare-title">Seberapa tinggi risiko penerbangan ini?</div>'
        + "".join(bars)
        + f'<div class="compare-note">{diff_text}. '
        'Model memakai jam, maskapai, rute, dan musim.</div>'
        '</div>'
    )


def empty_route_card(origin: str | None, dest: str | None) -> str:
    code_a = origin or "---"
    code_b = dest or "---"
    city_a = airport_city(origin) if origin else "Pilih bandara asal"
    city_b = airport_city(dest) if dest else "Pilih bandara tujuan"
    return (
        '<div class="dash-card route-card">'
        '<div class="route-top">'
        f'<div class="route-end"><div class="route-code">{code_a}</div>'
        f'<div class="route-city">{city_a}</div></div>'
        '<div class="route-line"><span>✈</span></div>'
        f'<div class="route-end right"><div class="route-code">{code_b}</div>'
        f'<div class="route-city">{city_b}</div></div>'
        '</div>'
        '<div class="route-note">Detail rute, jarak, dan historis akan muncul '
        'setelah rute dipilih.</div>'
        '</div>'
    )


def empty_state_card(done: dict[str, bool], message: str) -> str:
    checks = "".join(
        f'<span class="check{" done" if ok else ""}">'
        f'{"✓" if ok else "○"} {label}</span>'
        for label, ok in done.items()
    )
    return (
        '<div class="dash-card empty-card">'
        '<div class="empty-icon">🧭</div>'
        '<h3>Belum ada prediksi</h3>'
        f'<p>{message}</p>'
        f'<div class="checklist">{checks}</div>'
        '<div class="mobile-hint">Di HP, buka panel input lewat tombol '
        '<b>»</b> di kiri atas.</div>'
        '</div>'
    )


def metric_grid() -> str:
    items = [
        ("ROC AUC", fmt_metric("Test ROC AUC"), "kemampuan diskriminasi"),
        ("F1", fmt_metric("Test F1"), "kelas terlambat"),
        ("Accuracy", fmt_metric("Accuracy (thr F1)", percent=True), "pada threshold F1"),
        ("Recall", fmt_metric("Recall", percent=True), "terlambat tertangkap"),
        ("Data", f"{artifacts['n_rows']:,}", "penerbangan bersih"),
        ("Delay rate", f"{artifacts['delay_rate']:.1%}", "basis data"),
    ]
    cards = "".join(
        f"""
        <div class="metric-card">
          <div class="m-label">{label}</div>
          <div class="m-value">{value}</div>
          <div class="m-sub">{sub}</div>
        </div>
        """
        for label, value, sub in items
    )
    return f'<div class="metric-grid">{cards}</div>'


# ------------------------------------------------------------------ styles
st.markdown(
    """
    <style>
      :root {
        --ink: #0B1F33;
        --ink-2: #17384D;
        --teal: #0F4C5C;
        --mint: #2A9D8F;
        --coral: #E76F51;
        --amber: #F4A261;
        --sand: #F7F4EE;
        --line: #E7E1D6;
        --muted: #6B7A80;
      }
      html, body, [class*="css"] {
        font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
      }
      .stApp {
        background:
          radial-gradient(1000px 500px at 85% -10%, rgba(42,157,143,.10), transparent 60%),
          linear-gradient(180deg, #FBF9F4 0%, #F7F4EE 45%, #F5F1E9 100%);
      }
      header[data-testid="stHeader"] {
        background: rgba(247,244,238,.82);
        backdrop-filter: blur(10px);
      }
      #MainMenu, footer {visibility: hidden;}
      [data-testid="stAppDeployButton"],
      [data-testid="stToolbarActions"] {visibility: hidden;}
      [data-testid="stExpandSidebarButton"] {visibility: visible !important;}
      [data-testid="stExpandSidebarButton"] {
        width: 34px; height: 34px; border-radius: 10px;
        background: #FFFFFF; border: 1px solid #E7E1D6;
        box-shadow: 0 5px 14px rgba(11,31,51,.12);
      }
      [data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"] {
        color: #0B1F33 !important;
      }
      .block-container {
        max-width: 1320px;
        padding-top: 1.4rem;
        padding-bottom: 2.4rem;
      }

      /* ---------------- sidebar ---------------- */
      [data-testid="stSidebar"] {
        background: #FBF9F4;
        border-right: 1px solid var(--line);
      }
      [data-testid="stSidebar"] .block-container {
        padding-top: 1.2rem;
        padding-left: 1rem;
        padding-right: 1rem;
      }
      .sidebar-brand {
        display: flex; align-items: center; gap: 12px;
        padding: 4px 2px 16px 2px;
      }
      .brand-icon {
        width: 42px; height: 42px; border-radius: 13px;
        display: grid; place-items: center; font-size: 1.25rem;
        background: linear-gradient(135deg, #0B1F33, #146B66);
        color: #fff; box-shadow: 0 8px 20px rgba(11,31,51,.18);
      }
      .brand-title {font-weight: 800; font-size: 1.02rem; color: var(--ink); line-height: 1.1;}
      .brand-sub {font-size: .74rem; color: var(--muted); margin-top: 3px;}
      .section-label {
        text-transform: uppercase; letter-spacing: .12em;
        font-size: .66rem; font-weight: 800; color: #87949A;
        margin: 2px 0 8px 0;
      }
      .mini-meta {
        font-size: .82rem; color: var(--muted);
        background: #F2EEE6; border-radius: 10px;
        padding: 8px 10px; margin-top: -4px;
      }
      .model-mini {
        background: #F2EEE6; border-radius: 14px;
        padding: 12px 14px; font-size: .8rem; color: #53636A;
      }
      .model-mini b {color: var(--ink);}

      /* ---------------- hero ---------------- */
      .hero {
        position: relative; overflow: hidden;
        border-radius: 26px; padding: 30px 34px 28px 34px;
        background: linear-gradient(135deg, #0B1F33 0%, #103A4C 55%, #146B66 100%);
        color: #fff;
        box-shadow: 0 22px 50px rgba(11,31,51,.20);
        margin-bottom: 16px;
      }
      .hero::after {
        content: ""; position: absolute; right: -70px; top: -90px;
        width: 300px; height: 300px; border-radius: 50%;
        background: radial-gradient(circle, rgba(42,157,143,.55), transparent 66%);
      }
      .hero-kicker {
        font-size: .68rem; letter-spacing: .16em; text-transform: uppercase;
        color: rgba(255,255,255,.62); font-weight: 700;
      }
      .hero h1 {
        margin: 8px 0 6px 0; font-size: 2.5rem; line-height: 1.05;
        font-weight: 850; letter-spacing: -.02em;
      }
      .hero p {
        margin: 0; max-width: 760px; color: rgba(255,255,255,.78);
        font-size: .98rem; line-height: 1.55;
      }
      .hero-pills {display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px;}
      .pill {
        display: inline-flex; align-items: center; gap: 6px;
        padding: 6px 11px; border-radius: 999px;
        background: rgba(255,255,255,.10);
        border: 1px solid rgba(255,255,255,.18);
        color: rgba(255,255,255,.92); font-size: .78rem; font-weight: 600;
      }

      /* ---------------- cards ---------------- */
      .dash-card {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 22px;
        padding: 20px 22px;
        box-shadow: 0 12px 30px rgba(11,31,51,.06);
      }
      .route-card {margin-bottom: 16px;}
      .route-top {display: flex; align-items: center; gap: 18px;}
      .route-end {min-width: 150px;}
      .route-end.right {text-align: right;}
      .route-code {
        font-size: 1.9rem; font-weight: 850; color: var(--ink);
        letter-spacing: -.03em; line-height: 1.1;
      }
      .route-city {font-size: .8rem; color: var(--muted); margin-top: 2px;}
      .route-line {
        position: relative; flex: 1; height: 2px;
        background: repeating-linear-gradient(90deg, #C9C2B6 0 6px, transparent 6px 12px);
      }
      .route-line span {
        position: absolute; left: 50%; top: -15px; transform: translateX(-50%);
        background: #fff; padding: 0 10px; font-size: 1.05rem; color: var(--teal);
      }
      .route-bottom {
        display: flex; flex-wrap: wrap; gap: 10px;
        margin-top: 16px; padding-top: 14px; border-top: 1px solid #F0EBE1;
      }
      .route-fact {
        display: flex; flex-direction: column; min-width: 86px;
        padding: 6px 10px; border-radius: 12px; background: #F8F5EF;
      }
      .route-fact b {font-size: .92rem; color: var(--ink);}
      .route-fact span {font-size: .68rem; color: var(--muted); margin-top: 1px;}
      .route-fact.wide {flex: 1; min-width: 220px;}
      .route-note {font-size: .74rem; color: var(--muted); margin-top: 10px;}

      /* ---------------- result ---------------- */
      .result-card {text-align: center; height: 100%;}
      .gauge {
        --p: 0; --gcolor: var(--mint);
        width: 196px; height: 196px; border-radius: 50%;
        margin: 10px auto 16px auto; position: relative;
        display: grid; place-items: center;
        background: conic-gradient(var(--gcolor) calc(var(--p) * 1%), #ECE7DD 0);
        box-shadow: inset 0 0 0 1px rgba(11,31,51,.03);
      }
      .gauge::before {
        content: ""; position: absolute; inset: 15px; border-radius: 50%;
        background: #fff; box-shadow: 0 4px 14px rgba(11,31,51,.06);
      }
      .gauge-inner {position: relative; z-index: 1;}
      .gauge-value {
        font-size: 2.35rem; font-weight: 850; color: var(--ink);
        line-height: 1; letter-spacing: -.03em;
      }
      .gauge-label {
        font-size: .64rem; text-transform: uppercase; letter-spacing: .12em;
        color: var(--muted); margin-top: 7px; font-weight: 700;
      }
      .status-badge {
        display: inline-flex; align-items: center; gap: 7px;
        padding: 8px 14px; border-radius: 999px;
        font-size: .86rem; font-weight: 800;
      }
      .result-desc {
        color: var(--muted); font-size: .84rem; line-height: 1.5;
        margin: 12px auto 4px auto; max-width: 280px;
      }
      .threshold-line {
        font-size: .76rem; color: #7B898F; margin-top: 12px;
        border-top: 1px solid #F1ECE3; padding-top: 10px;
      }

      /* ---------------- comparison ---------------- */
      .compare-card {height: 100%;}
      .compare-title {font-weight: 800; color: var(--ink); font-size: 1.02rem; margin-bottom: 16px;}
      .cmp-row {margin: 12px 0;}
      .cmp-top {
        display: flex; justify-content: space-between; gap: 12px;
        font-size: .78rem; color: #5D6C73; margin-bottom: 5px;
      }
      .cmp-top b {color: var(--ink);}
      .cmp-track {height: 10px; border-radius: 999px; background: #F0EBE2; overflow: hidden;}
      .cmp-fill {height: 100%; border-radius: 999px;}
      .compare-note {
        margin-top: 16px; font-size: .78rem; color: var(--muted);
        line-height: 1.5; border-top: 1px solid #F1ECE3; padding-top: 12px;
      }

      /* ---------------- empty state ---------------- */
      .empty-card {text-align: center; padding: 40px 26px;}
      .empty-icon {font-size: 2.5rem; margin-bottom: 8px;}
      .empty-card h3 {
        margin: 0 0 8px 0; color: var(--ink);
        font-size: 1.25rem; font-weight: 850;
      }
      .empty-card p {
        margin: 0 auto; max-width: 560px; color: var(--muted);
        font-size: .9rem; line-height: 1.6;
      }
      .checklist {
        display: flex; flex-wrap: wrap; justify-content: center;
        gap: 8px; margin-top: 18px;
      }
      .check {
        font-size: .74rem; font-weight: 650; color: #8A7A66;
        background: #F4EFE6; border-radius: 999px; padding: 6px 11px;
      }
      .check.done {color: #1F7A6E; background: #E8F5F1;}
      .mobile-hint {
        display: none; margin-top: 14px; color: #7B898F;
        font-size: .78rem; line-height: 1.5;
      }

      /* ---------------- section / chart ---------------- */
      .section-head {
        display: flex; align-items: baseline; justify-content: space-between;
        gap: 12px; margin: 22px 0 6px 0;
      }
      .section-head h3 {margin: 0; color: var(--ink); font-size: 1.05rem; font-weight: 800;}
      .section-head span {font-size: .76rem; color: var(--muted);}
      [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF; border: 1px solid var(--line) !important;
        border-radius: 22px; padding: 6px 10px;
        box-shadow: 0 12px 30px rgba(11,31,51,.06);
      }

      /* ---------------- metric grid ---------------- */
      .metric-grid {
        display: grid; grid-template-columns: repeat(6, 1fr);
        gap: 10px; margin-top: 12px;
      }
      .metric-card {
        background: #FFFFFF; border: 1px solid var(--line);
        border-radius: 16px; padding: 13px 14px;
        box-shadow: 0 8px 20px rgba(11,31,51,.04);
      }
      .m-label {
        font-size: .62rem; text-transform: uppercase; letter-spacing: .1em;
        color: #87949A; font-weight: 800;
      }
      .m-value {font-size: 1.18rem; font-weight: 850; color: var(--ink); margin-top: 4px;}
      .m-sub {font-size: .66rem; color: var(--muted); margin-top: 2px;}

      /* ---------------- note / footer ---------------- */
      .note-card {
        display: flex; gap: 10px; align-items: flex-start;
        background: #FFF8EE; border: 1px solid #F2E2C9;
        color: #7A5A2E; border-radius: 14px;
        padding: 11px 14px; font-size: .8rem; line-height: 1.45;
        margin-top: 12px;
      }
      .footer {
        margin-top: 26px; padding-top: 16px;
        border-top: 1px solid var(--line);
        display: flex; flex-wrap: wrap; justify-content: space-between;
        gap: 8px; color: #8A969B; font-size: .74rem;
      }
      .footer b {color: #53636A;}

      /* ---------------- widgets ---------------- */
      [data-testid="stSidebar"] [data-baseweb="select"] > div,
      [data-testid="stSidebar"] [data-baseweb="input"] > div {
        border-radius: 11px; background: #fff;
      }
      [data-testid="stSidebar"] .stButton > button {
        border-radius: 11px; border: 1px solid #E2DACE;
        background: #fff; font-weight: 650; color: #33474F;
        padding: .35rem .5rem; font-size: .78rem;
      }
      [data-testid="stSidebar"] .stButton > button:hover {
        border-color: var(--coral); color: var(--coral);
      }
      [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: var(--coral); border-color: var(--coral); color: #fff;
      }
      [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
        background: #D95D41; border-color: #D95D41; color: #fff;
      }
      [data-testid="stSidebar"] hr {margin: 1rem 0; border-color: #EDE7DC;}
      [data-testid="stSidebar"] .stSlider [data-baseweb="slider"] div[role="slider"] {
        background: var(--coral);
      }
      .stExpander {
        border: 1px solid var(--line); border-radius: 16px;
        background: rgba(255,255,255,.72);
      }

      /* ---------------- responsive ---------------- */
      @media (max-width: 980px) {
        .hero h1 {font-size: 2rem;}
        .metric-grid {grid-template-columns: repeat(3, 1fr);}
      }
      @media (max-width: 700px) {
        .block-container {padding-left: 1rem; padding-right: 1rem;}
        .hero {padding: 24px 22px; border-radius: 20px;}
        .hero h1 {font-size: 1.7rem;}
        .hero p {font-size: .9rem;}
        .route-top {flex-direction: row; align-items: center; gap: 8px;}
        .route-end {min-width: 0;}
        .route-end.right {text-align: right;}
        .route-code {font-size: 1.45rem;}
        .route-city {font-size: .68rem;}
        .route-line {width: auto; flex: 1; margin: 0 4px;}
        .route-line span {left: 50%; top: -14px; transform: translateX(-50%);}
        .gauge {width: 156px; height: 156px;}
        .gauge-value {font-size: 1.9rem;}
        .metric-grid {grid-template-columns: repeat(2, 1fr);}
        .mobile-hint {display: block;}
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.html(
        """
        <div class="sidebar-brand">
          <div class="brand-icon">✈</div>
          <div>
            <div class="brand-title">Flight Delay</div>
            <div class="brand-sub">Predictor · Kelompok 4</div>
          </div>
        </div>
        """
    )

    for key, value in {
        "tanggal": None,
        "hari": None,
        "jam": None,
        "menit": None,
        "carrier": None,
        "origin": None,
        "threshold": float(min(max(artifacts["threshold_f1"], 0.05), 0.95)),
    }.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("manual", False)

    def sync_hari() -> None:
        selected = st.session_state.get("tanggal")
        st.session_state["hari"] = DAYS[selected.weekday()] if selected else None

    def preset_callback(jam_value: int, hari_value: str | None = None,
                        tanggal_value: date | None = None,
                        carrier_value: str | None = None,
                        origin_value: str | None = None,
                        dest_value: str | None = None):
        def _callback() -> None:
            st.session_state["jam"] = jam_value
            st.session_state["menit"] = 0
            if hari_value is not None:
                st.session_state["hari"] = hari_value
            if tanggal_value is not None:
                st.session_state["tanggal"] = tanggal_value
            if carrier_value is not None:
                st.session_state["carrier"] = carrier_value
            if origin_value is not None:
                st.session_state["origin"] = origin_value
            if dest_value is not None and origin_value is not None:
                st.session_state[f"dest_{origin_value}"] = dest_value
        return _callback

    st.html('<div class="section-label">🗓 Waktu</div>')
    tanggal = st.date_input(
        "Tanggal penerbangan",
        value=None,
        min_value=date.fromisoformat(artifacts["date_min"]),
        max_value=date.fromisoformat(artifacts["date_max"]),
        key="tanggal",
        on_change=sync_hari,
        help="Model dilatih pada data 2024, jadi tanggal dibatasi ke 2024.",
    )
    hari = st.selectbox(
        "Hari penerbangan",
        DAYS,
        index=None,
        placeholder="Pilih hari",
        key="hari",
        help="Otomatis mengikuti tanggal, tetapi bisa diubah untuk skenario.",
    )
    if tanggal is not None:
        hari_dari_tanggal = DAYS[tanggal.weekday()]
        if hari is not None and hari != hari_dari_tanggal:
            st.caption(
                f"⚠️ Tanggal {tanggal:%d-%m-%Y} adalah hari {hari_dari_tanggal}; "
                f"skenario memakai hari {hari}."
            )

    jam = st.selectbox(
        "Jam keberangkatan",
        list(range(24)),
        index=None,
        placeholder="Pilih jam",
        format_func=lambda h: f"{h:02d}:00",
        key="jam",
    )
    menit = st.selectbox(
        "Menit",
        [0, 15, 30, 45],
        index=None,
        placeholder="Pilih menit",
        format_func=lambda m: f"{m:02d}",
        key="menit",
    )

    st.html('<div class="section-label" style="margin-top:14px;">⚡ Skenario cepat</div>')
    pc1, pc2 = st.columns(2)
    pc1.button("🌅 Pagi", key="preset_pagi", width="stretch",
               on_click=preset_callback(6, "Jumat", date(2024, 7, 12)))
    pc2.button("☀️ Siang", key="preset_siang", width="stretch",
               on_click=preset_callback(12, "Jumat", date(2024, 7, 12)))
    pc1.button("🌇 Sore", key="preset_sore", width="stretch",
               on_click=preset_callback(17, "Jumat", date(2024, 7, 12)))
    pc2.button("🎉 Weekend", key="preset_weekend", width="stretch",
               on_click=preset_callback(17, "Sabtu", date(2024, 7, 13)))
    st.button("✨ Isi contoh penerbangan", key="preset_demo", width="stretch",
              on_click=preset_callback(17, "Jumat", date(2024, 7, 12),
                                       "AA", "JFK", "LAX"))

    st.html('<div class="section-label" style="margin-top:14px;">🛫 Rute</div>')
    carrier_codes = artifacts["carriers"]
    carrier = st.selectbox(
        "Maskapai",
        carrier_codes,
        index=None,
        placeholder="Pilih maskapai",
        format_func=carrier_label,
        key="carrier",
    )

    origins = artifacts["origins"]
    origin = st.selectbox(
        "Bandara asal",
        origins,
        index=None,
        placeholder="Pilih bandara asal",
        format_func=airport_label,
        key="origin",
    )
    if origin is None:
        st.selectbox("Bandara tujuan", ["Pilih bandara asal dulu"],
                     index=0, disabled=True)
        dest = None
    else:
        dest_options = artifacts["destinations_by_origin"].get(origin) or sorted(
            artifacts["dest_city"].keys()
        )
        dest = st.selectbox(
            "Bandara tujuan",
            dest_options,
            index=None,
            placeholder="Pilih bandara tujuan",
            format_func=airport_label,
            key=f"dest_{origin}",
        )

    stats = None
    distance = None
    elapsed = None
    manual = False
    if origin is not None and dest is not None:
        route = f"{origin}_{dest}"
        stats = artifacts["route_stats"].get(route)
        global_medians = artifacts["global_medians"]
        default_distance = stats["distance"] if stats else global_medians["distance"]
        default_elapsed = stats["elapsed"] if stats else global_medians["elapsed"]

        manual = st.toggle("Ubah jarak & durasi manual", key="manual")
        if manual:
            distance = st.number_input(
                "Jarak (mil)", min_value=1.0, max_value=10000.0,
                value=float(default_distance), step=10.0, key=f"dist_{route}",
            )
            elapsed = st.number_input(
                "Durasi terjadwal (menit)", min_value=10.0, max_value=1000.0,
                value=float(default_elapsed), step=5.0, key=f"elapsed_{route}",
            )
        else:
            distance = float(default_distance)
            elapsed = float(default_elapsed)
            st.html(
                f'<div class="mini-meta">{distance:,.0f} mil · '
                f'{duration_label(elapsed)} · otomatis dari rute</div>'
            )
        if stats is None:
            st.caption("Rute ini tidak ada di data historis; dipakai median global.")

    complete = (
        tanggal is not None and hari is not None and jam is not None
        and menit is not None and carrier is not None and origin is not None
        and dest is not None and distance is not None and elapsed is not None
    )
    signature = None
    if complete:
        signature = (
            str(tanggal), hari, int(jam), int(menit), carrier, origin, dest,
            round(float(distance), 3), round(float(elapsed), 3), bool(manual),
        )

    st.html('<div class="section-label" style="margin-top:14px;">🎯 Prediksi</div>')
    predict_clicked = st.button(
        "Prediksi keterlambatan", type="primary", width="stretch",
        disabled=not complete,
    )
    if not complete:
        st.caption("Lengkapi tanggal, hari, jam, maskapai, dan rute dulu.")

    with st.expander("⚙️ Pengaturan lanjutan"):
        threshold = st.slider(
            "Ambang batas risiko", min_value=0.05, max_value=0.95,
            step=0.01, key="threshold",
            help="Default dari threshold F1-optimal model final.",
        )

    st.divider()
    st.html(
        f"""
        <div class="model-mini">
          <b>{artifacts['model_name']}</b><br>
          ROC AUC {fmt_metric('Test ROC AUC')} · F1 {fmt_metric('Test F1')}<br>
          Label: keterlambatan ≥ 15 menit
        </div>
        """
    )


# ------------------------------------------------------------------ prediction
day_of_week = DAYS.index(hari) + 1 if hari else None
week_of_year = tanggal.isocalendar().week if tanggal else None

if st.session_state.pop("request_predict", False):
    predict_clicked = True

if predict_clicked and complete:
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
    prob_value = float(model.predict_proba(X)[0, 1])
    st.session_state["prediction"] = {
        "prob": prob_value,
        "signature": signature,
    }

saved = st.session_state.get("prediction")
is_current = bool(
    saved and signature is not None and saved.get("signature") == signature
)
if is_current:
    prob = float(saved["prob"])
    info = risk_info(prob, threshold)
    route_rate = stats["delay_rate"] if stats else None
else:
    prob = None
    info = None
    route_rate = None


# ------------------------------------------------------------------ hero
st.html(
    f"""
    <div class="hero">
      <div class="hero-kicker">IS389-A · Data Analysis · Kelompok 4</div>
      <h1>Flight Delay Predictor</h1>
      <p>Prediksi probabilitas keterlambatan tiba (arr_delay ≥ 15 menit)
      untuk penerbangan domestik Amerika Serikat 2024. Pilih skenario
      penerbangan, lalu lihat risiko dan faktor yang paling berpengaruh.</p>
      <div class="hero-pills">
        <span class="pill">🤖 {artifacts['model_name']}</span>
        <span class="pill">📈 ROC AUC {fmt_metric('Test ROC AUC')}</span>
        <span class="pill">🗂 BTS 2024 · {artifacts['n_rows']:,} baris</span>
      </div>
    </div>
    """
)

if complete:
    st.html(
        route_card(origin, dest, carrier, tanggal, hari, jam, menit,
                   distance, elapsed, stats)
    )
else:
    st.html(empty_route_card(origin, dest))

if is_current:
    col_result, col_context = st.columns([1, 1.55], gap="large")
    with col_result:
        st.html(gauge_card(prob, threshold, info))
    with col_context:
        st.html(comparison_card(prob, artifacts["delay_rate"], route_rate))
else:
    done = {
        "Tanggal": tanggal is not None,
        "Hari": hari is not None,
        "Jam & menit": jam is not None and menit is not None,
        "Maskapai": carrier is not None,
        "Rute": origin is not None and dest is not None,
    }
    if saved and not is_current:
        message = (
            "Input berubah. Klik <b>Prediksi keterlambatan</b> lagi "
            "agar hasil sesuai dengan pilihan terbaru."
        )
    elif complete:
        message = (
            "Input sudah lengkap. Klik <b>Prediksi keterlambatan</b> "
            "di sidebar untuk melihat hasil."
        )
    else:
        message = (
            "Lengkapi input di sidebar. Setelah semua terisi, klik "
            "<b>Prediksi keterlambatan</b>."
        )
    st.html(empty_state_card(done, message))
    _, cta_col, _ = st.columns([1, 1.2, 1])
    with cta_col:
        if st.button(
            "Prediksi keterlambatan", type="primary", width="stretch",
            key="predict_main", disabled=not complete,
        ):
            st.session_state["request_predict"] = True
            st.rerun()

st.html(
    """
    <div class="note-card">
      <span>ℹ️</span>
      <span><b>Catatan terminal:</b> dataset BTS 2024 tidak memuat kolom
      terminal/gate. Lokasi yang dipakai model hanya bandara asal dan tujuan.</span>
    </div>
    """
)

# ------------------------------------------------------------------ chart
st.html(
    """
    <div class="section-head">
      <h3>10 fitur paling berpengaruh</h3>
      <span>Random Forest · importance global</span>
    </div>
    """
)

imp_df = pd.DataFrame(artifacts["top_features"])
max_imp = float(imp_df["importance"].max())
base = alt.Chart(imp_df).encode(
    y=alt.Y(
        "label:N", sort="-x", title=None,
        axis=alt.Axis(labelLimit=190, labelFontSize=11, ticks=False),
    ),
    x=alt.X(
        "importance:Q",
        scale=alt.Scale(domain=[0, max_imp * 1.18]),
        axis=alt.Axis(grid=False, labels=False, ticks=False,
                      domain=False, title=None),
    ),
    tooltip=[
        alt.Tooltip("label:N", title="Fitur"),
        alt.Tooltip("importance:Q", title="Importance", format=".4f"),
    ],
)
bars = base.mark_bar(cornerRadiusEnd=6, height=18).encode(
    color=alt.Color(
        "importance:Q",
        scale=alt.Scale(range=["#F4A261", "#E76F51"]),
        legend=None,
    )
)
labels = base.mark_text(
    align="left", dx=6, color="#0B1F33", fontSize=11, fontWeight=600,
).encode(text=alt.Text("importance:Q", format=".3f"))
chart = (bars + labels).properties(height=340).configure_view(strokeWidth=0)

with st.container(border=True):
    st.altair_chart(chart, width="stretch")
    st.caption(
        "Importance global dari Random Forest di dalam model stacking. "
        "Ini bukan kontribusi per penerbangan."
    )

st.html(metric_grid())

# ------------------------------------------------------------------ details
with st.expander("Detail input dan fitur model"):
    if complete:
        detail = pd.DataFrame(
            {
                "Fitur": [
                    "Maskapai", "Bandara asal", "Bandara tujuan", "Bulan",
                    "Hari ke-", "Minggu ke-", "Jam", "Jarak (mil)",
                    "Durasi (menit)", "Akhir pekan",
                ],
                "Nilai": [
                    carrier_label(carrier), airport_label(origin),
                    airport_label(dest), tanggal.strftime("%B"),
                    str(day_of_week), str(week_of_year),
                    f"{jam:02d}:{menit:02d}", f"{distance:,.0f}",
                    f"{elapsed:,.0f}",
                    "Ya" if day_of_week in (6, 7) else "Tidak",
                ],
            }
        )
        st.dataframe(detail, hide_index=True, width="stretch")
    else:
        st.caption("Detail input muncul setelah semua field terisi.")
    st.dataframe(
        imp_df.rename(columns={"label": "Fitur", "importance": "Importance"}),
        hide_index=True,
        width="stretch",
    )

with st.expander("Cara membaca hasil"):
    st.markdown(
        f"""
- **Gauge** menunjukkan probabilitas model bahwa penerbangan tiba
  terlambat ≥ 15 menit.
- **Ambang risiko** ({threshold:.1%}) adalah batas keputusan. Di atas ambang,
  penerbangan ditandai berisiko.
- **Konteks** membandingkan prediksi dengan rata-rata dataset
  ({artifacts['delay_rate']:.1%}) dan historis rute.
- **Top-10 fitur** menunjukkan faktor yang paling membantu model secara global,
  bukan sebab langsung per penerbangan.
"""
    )

with st.expander("Tentang model dan keterbatasan"):
    st.markdown(
        f"""
- Model: **{artifacts['model_name']}** — gabungan HistGradientBoosting,
  Random Forest, dan Decision Tree.
- Data: sampel 2% BTS 2024, {artifacts['n_rows']:,} penerbangan bersih.
- Label: keterlambatan tiba ≥ 15 menit; laju keterlambatan
  {artifacts['delay_rate']:.1%}.
- Fitur hanya informasi **sebelum berangkat** (tanpa cuaca, tanpa `dep_delay`).
- Threshold default {artifacts['threshold_f1']:.3f} dipilih dari F1-optimal.
- Keterbatasan: tidak ada terminal/gate, tidak ada cuaca, dan model dilatih
  pada 2024.
- Prediksi ini alat bantu, bukan jaminan operasional.
"""
    )

st.html(
    """
    <div class="footer">
      <div><b>Kelompok 4</b> · IS389-A Data Analysis</div>
      <div>Gerry Evans Makabonga · Bulan Eka Pratiwi · Justin Lee Reinhart · Lucky Chandra</div>
      <div>Sumber: BTS 2024 · Hybrid Stacking</div>
    </div>
    """
)
