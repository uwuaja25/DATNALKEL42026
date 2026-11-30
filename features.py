"""Pembentukan fitur untuk aplikasi Streamlit.

Modul ini sengaja dipisah agar bisa diuji terhadap pipeline notebook.
Semua fitur yang dipakai model berasal dari informasi sebelum keberangkatan.
"""
from __future__ import annotations

import pandas as pd

DAYS = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]


def build_feature_frame(
    *,
    carrier: str,
    origin: str,
    dest: str,
    month: int,
    day_of_month: int,
    day_of_week: int,
    week_of_year: int,
    hour: int,
    minute: int,
    distance: float,
    elapsed: float,
    artifacts: dict,
) -> pd.DataFrame:
    """Bangun satu baris fitur dengan urutan kolom yang sama seperti training."""
    route = f"{origin}_{dest}"
    row = {
        "op_unique_carrier": str(carrier),
        "origin": str(origin),
        "dest": str(dest),
        "month": float(month),
        "day_of_week": float(day_of_week),
        "crs_hour": float(hour),
        "distance": float(distance),
        "crs_elapsed_time": float(elapsed),
        "day_of_month": float(day_of_month),
        "week_of_year": float(week_of_year),
        "is_weekend": float(1 if day_of_week in (6, 7) else 0),
        "crs_time_dec": float(hour) + float(minute) / 60.0,
        "origin_freq": float(artifacts["origin_freq"].get(origin, 0.0)),
        "dest_freq": float(artifacts["dest_freq"].get(dest, 0.0)),
        "route_freq": float(artifacts["route_freq"].get(route, 0.0)),
        "carrier_freq": float(artifacts["carrier_freq"].get(carrier, 0.0)),
    }
    columns = list(artifacts["cat_features"]) + list(artifacts["num_features"])
    return pd.DataFrame([row], columns=columns)
