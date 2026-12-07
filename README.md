# ✈️ Flight Delay Predictor — Kelompok 4

Aplikasi Streamlit untuk memprediksi probabilitas **keterlambatan tiba** (`arr_delay ≥ 15 menit`) pada penerbangan domestik Amerika Serikat 2024.

**Live demo:** [uwuaja25-datnalkel42026-app-dtpjud.streamlit.app](https://uwuaja25-datnalkel42026-app-dtpjud.streamlit.app/)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://uwuaja25-datnalkel42026-app-dtpjud.streamlit.app/)

**Tampilan awal — halaman input, belum ada data yang diisi:**
![Tampilan awal](assets/ui_empty.png)

<p align="center">
  <img src="assets/ui_empty_mobile.png" width="320" alt="Tampilan awal di HP">
</p>

**Halaman hasil — muncul otomatis setelah input lengkap:**
![Tampilan hasil](assets/ui_desktop.png)

<p align="center">
  <img src="assets/ui_mobile.png" width="320" alt="Tampilan hasil di HP">
</p>

## Fitur aplikasi

- Alur dua halaman: **Input data → Hasil prediksi**, dengan stepper di atas.
- Input ada di halaman utama, bukan sidebar, sehingga nyaman dipakai di HP.
- Begitu semua field terisi, aplikasi otomatis menghitung dan pindah ke halaman hasil.
- Tombol **Isi contoh penerbangan** untuk demo cepat.
- Tombol **Ubah input** dan **Mulai lagi** di halaman hasil.
- Ambang batas risiko dapat digeser; status risiko dihitung ulang tanpa prediksi ulang.
- Perbandingan prediksi dengan rata-rata dataset dan historis rute.
- Menampilkan **10 fitur paling berpengaruh**.
- Tanggal hingga **tahun berjalan** bisa dipilih. Untuk 2025/2026, model memakai pola 2024 sehingga hasilnya **estimasi**, bukan ramalan real-time.
- Layout responsif diuji pada lebar 320–1440 px; tidak ada horizontal overflow.
- Catatan limitasi: dataset BTS tidak memuat terminal/gate, sehingga lokasi yang dipakai hanya bandara asal dan tujuan.

## Cara pakai

1. Isi tanggal, hari, jam, maskapai, dan rute — atau klik **Isi contoh penerbangan**.
2. Setelah semua terisi, halaman otomatis berpindah ke hasil prediksi.
3. Geser **Ambang batas risiko** untuk melihat perubahan status.
4. Klik **Ubah input** untuk kembali mengedit; setelah diubah, klik **Lihat prediksi**.
5. Klik **Mulai lagi** untuk mengosongkan semua input.

## Model

| Item | Nilai |
|---|---|
| Model final | Hybrid Stacking (HistGradientBoosting + Random Forest + Decision Tree) |
| Label | `arr_delay >= 15` menit |
| Data | Sampel 2% BTS 2024; 141.282 baris; 40.000 baris modeling |
| ROC AUC (uji) | 0,6922 |
| F1 (uji, threshold F1) | 0,4271 |
| Accuracy (threshold F1) | 0,6442 |
| Accuracy (threshold 0,5) | 0,6416 |
| Recall (threshold accuracy) | 0,3321 |
| FNR | 0,3662 |

Fitur yang dipakai hanya informasi **sebelum keberangkatan**: jadwal, maskapai, bandara asal/tujuan, jarak, durasi, dan frekuensi historis. `dep_delay`, `taxi_out`, `air_time`, dan variabel setelah keberangkatan **tidak** dipakai agar tidak terjadi leakage.

### 10 fitur paling berpengaruh (Random Forest)

1. Jam keberangkatan
2. Minggu dalam tahun
3. Bulan
4. Maskapai
5. Jarak penerbangan
6. Durasi penerbangan
7. Frekuensi bandara asal
8. Frekuensi rute
9. Tanggal dalam bulan
10. Frekuensi bandara tujuan

## Menjalankan lokal

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Buka `http://localhost:8501`.

## Deploy ke Streamlit Community Cloud

1. Push repo ini ke GitHub.
2. Buka <https://share.streamlit.io> dan sign in dengan GitHub.
3. **New app** → pilih repo → branch `main` → main file `app.py`.
4. Deploy. Streamlit akan meng-install `requirements.txt` otomatis.

> Catatan: GitHub Pages **tidak** bisa menjalankan Streamlit karena hanya menyajikan file statis.

## Struktur repo

```
app.py                     # UI Streamlit
features.py                # pembentukan fitur (diuji identik dengan notebook)
models/model_final_hybrid.joblib
artifacts/app_artifacts.json
reports/                   # tabel perbandingan model & ringkasan
assets/                    # gambar pendukung
notebook/                  # notebook analisis lengkap
.streamlit/config.toml
requirements.txt
runtime.txt
```

## Keterbatasan

- Dataset hanya penerbangan domestik AS 2024; bukan data real-time.
- Untuk tanggal setelah 2024, prediksi memakai pola musiman dan frekuensi rute 2024; hasilnya estimasi skenario, bukan ramalan operasional.
- Tidak ada variabel cuaca, harga tiket, atau kondisi operasional harian.
- Tidak ada kolom terminal/gate di dataset BTS.
- Probabilitas adalah estimasi statistik, bukan jaminan keterlambatan.

## Tim

Kelompok 4 — IS389-A Data Analysis:

- Gerry Evans Makabonga (00000134022)
- Bulan Eka Pratiwi (00000134244)
- Justin Lee Reinhart (00000134342)
- Lucky Chandra (00000138779)
