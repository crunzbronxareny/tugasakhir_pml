# Modifikasi NAGAE untuk Pemodelan Data Spasial-Tabular yang Explainable

Repositori final Tugas Akhir (PML) yang mengimplementasikan arsitektur **Reg-NAGAE Two-Stage (`ScalableNAGAEGATv2` + `ExplainableNAGAEDecoder`)** dengan tiga modul notebook terpisah agar ringan dijalankan pada **Google Colab GPU** maupun lingkungan lokal.

## Struktur Repositori

```text
├── data_tpt/                                   # Data publik nasional 514 Kab/Kota (akses API GitHub Raw)
│   ├── tabular.csv                             # Atribut sosio-ekonomi, fiskal, industri, & TPT 2024/2025
│   ├── 08_matriks_relasi_ketetanggaan_hibrida.csv  # Graf Hibrida 1.080 sisi (Darat + ASDP + PELNI/Tol Laut)
│   └── peta_kabupaten_simplify_514.geojson     # Poligon batas 514 Kabupaten/Kota Indonesia
├── 01_NAGAE_Klasifikasi_Spasial.ipynb          # Notebook 1: Klasifikasi Spasial (5-Fold CV, ROC-AUC, Kurva Training, Peta Lokasi)
├── 02_NAGAE_Regresi_Spasial_Benchmark.ipynb    # Notebook 2: Regresi 21 Model (5-Fold CV, Simulasi Hentakan, XAI Jacobian, Optuna)
├── 03_NAGAE_Analisis_Spasial_TPT_Indonesia.ipynb # Notebook 3: Studi Kasus Nasional TPT 2024 (Graf Hibrida, Peta Poligon, Hentakan Karawang-Bekasi)
└── requirements.txt
```

## Akses Publik `data_tpt` via API (GitHub Raw)

Setelah di-*push* ke `main`, ketiga berkas data nasional dapat diakses langsung melalui URL terbuka:
- `https://raw.githubusercontent.com/crunzbronxareny/tugasakhir_pml/main/data_tpt/tabular.csv`
- `https://raw.githubusercontent.com/crunzbronxareny/tugasakhir_pml/main/data_tpt/08_matriks_relasi_ketetanggaan_hibrida.csv`
- `https://raw.githubusercontent.com/crunzbronxareny/tugasakhir_pml/main/data_tpt/peta_kabupaten_simplify_514.geojson`

Notebook `03_NAGAE_Analisis_Spasial_TPT_Indonesia.ipynb` otomatis mendeteksi berkas lokal di `data_tpt/` dan akan mengunduh dari GitHub Raw API apabila dijalankan mandiri di Google Colab.
