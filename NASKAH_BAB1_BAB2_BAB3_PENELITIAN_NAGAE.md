# Naskah Akademik Penelitian (Evaluasi Keselarasan, Bab I, Bab II, dan Bab III)

**Judul Penelitian (Usulan):**  
*Pengembangan Arsitektur Neighborhood-Aware Graph Autoencoder (NAGAE) Berbasis Deep Learning Terjelaskan untuk Prediksi, Klasifikasi, dan Simulasi Dampak Spasial Data Tabular*

---

## Ringkasan Evaluasi Keselarasan Notebook terhadap Pertanyaan Penelitian

Sebelum masuk ke naskah Bab I–III, berikut hasil audit keselarasan antara pertanyaan penelitian dengan implementasi aktual di ketiga notebook (`01_NAGAE_Klasifikasi_Spasial.ipynb`, `02_NAGAE_Regresi_Spasial_Benchmark.ipynb`, dan `03_NAGAE_Analisis_Spasial_TPT_Indonesia.ipynb`):

| Kode | Pertanyaan Penelitian | Status Keselarasan di Notebook | Bukti Implementasi Aktual |
| :--- | :--- | :---: | :--- |
| **RQ1** | Bagaimana efektivitas dan arsitektur *deep learning* (khususnya **NAGAE** dua tahap) dalam melakukan **prediksi (regresi) dan klasifikasi** pada data tabular spasial? | **Selaras Penuh** | **NB1** menguji 7 dataset klasifikasi spasial (termasuk `ExplainableNAGAEDecoderClf` dengan *Periodic Fourier Embeddings* + *2-Block Residual* yang mengungguli `LightGBM`/`XGBoost` murni); **NB2** menguji 9 dataset regresi hingga skala `1,45M` baris melawan 21 model (*Deep Tabular*, *GNN*, *Tree*); **NB3** menguji TPT Indonesia `2024` & `2025` (`514` Kab/Kota) untuk regresi dan klasifikasi zona rawan. |
| **RQ2** | Apakah dampak **hentakan (*shock*)** pada suatu titik/wilayah episentrum dapat diprediksi perambatannya (*spatial spillover*) ke **tetangga sekitarnya**, baik pada nilai prediksi/peluang maupun variabel lainnya? | **Selaras Penuh** | Seluruh dataset di **NB1 (Bagian 5A–5G)**, **NB2 (Bagian 3 & 3B)**, dan **NB3 (Bagian 3, 6, 7, 8)** menjalankan simulasi perturbasi `-2.0` std di episentrum, menghitung ulang embedding laten Stage 1 ($Z'_j$), mempropagasikan *spatial lag*, dan mengukur perubahan peluang ($\Delta P$), prediksi ($\Delta \hat{y}$), serta **perubahan variabel lain ($\Delta \hat{X}$)** di 8 tetangga terdekat vs model a-spasial (`0.0000`). |
| **RQ3** *(Tambahan)* | Sejauh mana integrasi graf spasial **NAGAE** mampu menekan **autokorelasi spasial residual (*Moran's I*)** dibandingkan model tabular konvensional (*OLS*, *LightGBM*) dan model ekonometrika spasial (*SAR*)? | **Selaras Penuh** | **NB2** dan **NB3** secara eksplisit mengukur `Moran_I_Res` di setiap tabel benchmark untuk membuktikan bahwa NAGAE tidak hanya menaikkan $R^2$ / menurunkan RMSE, tetapi juga menyerap ketergantungan spasial yang gagal ditangkap model a-spasial. |
| **RQ4** *(Tambahan)* | Bagaimana **transparansi keputusan (*Explainable AI*)** pada model *deep learning* spasial dalam memisahkan kontribusi **fitur internal wilayah ($X$)** vs **efek ketetanggaan spasial ($Z$)**? | **Selaras Penuh** | Ketiga notebook menjalankan **XAI Intrinsik** (*Autograd Jacobian*, *Gating Ratio* $g_X$ vs $g_Z$, *GATv2 Spatial Attention* $\alpha_{\text{self}}$ vs $\alpha_{\text{neigh}}$) dan **XAI Ekstrinsik** (*SHAP TreeExplainer* & *Permutation Importance*) untuk setiap dataset. |
| **RQ5** *(Tambahan)* | Apakah kerangka **NAGAE** dapat digeneralisasi dari data titik geografis ($k$-NN) ke **graf wilayah hibrida darat–selat–maritim** pada studi kasus **Tingkat Pengangguran Terbuka (TPT) Indonesia 2024–2025**? | **Selaras Penuh** | **NB3** memodelkan graf hibrida `514` Kab/Kota (`1,080` sisi darat, penyeberangan ASDP, dan jalur maritim PELNI) menggunakan `PyGNAGAEGATv2`, divalidasi dengan `5-Fold CV`, serta dilengkapi simulasi hentakan industri **Karawang–Bekasi**. |

---

# BAB I: PENDAHULUAN

## 1.1. Latar Belakang
Data tabular merupakan format data yang paling banyak dijumpai dalam analisis sosial-ekonomi, properti, transportasi, hingga kebencanaan. Secara historis, model berbasis pohon keputusan (*Gradient Boosted Decision Trees* seperti `LightGBM`, `XGBoost`, dan `Random Forest`) mendominasi pemodelan data tabular karena kemampuannya menangkap batas keputusan non-linear secara cepat. Namun, ketika data tabular memiliki dimensi geografis atau spasial (*spatial tabular data*)—seperti harga rumah antar-blok kota, tingkat kecelakaan antar-ruas jalan, atau Tingkat Pengangguran Terbuka (TPT) antar-kabupaten/kota—pendekatan tabular konvensional memperlakukan setiap baris sebagai observasi yang saling independen (*independent and identically distributed / i.i.d.*).

Asumsi independensi tersebut melanggar **Hukum Pertama Geografi Tobler** (*"everything is related to everything else, but near things are more related than distant things"*). Akibatnya, model tabular murni menyisakan autokorelasi spasial yang tinggi pada residual (*Moran's I* tinggi) dan memiliki kelemahan fundamental dalam analisis kebijakan: **ketidakmampuan memprediksi efek rambatan (*spatial spillover*)**. Jika terjadi guncangan ekonomi atau bencana pada satu titik/wilayah episentrum, model a-spasial akan memprediksi perubahan sebesar nol pada seluruh wilayah tetangga di sekitarnya.

Di sisi lain, *deep learning* berbasis graf (*Graph Neural Networks* / GNN) seperti *Graph Attention Networks v2* (`GATv2`) mampu memodelkan relasi ketetanggaan secara dinamis, tetapi GNN standar sering kali kalah bersaing dari sisi akurasi fitur tabular maupun efisiensi memori pada dataset berskala jutaan baris, serta bersifat *black-box*. Untuk menjembatani kesenjangan tersebut, penelitian ini mengembangkan arsitektur **NAGAE (*Neighborhood-Aware Graph Autoencoder*)** dengan pendekatan dua tahap (*two-stage decoupled learning*): Stage 1 mempelajari representasi laten spasial berbobot jarak secara *self-supervised*, dan Stage 2 menggabungkan fitur tabular asli dengan vektor laten spasial melalui *decoder* *deep learning* yang akurat sekaligus dapat dijelaskan (*explainable*), termasuk penyematan *Periodic (Fourier) Embeddings* untuk tugas klasifikasi serta integrasi XAI intrinsik dan ekstrinsik.

## 1.2. Rumusan Masalah
Berdasarkan latar belakang di atas, rumusan masalah dalam penelitian ini adalah:
1. **RQ1:** Bagaimana merancang dan mengevaluasi arsitektur *deep learning* (**NAGAE**) untuk tugas **prediksi (regresi) dan klasifikasi** pada data tabular spasial skala kecil hingga masif agar mampu bersaing dan mengungguli model *tabular* konvensional (`LightGBM`, `XGBoost`, `MLP`)?
2. **RQ2:** Apakah dampak **hentakan (*shock*)** pada suatu titik atau wilayah episentrum dapat diprediksi perambatannya ke **wilayah tetangga sekitarnya**—baik pada perubahan nilai prediksi/peluang maupun perubahan variabel lainnya—menggunakan model NAGAE?
3. **RQ3:** Sejauh mana representasi graf spasial pada NAGAE dapat menurunkan **autokorelasi spasial residual (*Moran's I*)** dibandingkan model a-spasial dan model ekonometrika spasial klasik (*SAR / Spatial Lag*)?
4. **RQ4:** Bagaimana menguraikan kontribusi fitur internal wilayah vs efek rambatan spasial melalui kombinasi **Explainable AI (XAI) Intrinsik** (*Autograd Jacobian*, *Gating Ratio*, *GATv2 Attention*) dan **Ekstrinsik** (*SHAP* & *Permutation Importance*)?
5. **RQ5:** Bagaimana performa dan interpretasi kebijakan arsitektur **PyG GATv2 NAGAE** ketika diterapkan pada graf hibrida darat–selat–maritim (`514` Kabupaten/Kota Indonesia) untuk memodelkan dan mengklasifikasikan zona rawan **TPT 2024 dan 2025**?

## 1.3. Tujuan Penelitian
1. Membangun arsitektur *deep learning* dua tahap **NAGAE** (`ScalableNAGAEGATv2` untuk data titik skala besar dan `PyGNAGAEGATv2` untuk graf wilayah poligon) beserta *decoder* klasifikasi (`ExplainableNAGAEDecoderClf`) dan regresi (`ExplainableNAGAEDecoder`).
2. Membandingkan performa prediksi, klasifikasi, dan eliminasi autokorelasi spasial residual (*Moran's I*) terhadap model a-spasial (`OLS`, `Ridge`, `LogisticRegression`, `Random Forest`, `XGBoost`, `LightGBM`), ekonometrika spasial (`SAR`), *deep tabular* (`FT-Transformer`, `NODE`, `TabPFN`), dan GNN (`H2GCN`, `GPRGNN`, `APPNP`, `IDGL`).
3. Membuktikan dan memformulasikan mekanisme prediksi **efek hentakan (*spatial spillover*)** dari satu titik episentrum ke tetangga terdekatnya (beserta perubahan variabel penyerta melalui rekonstruksi Autoencoder).
4. Menyediakan analisis transparansi model dua lapis (XAI Intrinsik + Ekstrinsik) pada seluruh dataset uji dan studi kasus nasional **TPT Indonesia 2024–2025**.

## 1.4. Batasan Masalah
1. Penelitian menggunakan dataset spasial publik lintas domain (titik koordinat, zona mobilitas, dan poligon wilayah `514` Kab/Kota Indonesia `2024–2025` serta `3,085` *US Counties*).
2. Konstruksi graf pada dataset titik dibatasi pada $k = 8$ tetangga terdekat (*KDTree Euclidean/Geographic distance*) dengan pembobotan jarak invers, sedangkan graf Indonesia menggunakan matriks ketetanggaan hibrida (`1,080` sisi darat, selat ASDP, dan maritim PELNI).
3. Simulasi hentakan bersifat *counterfactual* jangka pendek (`-2.0` standar deviasi pada fitur utama episentrum) untuk menguji sensitivitas perambatan spasial model.

## 1.5. Manfaat Penelitian
* **Teoretis:** Memberikan kontribusi kerangka penggabungan *self-supervised graph representation learning* (`GATv2`) dengan *explainable tabular deep learning* (*Fourier embeddings* + *Sigmoid gating*) beserta formulasi rekonstruksi dampak tetangga.
* **Praktis:** Menyediakan perangkat analisis dan simulasi kebijakan berbasis wilayah bagi pengambil keputusan (misalnya memetakan rambatan guncangan sektor industri di Karawang–Bekasi terhadap tingkat pengangguran wilayah penyangga di Jawa Barat dan Jabodetabek).

---

# BAB II: TINJAUAN PUSTAKA

## 2.1. Data Tabular Spasial dan Ekonometrika Spasial
Data tabular spasial dicirikan oleh adanya ketergantungan spasial (*spatial dependence*) dan heterogenitas spasial (*spatial heterogeneity*). Dalam ekonometrika spasial (Anselin, 1988; LeSage & Pace, 2009), model *Spatial Autoregressive* (**SAR / Spatial Lag**) memodelkan keterkaitan antar-lokasi melalui matriks pembobot spasial $W$:

$$y = \rho W y + X \beta + \varepsilon$$

di mana $\rho$ mengukur intensitas rambatan antar-tetangga. Keberhasilan suatu model dalam menangkap struktur spasial diukur melalui **Indeks Moran's I pada Residual**: jika residual model masih memiliki nilai Moran's I yang tinggi dan signifikan, berarti model tersebut belum mampu mengekstrak informasi spasial secara tuntas.

## 2.2. *Graph Neural Networks* dan *GATv2*
*Graph Neural Networks* (GNN) memperluas konsep pembelajaran mendalam ke struktur graf non-Euclidean. *Graph Attention Network* versi 2 (**GATv2**) yang diperkenalkan oleh Brody et al. (2022) memperbaiki keterbatasan *static attention* pada GAT asli dengan menerapkan transformasi linear setelah fungsi aktivasi *LeakyReLU*, sehingga menghasilkan **dynamic attention** yang lebih ekspresif untuk menangkap bobot interaksi yang berbeda antara satu lokasi dengan tetangga-tetangganya.

## 2.3. *Graph Autoencoder* (GAE)
*Graph Autoencoder* (Kipf & Welling, 2016) merupakan kerangka *self-supervised learning* pada graf yang terdiri dari *encoder* (memetakan fitur node dan struktur graf ke ruang laten berdimensi rendah $Z$) dan *decoder* (merekonstruksi kembali struktur graf atau matriks fitur node $\hat{X}$). Pendekatan ini memungkinkan ekstraksi representasi spasial tanpa risiko *overfitting* terhadap label target tertentu.

## 2.4. *Deep Learning* untuk Data Tabular
Penelitian mutakhir menunjukkan bahwa jaringan saraf standar (MLP) sering tertinggal dari *tree-based models* (`LightGBM`) pada fitur numerik kontinu karena bias spektral terhadap fungsi mulus. Gorishniy et al. (2022) membuktikan bahwa penambahan **Periodic (Fourier) Numerical Embeddings** ($\sin / \cos(2\pi \cdot w \cdot x)$) sebelum blok residual memungkinkan arsitektur *deep learning* menangkap batas keputusan tajam dan menyamai atau melampaui GBDT. Selain itu, mekanisme modulasi seperti **FiLM** (Perez et al., 2018), **Feature Tokenizer Transformer** (Gorishniy et al., 2021), **NODE** (Popov et al., 2020), dan **TabPFN** (Hollmann et al., 2023) menjadi pembanding penting dalam riset tabular modern.

## 2.5. *Explainable AI* (XAI) Intrinsik dan Ekstrinsik
Untuk menjamin akuntabilitas ilmiah, metode interpretasi dibagi menjadi dua kategori:
1. **XAI Intrinsik:** Mekanisme yang tertanam langsung di dalam arsitektur model, seperti bobot gerbang *Sigmoid* ($g_X, g_Z$), bobot atensi graf ($\alpha_{ij}$), dan turunan parsial *Autograd Jacobian* ($\lvert \partial \hat{X} / \partial Z \rvert$).
2. **XAI Ekstrinsik (*Post-Hoc*):** Metode agnostik/eksternal yang mengevaluasi model setelah dilatih, terutama **SHAP (*SHapley Additive exPlanations*)** berbasis teori permainan kooperatif (Lundberg & Lee, 2017) serta **Permutation Feature Importance** (Fisher et al., 2019).

## 2.6. Posisi Penelitian (*State-of-the-Art*)
Berbeda dari GNN konvensional yang melatih *encoder–predictor* secara *end-to-end* (rentan *over-smoothing* dan sulit diskalakan ke `1M+` titik) maupun GBDT yang mengabaikan rambatan spasial, **NAGAE** menggabungkan: (1) *mini-batch GATv2 autoencoder* berbobot jarak yang skalabel, (2) *decoder* *deep learning* dengan *Periodic Embeddings* dan *Sigmoid Gating*, (3) audit XAI intrinsik + ekstrinsik (SHAP & Permutation) pada setiap dataset, serta (4) protokol simulasi hentakan wilayah hingga tingkat perubahan variabel penyerta di tetangga.

---

# BAB III: METODOLOGI PENELITIAN

## 3.1. Alur Penelitian
Penelitian dilaksanakan dalam lima fase terpadu pada tiga modul eksperimen (*Notebook 1: Klasifikasi*, *Notebook 2: Regresi & Benchmark 21 Model*, dan *Notebook 3: Studi Kasus Nasional TPT 2024–2025*):
1. Akuisisi & prapemrosesan data lintas skala (`514` hingga `1,458,644` baris) dengan pemisahan *train–test* ketat (**anti-leakage**).
2. Konstruksi graf spasial ($k$-NN berbobot jarak invers untuk data titik/zona, serta graf hibrida darat–selat–maritim untuk Indonesia).
3. Pelatihan Stage 1 (*Self-Supervised Graph Autoencoder*: `ScalableNAGAEGATv2` dan `PyGNAGAEGATv2`) untuk menghasilkan embedding laten $Z \in \mathbb{R}^{N \times 16}$.
4. Pelatihan Stage 2 (*Fusion & Prediction*) menggunakan `ExplainableNAGAEDecoderClf`, `ExplainableNAGAEDecoder`, kombinasi `NAGAE + LightGBM` / `NAGAE + Ridge`, serta seluruh model pembanding.
5. Evaluasi metrik (`5-Fold CV`, *Moran's I Residual*, `Optuna` HPO), audit XAI Intrinsik + Ekstrinsik, dan simulasi hentakan lokal.

## 3.2. Dataset dan Cakupan Eksperimen
* **Track Klasifikasi Spasial (Notebook 1 — 7 Dataset):** `California Spatial (20.6K)`, `USGS Earthquakes (~9.6K)`, `Miami Spatial (13.9K)`, `US Accidents Spatial (1M)`, `King County Seattle (21.6K)`, `US Counties Unemployment (3,085 Wilayah)`, dan `TPT Indonesia (514 Kab/Kota)`.
* **Track Regresi Spasial Benchmark (Notebook 2 — 9 Dataset):** `NYC Yellow Taxi (1M)`, `OpenML NYC Green (581K)`, `US Accidents (1M)`, `HF NYC Taxi (1.45M)`, `California Housing (20.6K)`, `Miami Housing (13.9K)`, `King County Seattle (21.6K)`, `French DVF (1M)`, dan `US Counties Unemployment (3,085 Wilayah)`.
* **Studi Kasus Nasional TPT Indonesia (Notebook 3):** `514` Kabupaten/Kota di Indonesia tahun **`2024` dan `2025`** dengan 15 indikator APBD, PDRB ADHK, LPE, struktur ekonomi primer–sekunder–tersier, TPAK, infrastruktur jalan, industri manufaktur, dan konektivitas (`tabular.csv` + `peta_kabupaten_simplify_514.geojson` + `08_matriks_relasi_ketetanggaan_hibrida.csv`).

## 3.3. Prapemrosesan Anti-Leakage dan Konstruksi Graf
* `StandardScaler` hanya di-*fit* pada indeks data latih (`tr_idx`).
* Untuk data titik, graf dibentuk via `KDTree(coords)` dengan $k = 8$ tetangga terdekat dan bobot jarak invers ternormalisasi $\tilde{w}_{ij} = w_{ij} / \sum_m w_{im}$.
* *Spatial lag target* ($Wy_i$) hanya mengagregasi tetangga yang berada di dalam `tr_mask` agar tidak terjadi kebocoran label data uji.
* Untuk data zona NYC (`PULocationID`), koordinat geografis dipetakan melalui `taxi_zone_lookup.csv`.

## 3.4. Desain Arsitektur Deep Learning NAGAE
1. **Stage 1 (`ScalableNAGAEGATv2` & `PyGNAGAEGATv2`):**
   - `ScalableNAGAEGATv2`: Proyeksi `W_s, W_t, W_v` (`Linear(p, 16)` dalam 4 *attention heads*), skor atensi *LeakyReLU* + bias logaritmik bobot jarak $\ln(\tilde{w}_{ij})$, agregasi `ELU` menghasilkan $Z \in \mathbb{R}^{B \times 16}$, serta *decoder* rekonstruksi `Linear(16, 64) -> GELU -> Linear(64, p)`.
   - `PyGNAGAEGATv2`: `GATv2Conv(p, 16, heads=2)` (`hidden=32`) $\rightarrow$ `ELU` $\rightarrow$ `GATv2Conv(32, 16, heads=1)` $\rightarrow$ `rec` (`Linear(16, 32) -> GELU -> Linear(32, p)`).
2. **Stage 2 Regresi & TPT (`ExplainableNAGAEDecoder`):**
   - Gerbang *Sigmoid* (`Linear(p+d, p+d)`) $\rightarrow$ blok residual `Linear(p+d, H) -> GELU -> Dropout(0.1) -> Linear(H, p+d)` (`H=64/128`) $\rightarrow$ `LayerNorm` $\rightarrow$ *dual head* (`w_out + w_skip`).
3. **Stage 2 Klasifikasi (`ExplainableNAGAEDecoderClf`):**
   - Gerbang *Sigmoid* $\rightarrow$ **Periodic (Fourier) Embeddings** (`n_bins=8`) + proyeksi linear `128` $\rightarrow$ **2-Block Pre-Norm Residual** (`128 -> 256 -> 128`) $\rightarrow$ `w_out + w_skip` dengan `BCEWithLogitsLoss` dan `CosineAnnealingLR`.

## 3.5. Skenario Evaluasi dan Metrik
* **Klasifikasi:** *5-Fold Stratified Cross-Validation* dengan metrik `Accuracy`, `ROC-AUC`, `Macro F1`, `Weighted F1`, `Precision`, `Recall`, `Log-Loss`, dan `Waktu (s)`.
* **Regresi & TPT:** Hold-out `80/20` & `5-Fold Cross-Validation` dengan metrik $R^2$, `RMSE`, `MAE`, dan `Moran's I Residual` untuk menguji hilangnya autokorelasi spasial sisaan.

## 3.6. Kerangka XAI Intrinsik, Ekstrinsik, dan Simulasi Hentakan Episentrum
1. **XAI:** Mengukur 3 metrik intrinsik (*Autograd Jacobian*, *Gating Ratio* $g_X$ vs $g_Z$, *GATv2 Neighbor Attention* %) dan 2 metrik ekstrinsik (*SHAP TreeExplainer* + *Permutation Importance*) pada setiap dataset.
2. **Simulasi Hentakan Wilayah:**
   - Memberikan perturbasi `-2.0` std pada fitur utama episentrum $i_0$, lalu menghitung ulang embedding Stage 1 ($Z'_j$) dan prediksi Stage 2 pada 8 tetangga terdekat serta peta *zoom-in* geografis.
   - Menghitung **perubahan peluang ($\Delta P$)** / **perubahan prediksi ($\Delta \hat{y}$)** dibandingkan baseline a-spasial (`0.0000`), sekaligus mengekstrak **perubahan variabel lain di tetangga ($\Delta \hat{X}_{j, f}$)** melalui rekonstruksi Stage 1 Autoencoder (`rec_mlp` / `rec`).
