# Dokumentasi Lengkap Pemodelan NAGAE, Arsitektur Layer Deep Learning, Pembentukan Data, dan Metode Pembanding

Dokumen ini menjelaskan secara terstruktur seluruh alur kerja pemodelan pada folder **`revisi 03`** (mencakup **Notebook 1: Klasifikasi Spasial**, **Notebook 2: Regresi Spasial Benchmark**, dan **Notebook 3: Analisis Spasial TPT Indonesia**), mulai dari pembentukan data, konstruksi graf, rincian setiap *layer* dan *hidden layer* pada arsitektur **NAGAE (*Neighborhood-Aware Graph Autoencoder*)**, metode pembanding (*tabular*, ekonometrika spasial, dan GNN), modul XAI, hingga **rumusan matematis simulasi hentakan wilayah**.

---

## 1. Alur Besar Pemodelan (`Two-Stage Decoupled Learning`)

NAGAE memisahkan proses pembelajaran menjadi **dua tahap utama** agar representasi ketetanggaan spasial dapat dipelajari secara *self-supervised* tanpa bergantung langsung pada label, kemudian digabungkan (*fused*) dengan fitur tabular asli untuk tugas klasifikasi, regresi, maupun simulasi kebijakan.

```mermaid
flowchart LR
    RAW["Data Mentah (Titik k-NN / Zona / Poligon 514 Kab-Kota)"] --> PREP["Preprocessing & Split 80/20 atau 5-Fold CV (Anti-Leakage)"]
    PREP --> GRAPH["Konstruksi Graf Spasial (k-NN Distance / Graf Hibrida Darat-Laut)"]
    PREP --> X["Matriks Fitur Tabular Ternormalisasi X (N x p)"]

    X --> ENC["Stage 1: NAGAE Encoder (ScalableNAGAEGATv2 / PyGNAGAEGATv2)"]
    GRAPH --> ENC
    ENC --> Z["Latent Spatial Embedding Z (N x 16)"]
    ENC --> REC["Decoder Rekonstruksi (Hidden: 64 atau 32) -> X_hat"]

    X --> FUSE["Penggabungan Fitur-Spasial [X, Z] (N x (p + 16))"]
    Z --> FUSE

    FUSE --> DL_REG["Stage 2 Regresi: ExplainableNAGAEDecoder (Gating + ResMLP)"]
    FUSE --> DL_CLF["Stage 2 Klasifikasi: ExplainableNAGAEDecoderClf (Gating + Fourier + 2-ResBlock)"]
    FUSE --> TREE["Kombinasi Klasik: NAGAE + LightGBM / NAGAE + Ridge"]
```

---

## 2. Pembentukan Data & Konstruksi Graf Spasial

Setiap jenis dataset melewati tahapan prapemrosesan yang dirancang untuk **mencegah kebocoran data (*zero data leakage*)**:

### A. Pembentukan Data Titik Spasial (*Point-Based k-NN*: Notebook 1 & 2)
Berlaku untuk dataset titik seperti `California Housing`, `Miami Housing`, `King County Seattle`, `USGS Earthquakes`, `US Accidents 1M`, `HF Taxi 1.45M`, dan `French DVF 1M`:
1. **Pembagian Data (*Train/Test Split* & *Cross-Validation*):**
   - Data dibagi menjadi *train* dan *test* (`80/20` atau `5-Fold StratifiedKFold` / `KFold`).
   - `StandardScaler` di-*fit* **hanya pada data latih (`tr_idx`)**, lalu diterapkan ke seluruh dataset (`X_all_sc`).
2. **Konstruksi Graf Tetangga ($k$-NN):**
   - Menggunakan `scipy.spatial.KDTree(coords)` pada koordinat $(lat, lon)$ untuk mencari **$k = 8$ tetangga terdekat** (`k=9` lalu kolom indeks diri sendiri dihilangkan sehingga `neigh_idx` berukuran $N \times 8$).
3. **Pembobotan Jarak Invers (*Inverse Distance Weighting*):**

$$w_{ij} = \frac{1}{d_{ij} + 10^{-5}}, \qquad \tilde{w}_{ij} = \frac{w_{ij}}{\sum_{m=1}^{8} w_{im}}$$

   Bobot $\tilde{w}_{ij}$ memastikan tetangga yang secara geografis lebih dekat memiliki pengaruh atensi lebih besar.
4. **Pembentukan *Spatial Lag Target* ($Wy$) Tanpa Kebocoran Label Uji:**
   - Pada saat menghitung rata-rata target tetangga $Wy_i$, hanya node tetangga yang termasuk dalam **`tr_mask` (data latih)** yang diikutsertakan:

$$Wy_i = \frac{\sum_{j \in \mathcal{N}(i)} \tilde{w}_{ij} \cdot \mathbb{I}(j \in \text{train}) \cdot y_j}{\sum_{j \in \mathcal{N}(i)} \tilde{w}_{ij} \cdot \mathbb{I}(j \in \text{train})}$$

   - Jika suatu node tidak memiliki tetangga latih sama sekali, nilainya diisi rata-rata label latih.

### B. Pembentukan Data Zona (`NYC Yellow 1M`, `NYC Green 581K`)
- Menggunakan ID zona (`PULocationID`) untuk menghitung agregat spasial zona (*spatial lag* target per zona pada data latih) serta memetakan `PULocationID` ke koordinat geografis Borough/Zone NYC (`taxi_zone_lookup.csv`) untuk visualisasi peta **Longitude & Latitude**.
- Fitur tabular zona + spatial lag diproses menggunakan `SubTabAutoencoder` untuk menghasilkan *embedding* laten $Z \in \mathbb{R}^{N \times 16}$.

### C. Pembentukan Data Poligon Wilayah (`TPT Indonesia 514 Kab/Kota` & `US Counties 3.085 Wilayah`)
1. **Graf Hibrida Indonesia (`514` Node, `1.080` Sisi):**
   - Dibangun dari file `08_matriks_relasi_ketetanggaan_hibrida.csv` yang menggabungkan konektivitas darat (*Queen Contiguity*), penyeberangan selat (ASDP), dan jalur maritim (PELNI / Tol Laut).
   - Matriks ketetanggaan dikonversi menjadi graf tak-berarah `edge_index` berukuran $(2 \times 2160)$ untuk `PyTorch Geometric`.
2. **Fitur & Target TPT 2024 dan TPT 2025 (`tabular.csv`):**
   - Target dihitung sebagai rata-rata TPT laki-laki dan perempuan:

$$\text{TPT}_t = 0.5 \times (\text{TPT}_{\text{laki}, t} + \text{TPT}_{\text{perempuan}, t}), \qquad t \in \{2024, 2025\}$$

   - Terdiri dari **15 fitur ekonomi & infrastruktur**: `apbd_pajak_daerah_2024`, `apbd_transfer_pusat_2024`, `apbd_belanja_modal_2024`, `apbd_belanja_bansos_2024`, `pdrb_adhk_t`, `lpe_adhk_t`, `pdrb_primer_t`, `pdrb_sekunder_t`, `pdrb_tersier_t`, `tpak_laki_t`, `tpak_perempuan_t`, `luas_wilayah_km2`, `panjang_jalan_total_km`, `jumlah_industri_manufaktur`, dan `titik_konektivitas_total`.
3. **Klasifikasi Wilayah (`Notebook 1` & `Notebook 3 Bagian 8B`):**
   - Target kontinu dibinerisasi menggunakan ambang median nasional (`1` = Wilayah Rawan Tinggi $\ge$ Median, `0` = Rendah $<$ Median).

---

## 3. Rincian Setiap Layer & Hidden Layer pada Deep Learning NAGAE

### 3.1. Stage 1 Encoder A: `ScalableNAGAEGATv2` (Notebook 1 & Notebook 2)
Dirancang agar mampu memproses graf berjuta-juta titik di GPU menggunakan *mini-batch neighborhood sampling* dan *Automatic Mixed Precision* (AMP).

| Urutan Layer | Nama Komponen | Spesifikasi Layer & Dimensi | Aktivasi / Fungsi | Penjelasan |
| :--- | :--- | :--- | :--- | :--- |
| **Input** | Center + Neighbor | `x_center`: `(B, p)`, `x_neigh`: `(B, 8, p)`, `w_neigh`: `(B, 8)` | — | Digabung dengan node pusat menjadi `x_all` `(B, 9, p)` dan `w_all` `(B, 9)` dengan bobot pusat `1.0`. |
| **Layer 1 (Proyeksi)** | `W_s`, `W_t`, `W_v` | `nn.Linear(p, 16, bias=False)` (`4 heads x 4 dim`) | — | Memproyeksikan fitur sumber ($h_s$), target/tetangga ($h_t$), dan nilai ($h_v$) ke ruang multi-head (`z_dim=16`). |
| **Layer 2 (Atensi)** | `att_vec` | Parameter terlatih `(1, 4, 1, 4)` | `LeakyReLU(0.2)` + `log(w)` + `Softmax` | Menghitung bobot atensi dinamis GATv2 berbobot jarak graf. |
| **Layer 3 (Latent)** | Agregasi Spasial | Penjumlahan tertimbang `sum(alpha * hv)` ke `(B, 16)` | `ELU` | Menghasilkan *spatial latent embedding* $Z \in \mathbb{R}^{B \times 16}$ serta rata-rata atensi untuk XAI. |
| **Hidden Decoder** | `rec_mlp[0]` | `nn.Linear(16, 64)` | `GELU` | **Hidden layer** berdimensi `64` untuk memperluas kembali representasi laten sebelum rekonstruksi. |
| **Output Rekonstruksi** | `rec_mlp[2]` | `nn.Linear(64, p)` | Linear | Menghasilkan $\hat{X} \in \mathbb{R}^{B \times p}$; dilatih dengan `MSE(X_hat, X_center)`, `AdamW(lr=0.0025)`, `CosineAnnealingLR`. |

Rumus skor atensi GATv2 berbobot jarak pada Layer 2:

$$e_{ij} = a^\top \text{LeakyReLU}(h_{s,i} + h_{t,j}) + \ln(\max(\tilde{w}_{ij}, 10^{-4})), \qquad \alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{m \in \mathcal{N}(i) \cup \{i\}} \exp(e_{im})}$$

---

### 3.2. Stage 1 Encoder B: `PyGNAGAEGATv2` (Notebook 3 — Graf Hibrida 514 Kab/Kota)
Menggunakan `torch_geometric.nn.GATv2Conv` secara *full-graph* di atas graf hibrida Indonesia (`514` node, `1.080` sisi).

| Urutan Layer | Nama Komponen | Spesifikasi Layer & Dimensi | Aktivasi | Penjelasan |
| :--- | :--- | :--- | :--- | :--- |
| **Hidden Layer Graf 1** | `gat1` | `GATv2Conv(p, 16, heads=2, concat=True)` | `ELU` | Menggabungkan 2 *attention heads* berdimensi 16 sehingga menghasilkan fitur graf **hidden berdimensi `32`**. |
| **Latent Layer Graf 2** | `gat2` | `GATv2Conv(32, 16, heads=1, concat=False)` | Linear | Mengompresi representasi tetangga darat-selat-maritim menjadi vektor laten $Z \in \mathbb{R}^{514 \times 16}$. |
| **Hidden Decoder** | `rec[0]` | `nn.Linear(16, 32)` | `GELU` | **Hidden layer** berdimensi `32` pada cabang rekonstruksi fitur wilayah. |
| **Output Rekonstruksi** | `rec[2]` | `nn.Linear(32, p)` | Linear | Merekonstruksi 15 indikator ekonomi wilayah $\hat{X}$; dilatih dengan `MSE(X_hat, X)` dan `AdamW(lr=0.005)`. |

---

### 3.3. Stage 2 Decoder A: `ExplainableNAGAEDecoder` untuk Regresi & TPT (Notebook 2 & 3)

| Urutan Layer | Nama Komponen | Spesifikasi Layer & Dimensi | Aktivasi / Norm | Penjelasan |
| :--- | :--- | :--- | :--- | :--- |
| **Layer 1 (Gating)** | `gating` | `nn.Linear(p+d, p+d)` | `Sigmoid` | Menghasilkan vektor bobot $g = [g_X, g_Z] \in (0, 1)^{p+d}$ untuk menimbang fitur internal vs efek spasial. |
| **Modulasi** | `xz_g` | `g * concat([X, Z])` | *Element-wise* | Menyaring sinyal fitur tabular dan laten spasial yang paling relevan. |
| **Hidden Residual Block** | `res` | `Linear(p+d, H)` $\rightarrow$ `Dropout(0.1)` $\rightarrow$ `Linear(H, p+d)` | `GELU` | **Hidden layer** berdimensi `H=64` (NB2) atau `H=128` (NB3 TPT) untuk menangkap interaksi non-linear. |
| **Normalisasi** | `ln` | `nn.LayerNorm(p+d)` pada `xz_g + res(xz_g)` | LayerNorm | Menstabilkan gradien dan distribusi aktivasi antar fitur ekonomi/spasial. |
| **Dual Output Head** | `w_out` + `w_skip` | `Linear(p+d, 1)` + `Linear(p+d, 1, bias=False)` | Linear | Di NB3 dilatih dengan `0.75 * MSE + 0.25 * SmoothL1Loss`. |

---

### 3.4. Stage 2 Decoder B: `ExplainableNAGAEDecoderClf` untuk Klasifikasi (Notebook 1)
Arsitektur decoder klasifikasi *deep learning* yang ditingkatkan dengan **Periodic (Fourier) Feature Embeddings** dan **2-Block Pre-Norm Residual** agar mampu mengungguli model *tree-based* (`LightGBM` / `XGBoost`) sekaligus mempertahankan interpretabilitas *gating*:

| Urutan Layer | Nama Komponen | Spesifikasi Layer & Dimensi | Aktivasi / Norm | Penjelasan |
| :--- | :--- | :--- | :--- | :--- |
| **Layer 1 (Gating)** | `gating` | `nn.Linear(dim, dim)` (`dim = p + d`) | `Sigmoid` | Menghasilkan gerbang penjelasan $g \in (0, 1)^{\text{dim}}$ dan sinyal termodulasi `xz_g = g * xz`. |
| **Layer 2 (Periodic Emb)** | `freq` + `periodic_proj` | `freq`: Parameter `(dim, 8)`, `Linear(dim * 16, 128)` | `sin/cos` + `SiLU` | Mengubah fitur numerik/spasial menjadi representasi frekuensi tinggi sehingga *neural network* mampu memodelkan batas keputusan tajam. |
| **Layer 3 (Linear Proj)** | `lin_proj` | `nn.Linear(dim, 128)` | Linear | Jalur proyeksi langsung yang dijumlahkan dengan *periodic embedding*. |
| **Hidden Residual Block 1** | `block1` | `LayerNorm(128)` $\rightarrow$ `Linear(128, 256)` $\rightarrow$ `Dropout(0.1)` $\rightarrow$ `Linear(256, 128)` | `GELU` | **Hidden layer ekspansi `256`** dengan koneksi residual $h \leftarrow h + \text{block1}(h)$. |
| **Hidden Residual Block 2** | `block2` | `LayerNorm(128)` $\rightarrow$ `Linear(128, 256)` $\rightarrow$ `Dropout(0.1)` $\rightarrow$ `Linear(256, 128)` | `GELU` | **Hidden layer ekspansi `256`** kedua untuk memperdalam pemisahan kelas non-linear. |
| **Output & Loss** | `ln_out` + `w_out` + `w_skip` | `LayerNorm(128)` $\rightarrow$ `Linear(128, 1)` + `Linear(dim, 1, bias=False)` | `BCEWithLogitsLoss` | Menghasilkan `logits`; peluang kelas $\hat{p} = \sigma(\text{logits})$. Dilatih dengan `AdamW(lr=0.003)` + `CosineAnnealingLR`. |

---

## 4. Penjelasan Metode Pembanding Lainnya

* **Klasik & Ekonometrika Spasial:** `OLS` (`LinearRegression`), `Ridge`, `LogisticRegression`, dan **`SAR (Spatial Lag)`** (estimasi 2-tahap bergaya *Kelejian-Prucha* tanpa kebocoran label uji).
* ***Ensemble Tree* & Kombinasi:** `Random Forest`, `XGBoost`, `LightGBM` (a-spasial murni), serta **`NAGAE + LightGBM`** dan **`NAGAE + Ridge`** yang memanfaatkan $[X, Z]$ dari Stage 1.
* **Deep Tabular & GNN Baselines (Notebook 2):** `PyTorchMLPBinaryClassifier`, `TabularDeepMLP`, `LightweightFTTransformer`, `NODERegressor`, `RealMLPTabular`, `TabPFNInContextRegressor`, `SubTabAutoencoder`, `GraphMAEAutoencoder`, `H2GCNMiniBatch`, `GPRGNNMiniBatch`, `APPNPMiniBatch`, dan `IDGLMiniBatch`.
* **Varian Fusion Decoder Lainnya (Notebook 2):** `CrossAttentionSpatialTabularDecoder`, `BilinearTensorFusionDecoder`, dan `FiLMSpatialDecoder`.

---

## 5. Metode XAI (Intrinsik & Ekstrinsik)

1. **XAI Intrinsik:**
   - **Autograd Jacobian** ($\lvert \partial \hat{X} / \partial Z \rvert$): mengukur sensitivitas dimensi laten $Z$ terhadap rekonstruksi fitur $X$.
   - **Gating Ratio** ($g_X$ vs $g_Z$): bobot gerbang *Sigmoid* internal Stage 2 untuk fitur lokal vs efek tetangga.
   - **GATv2 Spatial Attention** ($\alpha_{\text{self}}$ vs $\alpha_{\text{neigh}}$): porsi atensi Stage 1 ke tetangga vs diri sendiri.
2. **XAI Ekstrinsik:**
   - **SHAP (`shap.TreeExplainer`):** kontribusi aditif $\phi_j$, rasio `SHAP_X_%` vs `SHAP_Z_%`, dan penjelasan lokal tiap titik random.
   - **Permutation Importance:** penurunan `ROC-AUC` atau kenaikan `RMSE` saat fitur $X_j$ maupun blok `Spatial_Z_Block` diacak.

---

## 6. Perhitungan & Rumusan Matematis Hentakan Episentrum terhadap Tetangga Sekitar (*Spatial Spillover*)

Simulasi hentakan lokal mengukur bagaimana perubahan pada **satu titik/wilayah episentrum ($i_0$)** merambat ke **8 tetangga terdekat** dan titik-titik di sekitarnya.

### Langkah 1 — Perturbasi pada Titik Episentrum ($i_0$)
Fitur utama pada node episentrum $i_0$ diubah sebesar $\Delta_{\text{shock}}$ (default `-2.0` standar deviasi):

$$X'_{i_0, 0} = X_{i_0, 0} + \Delta_{\text{shock}}, \qquad X'_{j, \cdot} = X_{j, \cdot} \quad (\forall j \neq i_0)$$

### Langkah 2 — Propagasi Graf & Pembaruan Embedding Laten Tetangga ($Z'_j$)
Karena node tetangga $j \in \mathcal{N}(i_0)$ terhubung ke $i_0$ dalam graf (`neigh_idx` atau `edge_index`), Stage 1 Encoder (`ScalableNAGAEGATv2` / `PyGNAGAEGATv2`) menghitung ulang skor atensi $\alpha'_{j, m}$ dan embedding laten spasial tetangga:

$$Z'_j = \text{ELU}\left(\sum_{m \in \mathcal{N}(j) \cup \{j\}} \alpha'_{j, m} \cdot h_{v, m}(X'_m)\right)$$

Akibatnya, **meskipun fitur lokal tetangga $X_j$ tidak diubah ($X'_j = X_j$)**, vektor laten spasial tetangga tetap berubah ($Z'_j \neq Z_j$).

### Langkah 3 — Pembaruan *Spatial Lag* & Prediksi Stage 2 ($\Delta P_j$ / $\Delta \hat{y}_j$)
Jika *spatial lag* target ($Wy$) ikut diperbarui akibat guncangan di episentrum:

$$Wy'_j = Wy_j + 0.25 \cdot \Delta_{\text{shock}} \cdot \sigma_y \quad (j \in \mathcal{N}(i_0))$$

maka Stage 2 Decoder menghitung selisih prediksi sebelum dan sesudah hentakan:
* **Untuk Klasifikasi (Perubahan Peluang):**

$$\Delta P_j = \sigma\left(\text{Decoder}(X_j, Z'_j)\right) - \sigma\left(\text{Decoder}(X_j, Z_j)\right)$$

* **Untuk Regresi / TPT (Perubahan Nilai Prediksi):**

$$\Delta \hat{y}_j = \text{Decoder}(X_j, Z'_j) - \text{Decoder}(X_j, Z_j)$$

* **Peluruhan Spasial untuk Titik Sekitar di *Zoom Window*:** Untuk titik sekitar $k$ di luar 8 tetangga langsung pada peta *zoom-in*, intensitas dampak dimodelkan meluruh secara eksponensial terhadap jarak dari episentrum $d(k, i_0)$:

$$\lvert \Delta_k \rvert = \overline{\lvert \Delta_{\mathcal{N}} \rvert} \cdot \exp\left(-\frac{d(k, i_0)}{2 \cdot d_{\text{med}}}\right)$$

* **Kontras dengan Model A-Spasial (`LightGBM` / `XGBoost` murni):** Karena tidak memiliki graf tetangga, untuk seluruh $j \neq i_0$ berlaku:

$$\Delta P_j^{\text{a-spasial}} = 0, \qquad \Delta \hat{y}_j^{\text{a-spasial}} = 0$$

### Langkah 4 — Perubahan Variabel Lain di Wilayah Tetangga ($\Delta \hat{X}_{j, f}$)
Karena NAGAE adalah **Autoencoder** dengan decoder rekonstruksi Stage 1 (`rec_mlp` atau `rec`), perubahan embedding laten $Z_j \rightarrow Z'_j$ memungkinkan kita mengukur dampak tidak langsung pada **seluruh variabel lain ($f \in \{1, \dots, p\}$)** di wilayah tetangga:

$$\Delta \hat{X}_{j, f} = \hat{X}_{j, f}(Z'_j) - \hat{X}_{j, f}(Z_j)$$

Rata-rata perubahan tiap variabel di 8 tetangga ($\overline{\Delta \hat{X}_f}$) dirangkum dalam tabel `*_Simulasi_Perubahan_Variabel.csv` dan divisualisasikan pada **Panel 3** grafik simulasi untuk menunjukkan variabel mana yang ikut **meningkat ($\uparrow$)** atau **menurun ($\downarrow$)** akibat perubahan episentrum.


---

## 7. Preview Dataset Awal, Dataset Input Model, dan Dataset Output (Semua Dataset & Semua Model)

Bagian ini merangkum transformasi data dari **Dataset Awal (Mentah)** $\rightarrow$ **Dataset Input per Model** $\rightarrow$ **Dataset Output (Prediksi, Evaluasi, XAI, & Simulasi)** untuk seluruh dataset pada Notebook 1, 2, dan 3.

### 7.1. Preview Dataset Awal (*Raw Dataset*) — Semua Dataset (NB1, NB2, & NB3)

| Notebook | Dataset | Jumlah Baris ($N$) | Fitur Utama ($p$) | Kolom Koordinat / Graf | Target Awal |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **NB 1 (Klasifikasi)** | `California Spatial Clf` | `20,634` | `6` (`MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`) | `Latitude`, `Longitude` | Biner (`price_above_median`: `0/1`) |
| **NB 1 (Klasifikasi)** | `USGS Global Earthquakes` | `~9,600` | `5` (`depth`, `nst`, `gap`, `dmin`, `rms`) | `latitude`, `longitude` | Biner (`mag >= 2.5`: `0/1`) |
| **NB 1 (Klasifikasi)** | `Miami Housing 2016 Clf` | `13,932` | `11` (`LND_SQFOOT`, `TOT_LVG_AREA`, `SPEC_FEAT_VAL`, `RAIL_DIST`, `OCEAN_DIST`, `WATER_DIST`, `CNTR_DIST`, `SUBCNTR_DI`, `HWY_DIST`, `age`, `month_sold`) | `LATITUDE`, `LONGITUDE` | Biner (`SALEPRC > median`: `0/1`) |
| **NB 1 (Klasifikasi)** | `US Accidents Spatial Clf` | `1,000,000` | `9` (`Distance(mi)`, `Temperature(F)`, `Humidity(%)`, `Pressure(in)`, `Visibility(mi)`, `Wind_Speed(mph)`, `Junction`, `Traffic_Signal`, `Crossing`) | `Start_Lat`, `Start_Lng` | Biner (`Severity >= 3`: `0/1`) |
| **NB 1 (Klasifikasi)** | `King County Seattle Clf` | `21,613` | `10` (`bedrooms`, `bathrooms`, `sqft_living`, `sqft_lot`, `floors`, `waterfront`, `view`, `condition`, `grade`, `yr_built`) | `lat`, `long` | Biner (`price > median`: `0/1`) |
| **NB 1 (Klasifikasi)** | `US Counties Unemployment Clf` | `3,085` | `8` (`RD90`, `PS90`, `DV90`, `HR90`, `UE80`, `RD80`, `PO90`, `SOUTH`) | Centroid Poligon (`lat, lon`) | Biner (`UE90 > median`: `0/1`) |
| **NB 1 (Klasifikasi)** | `TPT Indonesia 514 Clf (Wilayah)` | `514` | `12` (APBD, PDRB ADHK, LPE, TPAK, manufaktur, konektivitas `2024`) | Centroid Poligon 514 Kab/Kota | Biner (`tpt_2024 > median`: `0/1`) |
| **NB 2 (Regresi)** | `NYC Yellow Taxi 1M` | `1,000,000` | `9` (`passenger_count`, `trip_distance`, `trip_duration_min`, `pickup_hour`, `pickup_dayofweek`, `extra`, `mta_tax`, `tolls_amount`, `DOLocationID`) | Zona `PULocationID` $\rightarrow$ Borough `(lat, lon)` | Kontinu (`log_fare`) |
| **NB 2 (Regresi)** | `OpenML NYC Green 581K` | `581,835` | `11` (`VendorID`, `RatecodeID`, `passenger_count`, `extra`, `mta_tax`, `tolls_amount`, `total_amount`, `trip_type`, `pickup_hour`, `dropoff_hour`, `DOLocationID`) | Zona `PULocationID` $\rightarrow$ Borough `(lat, lon)` | Kontinu (`tip_amount`) |
| **NB 2 (Regresi)** | `US Accidents 1M` | `1,000,000` | `9` (cuaca & infrastruktur jalan) | `Start_Lat`, `Start_Lng` | Kontinu (`Severity`) |
| **NB 2 (Regresi)** | `HF Daniela-C/nyc_taxi 1.45M` | `1,458,644` | `5` (`vendor_id`, `passenger_count`, `hour`, `dayofweek`, `est_dist_km`) | `pickup_latitude`, `pickup_longitude` | Kontinu (`log_trip_duration`) |
| **NB 2 (Regresi)** | `California Housing` | `20,640` | `6` (`MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`) | `Latitude`, `Longitude` | Kontinu (`MedHouseVal`) |
| **NB 2 (Regresi)** | `Miami Housing 2016` | `13,932` | `11` (luas tanah/bangunan, jarak laut/rel/pusat, umur) | `LATITUDE`, `LONGITUDE` | Kontinu (`log_SALEPRC`) |
| **NB 2 (Regresi)** | `King County Seattle` | `21,613` | `10` (kamar, luas bangunan/tanah, grade, tahun bangun) | `lat`, `long` | Kontinu (`log_price`) |
| **NB 2 (Regresi)** | `French DVF 1M` | `1,000,000` | `7` (`surface_reelle_bati`, `nombre_pieces_principales`, `surface_terrain`, `ratio_bati_terrain`, `nombre_lots`, `month_mutation`, `day_of_week`) | `latitude`, `longitude` | Kontinu (`log_valeur_fonciere`) |
| **NB 2 (Regresi)** | `US Counties Unemployment Reg` | `3,085` | `8` (`RD90`, `PS90`, `DV90`, `HR90`, `UE80`, `RD80`, `PO90`, `SOUTH`) | Centroid Poligon (`lat, lon`) | Kontinu (`UE90`) |
| **NB 3 (TPT Indonesia)** | `TPT Indonesia 2024 & 2025` | `514` | `15` (APBD `2024`, PDRB ADHK/LPE/Sektor `2024/2025`, TPAK `2024/2025`, luas, jalan, manufaktur, konektivitas) | Graf Hibrida `1,080` sisi + GeoJSON `514` poligon | Kontinu (`tpt_2024`, `tpt_2025`) & Biner Zona Rawan |

#### Contoh Cuplikan Baris Dataset Awal Nasional (`revisi 03/data_tpt/tabular.csv` & `08_matriks_relasi_ketetanggaan_hibrida.csv`)

**Cuplikan `tabular.csv` (3 baris pertama):**

| idkab | nmkab | nmprov | pdrb_adhk_2024 | lpe_adhk_2024 | tpt_laki_2024 | tpt_perempuan_2024 | tpt_laki_2025 | tpt_perempuan_2025 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1101` | `SIMEULUE` | `ACEH` | `1886.61` | `4.43` | `5.70` | `5.20` | `6.48` | `3.58` |
| `1102` | `ACEH SINGKIL` | `ACEH` | `1975.75` | `3.46` | `5.76` | `7.80` | `4.25` | `10.24` |
| `1103` | `ACEH SELATAN` | `ACEH` | `4788.29` | `3.21` | `3.88` | `5.75` | `4.85` | `3.33` |

**Cuplikan `08_matriks_relasi_ketetanggaan_hibrida.csv` (3 sisi pertama):**

| idkab_asal | nama_asal | idkab_tujuan | nama_tujuan | jenis_hubungan | moda_koneksi | jarak_estimasi_km | bobot_interaksi_spasial |
| :---: | :--- | :---: | :--- | :--- | :--- | :---: | :---: |
| `1102` | `ACEH SINGKIL` | `1216` | `PAKPAK BHARAT` | `BATAS_DARAT_KONTIGUITAS` | `Jalan Darat Arteri / Kolektor` | `36.4` | `0.6390` |
| `1102` | `ACEH SINGKIL` | `1103` | `ACEH SELATAN` | `BATAS_DARAT_KONTIGUITAS` | `Jalan Darat Arteri / Kolektor` | `36.4` | `0.6494` |
| `1102` | `ACEH SINGKIL` | `1175` | `SUBULUSSALAM` | `BATAS_DARAT_KONTIGUITAS` | `Jalan Darat Arteri / Kolektor` | `43.0` | `0.7463` |

---

### 7.2. Preview Dataset Input per Model (*Input Tensor / Matrix Schema*)

| Kelompok Model | Nama Model | Bentuk Input (*Shape*) | Isi & Transformasi Input |
| :--- | :--- | :--- | :--- |
| **A-Spasial Klasik & Tree** | `OLS`, `Ridge`, `LogisticRegression`, `Random Forest`, `XGBoost`, `LightGBM` | `X_sc`: `(N, p)` | Fitur tabular terstandarisasi (`StandardScaler` di-*fit* hanya pada train); **tidak menerima** koordinat maupun tetangga. |
| **Deep Tabular A-Spasial** | `PyTorchMLPBinaryClassifier`, `TabularDeepMLP`, `FT-Transformer`, `NODE`, `RealMLP`, `TabPFN` | `X_sc`: `(B, p)` | Mini-batch tensor fitur tabular ternormalisasi (tanpa graf). |
| **Ekonometrika Spasial** | `SAR (Spatial Lag)` | `[X_sc, Wy_imp]`: `(N, p + 1)` | Fitur tabular digabung dengan 1 kolom *spatial lag* target 2-tahap ($W y_{\text{imp}}$) tanpa kebocoran label uji. |
| **GNN Baselines (NB2)** | `H2GCN`, `GPR-GNN`, `APPNP`, `IDGL`, `GraphMAE` | `X_sc`: `(N, p)` + Subgraf `k-NN` `(B, 8)` | Fitur node + indeks/bobot ketetanggaan 8 tetangga terdekat. |
| **NAGAE Stage 1 (Titik)** | `ScalableNAGAEGATv2` | `x_center`: `(B, p)`<br>`x_neigh`: `(B, 8, p)`<br>`w_neigh`: `(B, 8)` | Fitur node pusat, fitur 8 tetangga $k$-NN, dan bobot jarak invers ternormalisasi $\tilde{w}_{ij}$. |
| **NAGAE Stage 1 (Graf Nasional)** | `PyGNAGAEGATv2` | `X_id_sc`: `(514, 15)`<br>`edge_index_id`: `(2, 2160)` | Seluruh 15 indikator kab/kota + graf hibrida 1.080 sisi dua arah. |
| **NAGAE Stage 2 (Tree / Ridge)** | `NAGAE + LightGBM`, `NAGAE + Ridge` | `[X_sc, Z_aug]`: `(N, p + 16)` | Gabungan fitur asli (`p`) + 16 dimensi laten spasial (di NB1/NB2: 12 dimensi GATv2 + 4 salinan $Wy/\sigma_y$). |
| **NAGAE Stage 2 (Deep Learning)** | `ExplainableNAGAEDecoder`, `ExplainableNAGAEDecoderClf`, `CrossAttention`, `Bilinear`, `FiLM` | `X_sc`: `(B, p)` & `Z`: `(B, 16)` (atau concat `(B, p + 16)`) | Diproses oleh gerbang *Sigmoid* ($g_X, g_Z$), *Periodic Embeddings* (klasifikasi), dan blok residual. |

---

### 7.3. Preview Dataset Output (*Predictions, Metrics, XAI, & Simulation Tables*)

#### A. Output Stage 1 (`ScalableNAGAEGATv2` / `PyGNAGAEGATv2`)
* **`X_hat` `(N, p)`:** Rekonstruksi fitur tabular dari ruang laten (dipakai menghitung *loss* `MSE` dan **Autograd Jacobian XAI** serta **perubahan variabel tetangga $\Delta \hat{X}$**).
* **`Z` `(N, 16)`:** Vektor *spatial latent embedding* untuk setiap titik/wilayah.
* **`alpha_mean` `(N, 9)`:** Bobot atensi rata-rata antara node sendiri ($\alpha_{\text{self}}$) dan 8 tetangga ($\alpha_{\text{neigh}}$).

#### B. Output Evaluasi & Prediksi per Task
* **Klasifikasi (NB1 & NB3 8B):**
  - Prediksi per baris: `y_prob` $\in [0, 1]$ (peluang kelas 1) dan `y_pred` $\in \{0, 1\}$.
  - Tabel Evaluasi (`Clf_Rerata_Global.csv`, `TPT_Klasifikasi_Wilayah_2024_2025.csv`): kolom `Dataset | Model | Accuracy | ROC-AUC | Macro F1 | Weighted F1 | Precision | Recall | Log-Loss | Waktu (s) | AUC_Std`.
* **Regresi & TPT (NB2 & NB3):**
  - Prediksi per baris: `y_pred` $\in \mathbb{R}$ (skala target asli).
  - Tabel Evaluasi (`TPT_Benchmark_2024_2025.csv`, `TPT_5Fold_CV_2024_2025.csv`): kolom `Tahun | Model | R2 | RMSE | MAE | Moran_I_Res`.

#### C. Output XAI Intrinsik & Ekstrinsik (`{tag}_XAI_Summary.csv`)
| Dataset | Top_Jacobian_Feat | Gating_X_% | Gating_Z_% | GATv2_Self_Attn_% | GATv2_Neighbor_Attn_% | SHAP_X_% | SHAP_Z_% | Top_SHAP_Feat | Perm_Top_Feat | Perm_Spatial_Z_Impact |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :---: |
| *Contoh Skema* | Nama fitur paling sensitif terhadap $Z$ | Bobot gerbang fitur internal | Bobot gerbang efek spasial | Atensi diri sendiri | Atensi ke tetangga | Persentase kontribusi SHAP $X$ | Persentase kontribusi SHAP $Z$ | Fitur paling dominan versi SHAP | Fitur paling sensitif saat diacak | Dampak penurunan skor jika $Z$ diacak |

#### D. Output Simulasi Hentakan Wilayah & Perubahan Variabel Lain
1. **Tabel Perubahan Prediksi/Peluang (`{tag}_Simulasi_Hentakan.csv`):**
   - Kolom: `Dataset | Node_ID | Peran (Episentrum / Tetangga_1..8) | Base_Val | Shock_Val | Delta_NAGAE | Delta_ASpasial` (`0.0` untuk semua tetangga pada model a-spasial).
2. **Tabel Perubahan Variabel Lain di Wilayah Tetangga (`{tag}_Simulasi_Perubahan_Variabel.csv`):**
   - Kolom: `Dataset | Variabel | Rerata_Base_Tetangga | Rerata_Setelah_Hentakan | Delta_Variabel_Tetangga | Arah_Dampak (Meningkat ↑ / Menurun ↓ / Stabil)`.
3. **Arsip Akhir per Notebook:**
   - **NB 1:** `hasil_klasifikasi_revisi03.zip`
   - **NB 2:** `hasil_regresi_revisi03.zip`
   - **NB 3:** `hasil_tpt_revisi03.zip`


---

## 8. Glosarium & Penjelasan Notasi Variabel (`B`, `N`, `p`, `d`, `Z`, `Wy`, dll.)

Tabel berikut menjelaskan arti serta konsep setiap simbol/variabel yang digunakan pada tabel dimensi, arsitektur *layer*, dan rumusan matematis di atas:

| Notasi / Variabel | Nama / Konsep | Arti & Fungsi dalam Pemodelan |
| :--- | :--- | :--- |
| **`N`** | Jumlah Sampel Total (*Number of Nodes / Rows*) | Total seluruh baris data atau wilayah dalam satu dataset (misal $N = 514$ Kab/Kota Indonesia, $N = 20,640$ titik California, atau $N = 1,000,000$ titik kecelakaan). |
| **`B`** | Ukuran *Mini-Batch* (*Batch Size*) | Jumlah titik/sampel yang diproses sekaligus dalam satu langkah pelatihan GPU (misal $B = 512$ atau `1024`), digunakan oleh `ScalableNAGAEGATv2` agar hemat memori GPU. |
| **`p`** | Jumlah Fitur Tabular (*Number of Features*) | Banyaknya kolom variabel prediktor asli sebelum digabung dengan embedding graf (misal $p = 6$ untuk California, $p = 15$ untuk TPT Indonesia). |
| **`d` / `z_dim`** | Dimensi Ruang Laten Spasial (*Latent Dimension*) | Ukuran vektor embedding spasial hasil kompresi Stage 1 Encoder. Pada seluruh arsitektur NAGAE di `revisi 03`, nilainya **`d = 16`**. |
| **`dim`** | Dimensi Gabungan Input Stage 2 | Total dimensi setelah fitur asli dan vektor laten digabung: `dim = p + d` (misal pada California: `6 + 16 = 22`; pada TPT Indonesia: `15 + 16 = 31`). |
| **`k`** | Jumlah Tetangga Terdekat (*k-Nearest Neighbors*) | Banyaknya wilayah/titik terdekat yang dihubungkan ke tiap node pada graf $k$-NN. Di `revisi 03`, dipakai **`k = 8`** tetangga terdekat (`k=9` pada `KDTree` lalu diri sendiri dipisahkan). |
| **`H`** | Dimensi *Hidden Layer* (*Hidden Dimension*) | Jumlah neuron pada lapisan tersembunyi (*hidden layer*) di dalam blok *Residual MLP* Stage 2 (`H = 64` di NB2, `H = 128` di NB3 TPT dan NB1 klasifikasi sebelum ekspansi `256`). |
| **`E`** | Jumlah Sisi Graf (*Number of Edges*) | Total koneksi berarah/tak-berarah antar node pada graf (misal graf hibrida Indonesia memiliki `1,080` sisi tak-berarah atau `2,160` sisi dua arah pada `edge_index`). |
| **`X` / `X_sc`** | Matriks Fitur Tabular | Matriks data prediktor berukuran `(N, p)`. Akhiran `_sc` menandakan data sudah distandardisasi (`StandardScaler`, rata-rata `0`, simpangan baku `1`) hanya dari data latih. |
| **`X_hat`** ($\hat{X}$) | Rekonstruksi Fitur Tabular | Hasil keluaran *decoder* rekonstruksi Stage 1 (`rec_mlp` / `rec`) berukuran `(N, p)` untuk melatih autoencoder dan mengukur perubahan variabel tetangga saat simulasi. |
| **`Z` / `Z_aug`** | *Spatial Latent Embedding* | Representasi numerik struktur tetangga spasial berukuran `(N, 16)`. Pada `Z_aug` (NB1 & NB2), `12` dimensi berasal dari GATv2 dan `4` dimensi dari *spatial lag* ternormalisasi. |
| **`y` / `y_hat`** ($\hat{y}$) | Target Aktual & Nilai Prediksi | `y` adalah nilai target sebenarnya (misal harga rumah atau `%` TPT), sedangkan $\hat{y}$ adalah hasil prediksi model. |
| **`P`** ($\hat{p}$) | Peluang Kelas (*Predicted Probability*) | Nilai probabilitas kelas positif (`1`) pada tugas klasifikasi hasil fungsi aktivasi Sigmoid $\sigma(\text{logits}) \in [0, 1]$. |
| **`w_ij`** ($\tilde{w}_{ij}$) | Bobot Kedekatan Spasial (*Normalized Spatial Weight*) | Bobot antar node $i$ dan tetangga $j$ berdasarkan kebalikan jarak ($1 / d_{ij}$) yang sudah dinormalisasi agar jumlah bobot seluruh tetangga node $i$ sama dengan `1.0`. |
| **`Wy`** | *Spatial Lag Target* | Rata-rata tertimbang nilai target $y$ dari 8 tetangga latih terdekat di sekitar node $i$. Dihitung **khusus dari `tr_mask`** agar tidak ada kebocoran data uji. |
| **`alpha`** ($\alpha_{ij}$) | Bobot Atensi Graf (*GATv2 Attention Weight*) | Skor perhatian dinamis hasil `Softmax` di Stage 1 yang menentukan seberapa besar node $i$ menyerap informasi dari tetangga $j$ dibanding dirinya sendiri ($\alpha_{\text{self}}$ vs $\alpha_{\text{neigh}}$). |
| **`g_X`, `g_Z`** | Gerbang Penjelasan (*Gating Weights*) | Vektor bobot bernilai `(0..1)` dari lapisan `Sigmoid` Stage 2 untuk mengukur kontribusi relatif fitur tabular internal (`g_X`) vs efek spasial (`g_Z`). |
| **`mu_y`, `sig_y`** ($\mu_y, \sigma_y$) | Rata-Rata & Simpangan Baku Target Latih | Statistik target pada data latih untuk menormalisasi target saat pelatihan *neural network* lalu mengembalikannya ke skala asli ($\hat{y} \cdot \sigma_y + \mu_y$). |
| **`phi`** ($\phi_j$) | Nilai Kontribusi SHAP (*Shapley Value*) | Besar dan arah (`+` menaikkan, `-` menurunkan) kontribusi fitur ke-$j$ terhadap pergeseran prediksi suatu titik dari baseline rata-rata. |
| **`Delta`** ($\Delta P, \Delta \hat{y}, \Delta \hat{X}$) | Selisih Akibat Hentakan (*Shock Impact*) | Perubahan nilai peluang ($\Delta P$), nilai prediksi ($\Delta \hat{y}$), atau rekonstruksi variabel lain ($\Delta \hat{X}$) setelah titik episentrum diberi hentakan `-2.0` std. |


---

## 9. Penjelasan Intuitif & Turunan Matematis: Bagaimana Simulasi Menduga Dampak Suatu Titik terhadap Titik Lainnya

Pertanyaan mendasar dalam simulasi spasial adalah: ***"Jika hanya fitur di satu titik episentrum ($i_0$) yang diubah, mengapa prediksi dan variabel di titik tetangga ($j$) ikut berubah?"***

### 9.1. Perbedaan Mendasar: Model A-Spasial vs. NAGAE
* **Model A-Spasial (`LightGBM`, `XGBoost`, `OLS`, `MLP`):**  
  Prediksi di titik $j$ hanya merupakan fungsi dari fitur internal titik $j$ sendiri:

$$\hat{y}_j = f(X_j)$$

  Karena $X_j$ tidak berubah saat titik $i_0$ diguncang, maka perubahan prediksi di titik $j$ pasti nol ($\Delta \hat{y}_j = 0$).

* **Model NAGAE:**  
  Prediksi di titik $j$ merupakan fungsi dari **fitur lokalnya ($X_j$)** sekaligus **vektor laten tetangganya ($Z_j$)** yang merangkum kondisi seluruh tetangga $\mathcal{N}(j)$ (termasuk episentrum $i_0$):

$$\hat{y}_j = \text{Decoder}\Big(X_j,\; Z_j\big(X_j, \{X_m\}_{m \in \mathcal{N}(j)}\big)\Big)$$

---

### 9.2. Rantai Mekanisme Matematis (Aturan Rantai Perambatan Hentakan)

Ketika fitur utama pada titik episentrum $i_0$ diguncang sebesar $\Delta_{\text{shock}}$ ($X'_{i_0, 0} = X_{i_0, 0} + \Delta_{\text{shock}}$), simulasi menduga dampak ke titik lain $j$ melalui **4 tahapan matematis berantai**:

1. **Bobot Kedekatan Jarak ($\tilde{w}_{ji_0}$):**  
   Setiap tetangga $j$ memiliki bobot kedekatan geografis terhadap episentrum $i_0$ berbasis kebalikan jarak (*Inverse Distance Weighting*):

$$w_{ji_0} = \frac{1}{d(j, i_0) + 10^{-5}}, \qquad \tilde{w}_{ji_0} = \frac{w_{ji_0}}{\sum_{m \in \mathcal{N}(j)} w_{jm}}$$

   Semakin dekat titik $j$ ke episentrum $i_0$, semakin besar nilai $\tilde{w}_{ji_0}$.

2. **Pembaruan Atensi Dinamis & Embedding Laten ($Z'_j$):**  
   Pada Stage 1 Encoder (`ScalableNAGAEGATv2` atau `PyGNAGAEGATv2`), perubahan $X'_{i_0}$ mengubah proyeksi kunci $W_t X'_{i_0}$ dan nilai $W_v X'_{i_0}$, sehingga skor atensi dari titik $j$ ke episentrum $i_0$ berubah:

$$e'_{ji_0} = a^\top \text{LeakyReLU}(W_s X_j + W_t X'_{i_0}) + \ln(\max(\tilde{w}_{ji_0}, 10^{-4}))$$

   Setelah normalisasi `Softmax`, vektor laten titik $j$ diperbarui menjadi:

$$Z'_j = \text{ELU}\left(\alpha'_{jj} W_v X_j + \alpha'_{ji_0} W_v X'_{i_0} + \sum_{m \in \mathcal{N}(j) \setminus \{i_0\}} \alpha'_{jm} W_v X_m\right)$$

   *(Catatan: pada `PyGNAGAEGATv2` 2-lapis di Notebook 3, lapisan `gat2` meneruskan perubahan $Z'_j$ ini lagi ke **tetangga ordo-2**, yaitu tetangga dari tetangga episentrum).*

3. **Aturan Rantai Besaran Dampak di Stage 2 ($\Delta \hat{y}_j$ / $\Delta P_j$):**  
   Secara kalkulus (aturan rantai), besarnya perubahan prediksi di titik $j$ akibat hentakan di titik $i_0$ sebanding dengan perkalian **kepekaan gerbang spasial Stage 2 ($g_Z$)** dan **kekuatan atensi Stage 1 ($\alpha_{ji_0}$)**:

$$\Delta \hat{y}_j \approx \left(\frac{\partial \text{Decoder}(X_j, Z_j)}{\partial Z_j}\right) \cdot \left(\frac{\partial Z_j}{\partial X_{i_0, 0}}\right) \cdot \Delta_{\text{shock}}$$

   Dengan demikian, titik $j$ yang lebih dekat ke episentrum (memiliki $\alpha_{ji_0}$ lebih besar) dan berada pada domain dengan bobot spasial $g_Z$ tinggi akan menerima rambatan perubahan yang lebih besar.

4. **Peluruhan Jarak & Dampak ke Variabel Lain ($\Delta \hat{X}_{j, f}$):**  
   - Untuk titik sekitar $k$ yang lebih jauh di luar 8 tetangga langsung pada peta *zoom-in*, intensitas dampak meluruh secara eksponensial terhadap jarak $d(k, i_0)$:

$$\lvert \Delta_k \rvert = \overline{\lvert \Delta_{\mathcal{N}} \rvert} \cdot \exp\left(-\frac{d(k, i_0)}{2 \cdot d_{\text{med}}}\right)$$

   - Sementara itu, dampak tidak langsung terhadap **variabel lain ($f$)** di titik $j$ diduga lewat *decoder* rekonstruksi Stage 1 (`rec_mlp` / `rec`):

$$\Delta \hat{X}_{j, f} = \hat{X}_{j, f}(Z'_j) - \hat{X}_{j, f}(Z_j)$$


---

## 10. Perbedaan Jenis Data Spasial: Titik (*Point*), Zona (*Zone*), dan Poligon Wilayah (*Polygon*)

Dalam pemodelan spasial pada `revisi 03`, dataset dikelompokkan berdasarkan **struktur representasi geografisnya**, karena bentuk spasial menentukan cara graf dibangun, jenis *encoder* Stage 1 yang dipakai, serta pola rambatan simulasinya.

### 10.1. Tabel Perbandingan Tiga Jenis Data Spasial

| Aspek | Spasial Titik (*Point-Based*) | Spasial Zona (*Zone-Based*) | Poligon Wilayah (*Polygon / Region Graph*) |
| :--- | :--- | :--- | :--- |
| **Representasi Lokasi** | Koordinat kontinu `(Latitude, Longitude)` per observasi | ID wilayah agregat diskret (misal `PULocationID = 1..263`), dipetakan ke koordinat Borough/Zone (`taxi_zone_lookup.csv`) | Poligon administratif dengan batas geografis (`GeoJSON`: `idkab` / `FIPS`) + matriks relasi |
| **Contoh Dataset di `revisi 03`** | `California`, `Miami`, `King County`, `USGS Earthquakes`, `US Accidents 1M`, `HF Taxi 1.45M`, `French DVF 1M` | `NYC Yellow Taxi 1M`, `OpenML NYC Green 581K` | `TPT Indonesia 2024–2025 (514 Kab/Kota)`, `US Counties Unemployment (3,085 Wilayah)` |
| **Konstruksi Graf Tetangga** | `KDTree(coords)` mencari **$k = 8$ titik terdekat** dengan bobot jarak invers $\tilde{w}_{ij} \propto 1 / d_{ij}$ | Agregasi *spatial lag* berdasarkan kesamaan/kedekatan ID zona ($Wy_{\text{zone}}$) pada data latih | **Graf Hibrida** (*Queen Contiguity* darat + penyeberangan selat ASDP + maritim PELNI, `1,080` sisi) atau *k-NN* centroid poligon |
| **Encoder Stage 1** | `ScalableNAGAEGATv2` (*mini-batch* GATv2 berbobot jarak) | `SubTabAutoencoder` (kompresi fitur zona + $Wy_{\text{zone}}$ ke $Z \in \mathbb{R}^{N \times 16}$) | `PyGNAGAEGATv2` (*full-graph* 2-lapis `GATv2Conv`) atau `ScalableNAGAEGATv2` |
| **Pola Simulasi Hentakan** | Merambat dari 1 titik episentrum $(lat, lon)$ ke 8 titik terdekat dan meluruh eksponensial terhadap jarak fisik | Merambat antar-titik/perjalanan dalam klaster zona dan Borough NYC terdekat | Merambat lintas batas administrasi darat maupun jalur penyeberangan laut hingga tetangga ordo-1 & ordo-2 |

---

### 10.2. Ringkasan Implikasi Pemodelan
1. **Data Spasial Titik (*Point-Based*):** Cocok untuk fenomena mikro (*granular*), seperti harga properti per rumah atau tingkat kecelakaan per titik koordinat jalan, di mana jarak fisik antar-titik sangat menentukan kemiripan nilai (*Tobler's Law*).
2. **Data Spasial Zona (*Zone-Based*):** Muncul ketika koordinat mentah dianonimkan menjadi kode zona (seperti *NYC Taxi Zones*). Karena banyak baris berbagi `PULocationID` yang sama, sinyal spasial ditangkap melalui agregat zona ($Wy_{\text{zone}}$) dan dipetakan ke koordinat Borough/Zone agar tetap dapat divisualisasikan pada peta *Longitude–Latitude*.
3. **Data Poligon Wilayah (*Polygon Graph*):** Digunakan untuk analisis kebijakan makro/regional (seperti **TPT 514 Kab/Kota Indonesia**). Hubungan antar-wilayah tidak hanya ditentukan oleh jarak garis lurus, tetapi juga oleh **konektivitas darat dan transportasi laut**, sehingga simulasi hentakan (misalnya guncangan industri di Karawang–Bekasi) dapat memetakan dampak lintas wilayah secara realistis.
