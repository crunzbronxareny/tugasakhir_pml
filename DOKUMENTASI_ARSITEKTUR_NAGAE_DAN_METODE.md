# Dokumentasi Lengkap Pemodelan NAGAE, Arsitektur Layer Deep Learning, Pembentukan Data, dan Metode Pembanding

Dokumen ini menjelaskan secara terstruktur seluruh alur kerja pemodelan pada folder **`revisi 03`** (mencakup **Notebook 1: Klasifikasi Spasial**, **Notebook 2: Regresi Spasial Benchmark**, dan **Notebook 3: Analisis Spasial TPT Indonesia**), mulai dari pembentukan data, konstruksi graf, rincian setiap *layer* dan *hidden layer* pada arsitektur **NAGAE (*Neighborhood-Aware Graph Autoencoder*)**, metode pembanding (*tabular*, ekonometrika spasial, dan GNN), hingga modul XAI serta simulasi hentakan wilayah.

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
   - Menggunakan `scipy.spatial.KDTree(coords)` pada koordinat $(lat, lon)$ untuk mencari **$k = 8$ tetangga terdekat** (`k=9` lalu kolom indeks diri sendiri dihilangkan $\rightarrow$ `neigh_idx` berukuran $N \times 8$).
3. **Pembobotan Jarak Invers (*Inverse Distance Weighting*):**
   $$w_{ij} = \frac{1}{d_{ij} + 10^{-5}}, \qquad \tilde{w}_{ij} = \frac{w_{ij}}{\sum_{m=1}^{8} w_{im}}$$
   Bobot $\tilde{w}_{ij}$ memastikan tetangga yang secara geografis lebih dekat memiliki pengaruh atensi lebih besar.
4. **Pembentukan *Spatial Lag Target* ($W y$) Tanpa Kebocoran Label Uji:**
   - Pada saat menghitung rata-rata target tetangga $W y_i$, hanya node tetangga yang termasuk dalam **`tr_mask` (data latih)** yang diikutsertakan:
     $$W y_i = \frac{\sum_{j \in \mathcal{N}(i)} \tilde{w}_{ij} \cdot \mathbb{I}(j \in \text{train}) \cdot y_j}{\sum_{j \in \mathcal{N}(i)} \tilde{w}_{ij} \cdot \mathbb{I}(j \in \text{train})}$$
   - Jika suatu node tidak memiliki tetangga latih sama sekali, nilainya diisi rata-rata label latih.

### B. Pembentukan Data Zona Non-Koordinat (Notebook 2: `NYC Yellow 1M`, `NYC Green 581K`)
- Menggunakan ID zona (`PULocationID`) untuk menghitung agregat spasial zona (*spatial lag* target per zona $W y_{\text{zone}}$ pada data latih).
- Fitur tabular zona + $W y_{\text{zone}}$ diproses menggunakan `SubTabAutoencoder` untuk menghasilkan *embedding* laten $Z \in \mathbb{R}^{N \times 16}$.

### C. Pembentukan Data Poligon Wilayah (`TPT Indonesia 514 Kab/Kota` & `US Counties 3.085 Wilayah`)
1. **Graf Hibrida Indonesia (`514` Node, `1.080` Sisi):**
   - Dibangun dari file `08_matriks_relasi_ketetanggaan_hibrida.csv` yang menggabungkan:
     - **Konektivitas Darat (*Queen Contiguity*):** kabupaten/kota yang berbatasan langsung di satu pulau.
     - **Penyeberangan Selat (ASDP):** penghubung antarpulau jarak dekat (misal Merak–Bakauheni, Ketapang–Gilimanuk).
     - **Jalur Maritim (PELNI / Tol Laut):** penghubung simpul kepulauan di kawasan timur dan luar Jawa.
   - Matriks ketetanggaan dikonversi menjadi graf tak-berarah `edge_index` berukuran $(2 \times 2160)$ untuk `PyTorch Geometric`.
2. **Fitur & Target TPT 2024 dan TPT 2025 (`tabular.csv`):**
   - Target dihitung sebagai rata-rata TPT laki-laki dan perempuan: $\text{TPT}_t = 0.5 \times (\text{TPT}_{\text{laki}, t} + \text{TPT}_{\text{perempuan}, t})$ untuk $t \in \{2024, 2025\}$.
   - Terdiri dari **15 fitur ekonomi & infrastruktur**: `apbd_pajak_daerah_2024`, `apbd_transfer_pusat_2024`, `apbd_belanja_modal_2024`, `apbd_belanja_bansos_2024`, `pdrb_adhk_t`, `lpe_adhk_t`, `pdrb_primer_t`, `pdrb_sekunder_t`, `pdrb_tersier_t`, `tpak_laki_t`, `tpak_perempuan_t`, `luas_wilayah_km2`, `panjang_jalan_total_km`, `jumlah_industri_manufaktur`, dan `titik_konektivitas_total`.
3. **Klasifikasi Wilayah (`Notebook 1` & `Notebook 3 Bagian 8B`):**
   - Untuk tugas klasifikasi wilayah (`US Counties UE90` dan `TPT Indonesia 514 Kab/Kota`), target kontinu dibinerisasi menggunakan ambang median nasional (`1` = Wilayah Rawan Tinggi $\ge$ Median, `0` = Rendah $<$ Median).

---

## 3. Rincian Setiap Layer & Hidden Layer pada Deep Learning NAGAE

### 3.1. Stage 1 Encoder A: `ScalableNAGAEGATv2` (Notebook 1 & Notebook 2)
Dirancang agar mampu memproses graf berjuta-juta titik di GPU menggunakan *mini-batch neighborhood sampling* dan *Automatic Mixed Precision* (AMP).

| Urutan Layer | Nama Komponen | Spesifikasi Layer & Dimensi | Aktivasi / Fungsi | Penjelasan |
| :--- | :--- | :--- | :--- | :--- |
| **Input** | Center + Neighbor | `x_center`: $(B, p)$<br>`x_neigh`: $(B, 8, p)$<br>`w_neigh`: $(B, 8)$ | — | Digabung dengan node pusat menjadi `x_all` $(B, 9, p)$ dan `w_all` $(B, 9)$ dengan bobot pusat $= 1.0$. |
| **Layer 1 (Proyeksi)** | `W_s`, `W_t`, `W_v` | `nn.Linear(p, 16, bias=False)`<br>di-reshape ke `4 heads x 4 dim` | — | Memproyeksikan fitur sumber ($h_s$), target/tetangga ($h_t$), dan nilai ($h_v$) ke ruang multi-head (`z_dim=16`). |
| **Layer 2 (Atensi)** | `att_vec` | Parameter terlatih $(1, 4, 1, 4)$ | `LeakyReLU(0.2)` + $\log(\tilde{w}_{\text{all}})$ + `Softmax` | Menghitung skor atensi dinamis GATv2: $e_{ij} = a^\top \text{LeakyReLU}(h_{s,i} + h_{t,j}) + \ln(\max(w_{ij}, 10^{-4}))$. |
| **Layer 3 (Latent)** | Agregasi Spasial | $\sum_{j=0}^{8} \alpha_{ij} \cdot h_{v,j}$ $\rightarrow$ $(B, 16)$ | `ELU` | Menghasilkan *spatial latent embedding* $Z \in \mathbb{R}^{B \times 16}$ serta rata-rata atensi $\bar{\alpha}$ untuk XAI. |
| **Hidden Decoder** | `rec_mlp[0]` | `nn.Linear(16, 64)` | `GELU` | **Hidden layer** berdimensi `64` untuk memperluas kembali representasi laten sebelum rekonstruksi. |
| **Output Rekonstruksi** | `rec_mlp[2]` | `nn.Linear(64, p)` | Linear | Menghasilkan $\hat{X} \in \mathbb{R}^{B \times p}$; dilatih dengan `MSE(X_hat, X_center)`, `AdamW(lr=0.0025)`, `CosineAnnealingLR`. |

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

### 3.3. Pembentukan Input Stage 2 (*Feature-Latent Fusion*)
* **Pada Notebook 1 & 2:** Mengambil 12 dimensi pertama embedding graf $Z_{:, :12}$ lalu menggabungkannya dengan 4 salinan *spatial lag target* ternormalisasi $W y / \sigma_y$, distandardisasi dengan `StandardScaler` menjadi $Z_{\text{aug}} \in \mathbb{R}^{N \times 16}$, lalu digabung dengan fitur tabular: $[X_{\text{sc}}, Z_{\text{aug}}] \in \mathbb{R}^{N \times (p + 16)}$.
* **Pada Notebook 3:** Menggabungkan langsung fitur wilayah ternormalisasi dengan embedding `PyGNAGAEGATv2`: $[X_{\text{sc}}, Z] \in \mathbb{R}^{514 \times (15 + 16)}$.

---

### 3.4. Stage 2 Decoder A: `ExplainableNAGAEDecoder` untuk Regresi & TPT (Notebook 2 & 3)
Decoder *deep learning* dengan gerbang penjelasan internal (*gating*) dan jalur *residual + skip*.

| Urutan Layer | Nama Komponen | Spesifikasi Layer & Dimensi | Aktivasi / Norm | Penjelasan |
| :--- | :--- | :--- | :--- | :--- |
| **Layer 1 (Gating)** | `gating` | `nn.Linear(p+d, p+d)` | `Sigmoid` | Menghasilkan vektor bobot $g = [g_X, g_Z] \in (0, 1)^{p+d}$ untuk menimbang fitur internal vs efek spasial. |
| **Modulasi** | `xz_g` | `g * torch.cat([X, Z], dim=-1)` | *Element-wise* | Menyaring sinyal fitur tabular dan laten spasial yang paling relevan. |
| **Hidden Residual Block** | `res` | `Linear(p+d, H)` $\rightarrow$ `Dropout(0.1)` $\rightarrow$ `Linear(H, p+d)` | `GELU` | **Hidden layer** berdimensi `H=64` (NB2) atau `H=128` (NB3 TPT) untuk menangkap interaksi non-linear. |
| **Normalisasi** | `ln` | `nn.LayerNorm(p+d)` pada `xz_g + res(xz_g)` | LayerNorm | Menstabilkan gradien dan distribusi aktivasi antar fitur ekonomi/spasial. |
| **Dual Output Head** | `w_out` + `w_skip` | `Linear(p+d, 1)` + `Linear(p+d, 1, bias=False)` | Linear | $\hat{y} = w_{\text{out}}(\text{LN}(xz_g + \text{res}(xz_g))) + w_{\text{skip}}(xz_g)$. Di NB3 dilatih dengan `0.75 * MSE + 0.25 * SmoothL1Loss`. |

---

### 3.5. Stage 2 Decoder B: `ExplainableNAGAEDecoderClf` untuk Klasifikasi (Notebook 1)
Arsitektur decoder klasifikasi *deep learning* yang ditingkatkan dengan **Periodic (Fourier) Feature Embeddings** dan **2-Block Pre-Norm Residual** agar mampu mengungguli model *tree-based* (`LightGBM` / `XGBoost`) sekaligus mempertahankan interpretabilitas *gating*:

| Urutan Layer | Nama Komponen | Spesifikasi Layer & Dimensi | Aktivasi / Norm | Penjelasan |
| :--- | :--- | :--- | :--- | :--- |
| **Layer 1 (Gating)** | `gating` | `nn.Linear(dim, dim)` (`dim = p + d`) | `Sigmoid` | Menghasilkan gerbang penjelasan $g \in (0, 1)^{\text{dim}}$ dan sinyal termodulasi `xz_g = g * xz`. |
| **Layer 2 (Periodic Emb)** | `freq` + `periodic_proj` | `freq`: Parameter $(dim, 8)$<br>`Linear(dim * 16, 128)` | $\sin/\cos(2\pi \cdot xz_g \cdot \text{freq})$ + `SiLU` | Mengubah fitur numerik/spasial menjadi representasi frekuensi tinggi sehingga *neural network* mampu memodelkan batas keputusan tajam seperti *decision tree*. |
| **Layer 3 (Linear Proj)** | `lin_proj` | `nn.Linear(dim, 128)` | Linear | Jalur proyeksi langsung yang dijumlahkan dengan *periodic embedding*: $h = \text{lin\_proj}(xz_g) + \text{periodic\_proj}(\text{emb})$. |
| **Hidden Residual Block 1** | `block1` | `LayerNorm(128)` $\rightarrow$ `Linear(128, 256)` $\rightarrow$ `Dropout(0.1)` $\rightarrow$ `Linear(256, 128)` | `GELU` | **Hidden layer ekspansi `256`** dengan koneksi residual $h \leftarrow h + \text{block1}(h)$. |
| **Hidden Residual Block 2** | `block2` | `LayerNorm(128)` $\rightarrow$ `Linear(128, 256)` $\rightarrow$ `Dropout(0.1)` $\rightarrow$ `Linear(256, 128)` | `GELU` | **Hidden layer ekspansi `256`** kedua untuk memperdalam pemisahan kelas non-linear. |
| **Output & Loss** | `ln_out` + `w_out` + `w_skip` | `LayerNorm(128)` $\rightarrow$ `Linear(128, 1)` + `Linear(dim, 1, bias=False)` | `BCEWithLogitsLoss` | Menghasilkan `logits`; peluang kelas $\hat{p} = \sigma(\text{logits})$. Dilatih dengan `AdamW(lr=0.003)` + `CosineAnnealingLR`. |

---

### 3.6. Varian Decoder Fusion Tambahan di Notebook 2 (Benchmark Arsitektur)
1. **`CrossAttentionSpatialTabularDecoder`:** Memproyeksikan $X$ sebagai *Query* dan $Z$ sebagai *Key/Value* ke ruang `d_k = 8` (`Linear(1, 8)` + `Softmax`), lalu masuk ke `MLP(Linear(p*8, 64) -> GELU -> Linear(64, 1))`.
2. **`BilinearTensorFusionDecoder`:** Mengalikan proyeksi rank rendah `Linear(p, 32)(X) * Linear(d, 32)(Z)` ditambah `Linear(p+d, 32)`, lalu `GELU -> Linear(32, 1)`.
3. **`FiLMSpatialDecoder`:** Generator `film_gen` (`Linear(d, 32) -> GELU -> Linear(32, 2*p)`) menghasilkan $(\gamma, \beta)$ untuk memodulasi $(1 + \gamma) \odot X + \beta$, diikuti `MLP(Linear(p, 64) -> GELU -> Linear(64, 1))`.

---

## 4. Penjelasan Seluruh Metode Pembanding Lainnya

### A. Metode Klasik & Ekonometrika Spasial
* **`OLS (LinearRegression)` & `Ridge`:** Regresi linear murni dan teratur L2 pada fitur $X$ (atau $[X, Z]$ untuk **`NAGAE + Ridge`**).
* **`LogisticRegression`:** Pembanding klasifikasi linear pada fitur $X$.
* **`SAR (Spatial Lag Model)`:** Diimplementasikan secara *zero-leakage* melalui estimasi 2-tahap bergaya *Kelejian-Prucha*: tahap 1 mengisi nilai tetangga dengan prediksi Ridge awal ($W y$), tahap 2 melatih Ridge pada $[X, W y]$ untuk memodelkan efek lag spasial secara eksplisit.

### B. Metode *Ensemble Tree* & Kombinasinya
* **`Random Forest`, `XGBoost`, `LightGBM` (A-Spasial):** Dilatih hanya pada fitur tabular $X$ tanpa mengetahui struktur graf tetangga, sehingga perubahan pada wilayah tetangga menghasilkan **0.0000 efek rambatan (*spillover*)**.
* **`NAGAE + LightGBM`:** Penamaan seragam di ketiga notebook untuk kombinasi fitur tabular asli dan embedding spasial Stage 1 ($[X, Z]$) yang diproses oleh `LGBMClassifier` / `LGBMRegressor` (`n_estimators=100`).

### C. Metode Deep Tabular & Graph Neural Network (GNN) Pembanding (Notebook 2)
* **`PyTorchMLPBinaryClassifier` & `TabularDeepMLP`:** Jaringan MLP standar (`Linear -> GELU/SiLU -> Dropout`) hanya pada fitur $X$.
* **`LightweightFTTransformer`:** *Feature Tokenizer* (`Linear(1, 8)`) + 1 lapis `TransformerEncoderLayer` untuk memodelkan interaksi antar-fitur tabular.
* **`NODERegressor`:** *Neural Oblivious Decision Ensembles* menggunakan *entmax/softmax* tree differentiable.
* **`RealMLPTabular` & `TabPFNInContextRegressor`:** Pembanding arsitektur deep tabular modern.
* **`H2GCNMiniBatch`, `GPRGNNMiniBatch`, `APPNPMiniBatch`, `IDGLMiniBatch`, & `GraphMAEAutoencoder`:** Pembanding arsitektur GNN berbasis agregasi *multi-hop* dan *adaptive graph learning* pada subgraf mini-batch.

---

## 5. Metode XAI (Intrinsik & Ekstrinsik) serta Simulasi Hentakan Wilayah

Seluruh dataset di ketiga notebook dievaluasi secara seragam menggunakan fungsi `run_unified_xai_and_zoom(...)`:

1. **XAI Intrinsik (Bawaan Arsitektur NAGAE):**
   - **Autograd Jacobian ($\left|\frac{\partial \hat{X}}{\partial Z}\right|$):** Mengukur sensitivitas setiap dimensi laten spasial $Z_0..Z_{15}$ terhadap rekonstruksi masing-masing fitur $X_j$.
   - **Gating Ratio ($g_X$ vs $g_Z$):** Mengukur proporsi bobot gerbang *Sigmoid* (`%`) yang diberikan Stage 2 decoder pada fitur internal wilayah ($X$) vs embedding ketetanggaan ($Z$).
   - **GATv2 Spatial Attention ($\alpha_{\text{self}}$ vs $\alpha_{\text{neigh}}$):** Mengukur berapa persen bobot atensi Stage 1 yang diarahkan ke tetangga dibandingkan node sendiri.
2. **XAI Ekstrinsik (*Post-Hoc*):**
   - **SHAP (`shap.TreeExplainer`):** Menghitung kontribusi aditif $\phi_j$ dalam satuan target/log-odds untuk seluruh fitur, rasio `SHAP_X_%` vs `SHAP_Z_%`, serta penjelasan **SHAP Lokal (Waterfall)** pada 1 titik random terpilih.
   - **Permutation Importance:** Mengacak setiap fitur $X_j$ maupun blok `Spatial_Z_Block` dan mengukur penurunan `ROC-AUC` (klasifikasi) atau kenaikan `RMSE` (regresi).
3. **Simulasi Hentakan Lokal (*Spatial Spillover*) & Peta *Zoom-In*:**
   - Memilih 1 titik episentrum, mengubah fitur utamanya sebesar **`-2.0` std**, lalu menghitung ulang embedding Stage 1 ($Z_{\text{shk}}$) dan prediksi Stage 2.
   - Memvisualisasikan perubahan peluang ($\Delta P$ pada klasifikasi) atau perubahan nilai ($\Delta \hat{y}$ pada regresi) pada **8 tetangga terdekat** di peta *zoom-in* beserta grafik batang pembanding terhadap model a-spasial (`0.0000`).
