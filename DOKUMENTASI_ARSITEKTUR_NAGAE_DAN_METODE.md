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
