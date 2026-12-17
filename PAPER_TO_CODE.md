# Peta Paper ke Kode (`PAPER_TO_CODE.md`)

Dokumen ini memetakan konsep, persamaan, dan protokol eksperimen pada paper **TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling** (Gorishniy et al., ICLR 2025) ke implementasi aktual di repositori.

Ketiga notebook pada `notebooks/` ([`01_adult_california.ipynb`](notebooks/01_adult_california.ipynb), [`02_higgs_small.ipynb`](notebooks/02_higgs_small.ipynb), [`03_otto.ipynb`](notebooks/03_otto.ipynb)) berbagi kode implementasi yang sama dan hanya berbeda pada daftar `DATASETS`.

## 1. Pemetaan Bagian Paper ke Kode

| Bagian Paper | Konsep / Persamaan | Implementasi di Notebook | Bagian / Simbol |
| :--- | :--- | :--- | :--- |
| **§3.1 & Tabel 4** | Benchmark 4 dataset, ukuran split `train/val/test`, dan batch size | Bagian 2 & 3 | `BATCH`, `TABEL4`, verifikasi ukuran `Y_{train,val,test}.npy` |
| **§D.2 (Preprocessing)** | Pembuangan kolom konstan, `QuantileTransformer` (`output_distribution='normal'`) pada `train`, one-hot encoding kategorikal, fitur biner `{0,1}`, serta standardisasi target regresi | Bagian 4 | `baca()`, `siapkan()`, `ambil()` |
| **§3.2 (BatchEnsemble)** | Lapisan linear berbagi bobot utama $W$ dengan adapter rank-1 tidak berbagi $R, S, B$: $l_{\text{BE}}(X) = ((X \odot R)W) \odot S + B$ | Bagian 5 | `LinearBE.forward()` (`x = x * self.R; x = x @ self.W; x = x * self.S; return x + self.B`) |
| **§3.3 & Gambar 1 (MLP)** | Baseline MLP: $N$ blok `[Linear, ReLU, Dropout]` diikuti head linear | Bagian 5 | `Net` dengan `arch='mlp'`, `k=1` |
| **§3.3 & Gambar 1 (TabM)** | Ensemble $k=32$ submodel dengan blok pertama `R` acak (`±1` atau `N(0,1)`), adapter `R` blok berikutnya & seluruh `S` diinisialisasi deterministik `1`, bias per-member, dan head terpisah | Bagian 5 | `init_adapter()`, `Net` (`arch='tabm'`), `EnsembleHead` (`einsum('bkd,kdo->bko', ...)`) |
| **§3.3 & Gambar 1 (TabM-mini)** | Varian minimal yang hanya mempertahankan adapter `R` pertama dengan bias bersama (`bias='shared'`, `s=None`), lalu `nn.Linear` biasa pada blok berikutnya | Bagian 5 | `Net` dengan `arch='tabm-mini'` |
| **§3.3 (TabM-naive)** | BatchEnsemble dengan inisialisasi `±1` pada seluruh adapter `R` dan `S` di setiap blok | Bagian 5 | `Net` dengan `arch='tabm-naive'` (didefinisikan di kelas `Net`) |
| **§3.4, §A.2 & §D.8 (PLE)** | *Updated piecewise-linear embeddings* untuk fitur numerik dan inisialisasi adapter pertama `R ~ N(0, 1)` | Bagian 5 & 9 | `buat_embedding()` memakai `rtdl_num_embeddings.PiecewiseLinearEmbeddings(..., activation=False, version='B')`, `r1 = 'normal'` |
| **§3.3 & §3.4 (Batching)** | Batch latih diacak independen per submodel (non-shared batches) | Bagian 6 | `urutan = torch.rand((n, k), device=device).argsort(dim=0)` di `latih()` |
| **§5.1 & §D.2 (Training)** | Loss rata-rata antar submodel (MSE / Cross-Entropy), optimizer `AdamW` tanpa LR schedule, gradient clipping `1.0`, early stopping `patience=16` berdasar skor ensemble `val` | Bagian 6 | `hitung_loss()`, `latih()`, `prediksi()`, `GRAD_CLIP=1.0`, `PATIENCE=16` |
| **§3.3, §5.1 & §D.3 (Evaluasi)** | Prediksi akhir = rata-rata prediksi $k$ submodel; evaluasi 15 random seed (`0..14`), pencatatan rata-rata skor individu submodel, perbandingan dengan Tabel 18 | Bagian 6, 7, 8, 12 | `SEEDS=list(range(15))`, `metrik()`, `metrik_individu()`, `PAPER`, `ringkasan()` |

## 2. Pemetaan Eksperimen Proyek

| ID | Eksperimen | Bagian Notebook | Penjelasan Singkat |
| :--- | :--- | :--- | :--- |
| **Utama** | `MLP` vs `TabM` | Bagian 8 | Reproduksi utama dengan 15 seed menggunakan konfigurasi dasar (`n_blocks=3`, `d_block=512`, `dropout=0.1`, `wd=3e-4`, `lr_mlp=1e-3`, `lr_tabm=2e-3`). |
| **E1** | `TabM-mini` vs `TabM†-mini` (PLE) | Bagian 9 | Menguji dampak *Piecewise-Linear Embeddings* (`n_bins=32`, `d_embedding=16`) pada fitur numerik. |
| **E2** | Deep Ensemble Antar-Seed (`×N`) | Bagian 11 | Merata-ratakan `test_pred` dari 15 seed (`×15`) tanpa pelatihan tambahan, dibandingkan dengan kolom *Ensemble* (`×5`) Tabel 18 paper. |
| **E3** | Tuning Learning Rate Ringan | Bagian 10 | Memilih `lr` terbaik pada `SEEDS[0]` dari grid 3 titik (`MLP`: `{3e-4, 6e-4, 1e-3}`; `TabM`: `{1e-3, 2e-3, 4e-3}`), lalu melatih ulang 15 seed. |

## 3. Catatan Teknis Implementasi

- `d_block = 512` adalah lebar *hidden layer*, bukan jumlah fitur dataset.
- Pada `adult`, 7 fitur kategorikal sumber menjadi 100 kolom one-hot + 1 fitur biner = 101 fitur pada `xo` (ditambah 6 fitur numerik pada `xn`).
- Proyek memakai konfigurasi arsitektur tetap agar komputasi terjangkau di Google Colab, berbeda dari paper yang melakukan tuning Optuna 50–100 iterasi per dataset (Tabel 6–8). Hal ini menjadi penyebab utama selisih skor pada beberapa varian seperti `TabM†-mini` di `adult` dan `california`.
