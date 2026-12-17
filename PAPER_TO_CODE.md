# Peta Paper ke Kode (`PAPER_TO_CODE.md`)

Dokumen ini memetakan bagian paper **TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling** (Gorishniy et al., ICLR 2025) ke implementasi pada repositori.

Ketiga notebook di `notebooks/` ([`01_adult_california.ipynb`](notebooks/01_adult_california.ipynb), [`02_higgs_small.ipynb`](notebooks/02_higgs_small.ipynb), [`03_otto.ipynb`](notebooks/03_otto.ipynb)) memakai kode model, preprocessing, dan training yang sama; perbedaannya hanya pada daftar `DATASETS`.

## 1. Pemetaan Bagian Paper ke Kode

| Bagian Paper | Konsep / Persamaan | Lokasi di Notebook | Simbol / Fungsi |
| :--- | :--- | :--- | :--- |
| **§3.1 & Tabel 4** | Dataset benchmark, ukuran split `train/val/test`, dan batch size | Bagian 2 & 3 | `BATCH`, `TABEL4`, pemeriksaan `Y_{train,val,test}.npy` |
| **§D.2 (Preprocessing)** | Buang fitur konstan, `QuantileTransformer` ke distribusi normal pada `train`, one-hot kategorikal, biner `{0,1}`, dan standardisasi target regresi | Bagian 4 | `baca()`, `siapkan()`, `ambil()` |
| **§3.2 (BatchEnsemble)** | Lapisan linear berbagi bobot utama `W` dengan adapter rank-1 `R, S, B`: `((X * R) @ W) * S + B` | Bagian 5 | `LinearBE.forward()` |
| **§3.3 & Gambar 1 (MLP)** | Baseline MLP: `N` blok `[Linear, ReLU, Dropout]` diikuti head linear | Bagian 5 | `Net` (`arch='mlp'`, `k=1`) |
| **§3.3 & Gambar 1 (TabM)** | Ensemble `k = 32` submodel: blok pertama `R` acak (`±1` atau normal), `R` blok berikutnya & seluruh `S` diinisialisasi `1`, bias per-member, dan head terpisah per submodel | Bagian 5 | `init_adapter()`, `Net` (`arch='tabm'`), `EnsembleHead` |
| **§3.3 & Gambar 1 (TabM-mini)** | Varian minimal yang hanya memakai adapter `R` pertama dengan bias bersama (`bias='shared'`, `s=None`), blok berikutnya `nn.Linear` biasa | Bagian 5 | `Net` (`arch='tabm-mini'`) |
| **§3.3 (TabM-naive)** | BatchEnsemble dengan inisialisasi `±1` pada seluruh `R` dan `S` di setiap blok | Bagian 5 | `Net` (`arch='tabm-naive'`) |
| **§3.4, §A.2 & §D.8 (PLE)** | *Piecewise-linear embeddings* pada fitur numerik dan inisialisasi adapter pertama `R ~ N(0, 1)` | Bagian 5 & 9 | `buat_embedding()` dengan `rne.PiecewiseLinearEmbeddings(..., activation=False, version='B')`, `r1 = 'normal'` |
| **§3.3 & §3.4 (Batching)** | Urutan batch latih diacak terpisah untuk tiap submodel | Bagian 6 | `urutan = torch.rand((n, k), device=device).argsort(dim=0)` di `latih()` |
| **§5.1 & §D.2 (Training)** | Loss rata-rata antar submodel (MSE / Cross-Entropy), `AdamW` tanpa LR schedule, gradient clipping `1.0`, early stopping `patience=16` berdasarkan skor ensemble `val` | Bagian 6 | `hitung_loss()`, `latih()`, `prediksi()`, `GRAD_CLIP=1.0`, `PATIENCE=16` |
| **§3.3, §5.1 & §D.3 (Evaluasi)** | Prediksi akhir = rata-rata prediksi `k` submodel; evaluasi 15 seed (`0..14`), pencatatan rata-rata skor submodel individu, perbandingan dengan Tabel 18 | Bagian 6, 7, 8, 12 | `SEEDS=list(range(15))`, `metrik()`, `metrik_individu()`, `PAPER`, `ringkasan()` |

## 2. Pemetaan Eksperimen

| ID | Eksperimen | Bagian Notebook | Keterangan |
| :--- | :--- | :--- | :--- |
| **Utama** | `MLP` vs `TabM` | Bagian 8 | Reproduksi utama dengan 15 seed (`n_blocks=3`, `d_block=512`, `dropout=0.1`, `wd=3e-4`, `lr_mlp=1e-3`, `lr_tabm=2e-3`). |
| **E1** | `TabM-mini` vs `TabM†-mini` (PLE) | Bagian 9 | Menguji efek *Piecewise-Linear Embeddings* (`n_bins=32`, `d_embedding=16`) pada fitur numerik. |
| **E2** | Deep ensemble antar-seed (`×N`) | Bagian 11 | Merata-ratakan `test_pred` dari 15 seed (`×15`), dibandingkan dengan kolom *Ensemble* (`×5`) Tabel 18 paper. |
| **E3** | Tuning learning rate ringan | Bagian 10 | Memilih `lr` terbaik pada `SEEDS[0]` dari grid 3 titik (`MLP`: `{3e-4, 6e-4, 1e-3}`; `TabM`: `{1e-3, 2e-3, 4e-3}`), lalu dilatih ulang 15 seed. |

## 3. Catatan Perbedaan Implementasi

- `d_block = 512` adalah lebar *hidden layer*, bukan jumlah fitur dataset.
- Pada `adult`, 7 fitur kategorikal sumber menjadi 100 kolom one-hot + 1 fitur biner = 101 kolom pada `xo`, ditambah 6 fitur numerik pada `xn`.
- Proyek memakai konfigurasi hyperparameter seragam dan *quantile transformation* pada seluruh dataset (termasuk `otto`), sedangkan paper melakukan tuning Optuna per dataset dan menyesuaikan normalisasi pada kasus tertentu (§D.2, §D.9–D.10). Selain itu, `weight_decay` pada `AdamW` juga berlaku pada parameter bias dan adapter.
