# Tubes Deep Learning: Reimplementasi Paper TabM (ICLR 2025)

Tugas Besar Pembelajaran Mendalam (IF25-40401), Teknik Informatika, Fakultas Teknologi Industri, Institut Teknologi Sumatera.

## Luaran

- **Repositori GitHub (tag `v1.0`):** `Sai_TABM_Deap-Learning_RB`
- **Laporan IEEE:** [`report/Laporan-Tubes-DL-RB- Kelompok_Sai.docx.pdf`](report/Laporan-Tubes-DL-RB-%20Kelompok_Sai.docx.pdf)
- **Slide Presentasi:** [`docs/slides/Slide-DL-RB- Kelompok_Sai.pdf`](docs/slides/Slide-DL-RB-%20Kelompok_Sai.pdf)
- **Video Presentasi (YouTube):** [Video_Presentasi_Sai_TABM_Deap-Learning_RB](https://www.youtube.com/watch?v=xcqWuqOTTwE)

## Kelompok

**Kelas:** RB — **Nama Kelompok:** Sai

| No | Nama | NIM |
| ---: | --- | ---: |
| 1 | Andini Rahma Kemala | 123140067 |
| 2 | Zahwa Natasya Hamzah | 123140069 |
| 3 | Hanifah Hasanah | 123140082 |
| 4 | Muhammad Piela Nugraha | 123140200 |

## Paper yang Direproduksi

- **Judul:** *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling* — ICLR 2025 ([OpenReview](https://openreview.net/forum?id=Sd4wYYOhmY))
- **Penulis:** Yury Gorishniy, Akim Kotelnikov, Artem Babenko
- **Kode penulis (rujukan):** [yandex-research/tabm](https://github.com/yandex-research/tabm)
- **Model yang direproduksi:** `MLP` (baseline), `TabM` (`k = 32`), `TabM-mini`, dan `TabM†-mini` (dengan *Piecewise-Linear Embeddings*)
- **Target reproduksi (Tabel 18 paper, 15 seed) dan ambang tercapai (>= 95%):**
  - **Adult** (Accuracy ↑): target `TabM` **0,8575** (ambang >= **0,8146**); `TabM†-mini` **0,8700**
  - **California Housing** (RMSE ↓): target `TabM` **0,4414** (ambang <= **0,4646**); `TabM†-mini` **0,4275**
  - **Higgs Small** (Accuracy ↑): target `TabM` **0,7394** (ambang >= **0,7024**); `TabM†-mini` **0,7361**
  - **Otto** (Accuracy ↑): target `TabM` **0,8275** (ambang >= **0,7861**); `TabM†-mini` **0,8342**

## Dataset

Data diunduh otomatis oleh notebook dari arsip publik Hugging Face [`rototoHF/tabm-data`](https://huggingface.co/datasets/rototoHF/tabm-data/resolve/main/data.tar), lalu hanya empat dataset terpilih yang diekstrak ke `data/`. Berkas data mentah tidak disimpan di repositori.

| Dataset | Tugas | Metrik | Train | Validation | Test | Fitur Sumber | Batch |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| `adult` | Klasifikasi biner (2 kelas) | Accuracy (↑) | 26.048 | 6.513 | 16.281 | 6 numerik, 1 biner, 7 kategorikal (menjadi 101 fitur non-numerik setelah one-hot) | 256 |
| `california` | Regresi | RMSE (↓) | 13.209 | 3.303 | 4.128 | 8 numerik | 256 |
| `higgs-small` | Klasifikasi biner (2 kelas) | Accuracy (↑) | 62.751 | 15.688 | 19.610 | 28 numerik | 512 |
| `otto` | Klasifikasi multikelas (9 kelas) | Accuracy (↑) | 39.601 | 9.901 | 12.376 | 93 numerik | 512 |

Detail pengunduhan dan preprocessing dapat dilihat pada [data/README.md](data/README.md).

## Struktur Repositori

```text
Sai_TABM_Deap-Learning_RB/
├── README.md                              # Dokumen utama repositori
├── PAPER_TO_CODE.md                       # Peta bagian paper ke kode
├── LICENSE                                # Lisensi MIT
├── requirements.txt                       # Daftar dependensi Python
├── .gitignore                             # Mengabaikan data/, *.tar, cache, checkpoint
├── paper/                                 # Ringkasan paper (PDF tidak di-commit)
├── data/                                  # Panduan unduhan & folder data lokal (diabaikan git)
├── notebooks/
│   ├── 01_adult_california.ipynb          # Reproduksi & eksperimen untuk Adult dan California
│   ├── 02_higgs_small.ipynb               # Reproduksi & eksperimen untuk Higgs Small
│   └── 03_otto.ipynb                      # Reproduksi & eksperimen untuk Otto
├── results/
│   ├── tables/                            # Folder tabel ringkasan CSV per dataset
│   └── figures/                           # Grafik perbandingan hasil proyek vs Tabel 18 paper
├── report/                                # Laporan IEEE (.pdf)
└── docs/
    ├── slides/                            # Slide presentasi (.pdf)
    └── video/                             # Tautan video presentasi YouTube
```

Pemetaan bagian paper ke fungsi di notebook tersedia pada [PAPER_TO_CODE.md](PAPER_TO_CODE.md).

## Baseline & Cara Menjalankan

Ketiga notebook memakai struktur kode yang sama dan hanya berbeda pada variabel `DATASETS`:
- **Framework & perangkat:** PyTorch + `rtdl_num_embeddings`, dijalankan di Google Colab (GPU CUDA dengan AMP `float16`).
- **Arsitektur seragam:** `n_blocks = 3`, `d_block = 512`, `dropout = 0.1`, `weight_decay = 3e-4`, `K = 32`.
- **Training:** `AdamW` tanpa learning rate schedule (`lr = 1e-3` untuk `MLP`, `lr = 2e-3` untuk varian `TabM`), gradient clipping `1.0`, `MAX_EPOCHS = 300`, dan early stopping `PATIENCE = 16` berdasarkan skor ensemble pada data validation.
- **Evaluasi:** Setiap konfigurasi dijalankan pada 15 random seed (`0..14`). Prediksi akhir dihitung dari rata-rata probabilitas softmax (klasifikasi) atau rata-rata nilai prediksi skala asli (regresi) dari 32 submodel.
- **Menjalankan ulang:** Buka notebook di `notebooks/` pada Google Colab dengan runtime GPU, lalu jalankan semua sel dari atas ke bawah. Hasil per seed disimpan sebagai berkas `.npz` agar tidak perlu melatih ulang dari awal bila sesi terputus.

## Eksperimen Tambahan (E1–E3)

Selain reproduksi `MLP` vs `TabM`, dijalankan tiga eksperimen tambahan pada keempat dataset (15 seed):

| ID | Eksperimen | Perlakuan Paper | Perubahan yang Dilakukan | Alasan Pengujian |
| --- | --- | --- | --- | --- |
| **E1** | Embedding PLE | `TabM†-mini` memakai *updated piecewise-linear embeddings* dengan tuning Optuna per dataset (§3.4, §D.8–D.9) | Membandingkan `TabM-mini` (tanpa embedding) vs `TabM†-mini` (`PiecewiseLinearEmbeddings(..., n_bins=32, d_embedding=16, activation=False, version='B')`, adapter pertama `R ~ N(0,1)`) | Menguji apakah penambahan PLE pada fitur numerik menaikkan kinerja `TabM-mini` ketika memakai hyperparameter seragam |
| **E2** | Deep ensemble antar-seed (`×N`) | Kolom *Ensemble* pada Tabel 18 menggabungkan 5 model independen (`×5`) | Merata-ratakan prediksi test dari 15 seed (`×15`) pada semua varian tanpa pelatihan ulang | Melihat apakah penggabungan antar-seed masih menaikkan skor di atas ensemble internal TabM (`k = 32`) |
| **E3** | Pencarian learning rate | Tuning Optuna 50–100 iterasi per dataset untuk beberapa hyperparameter sekaligus (§D.9–D.10) | Grid search 3 titik berdasarkan validation pada `SEEDS[0]` (`MLP`: `{3e-4, 6e-4, 1e-3}`; `TabM`: `{1e-3, 2e-3, 4e-3}`), lalu dilatih ulang 15 seed | Menguji pengaruh pemilihan `lr` per dataset, karena di paper `TabM` cenderung memakai `lr` lebih besar daripada `MLP` (§A.3) |

## Ringkasan Hasil (15 Seed)

Capaian dihitung terhadap kolom *Single model* Tabel 18 paper (kecuali baris `×N` terhadap kolom *Ensemble* Tabel 18):
- Klasifikasi (↑): `Capaian = (Hasil / Paper) × 100%`
- Regresi RMSE (↓): `Capaian = (Paper / Hasil) × 100%`

### 1. Reproduksi Utama, E1, dan E3 (Mean ± Std, 15 Seed)

| Dataset | Model | Eksperimen | Proyek (15 seed) | Rata-rata Submodel | Paper (Tabel 18) | Capaian (%) | Status |
| --- | --- | --- | :---: | :---: | :---: | :---: | --- |
| **Adult** (Acc ↑) | `MLP` | Reproduksi utama | `0.8532 ± 0.0018` | — | `0.8540` | 99,90% | Tercapai |
| | `TabM` | Reproduksi utama | `0.8568 ± 0.0006` | `0.8528` | `0.8575` | 99,91% | Tercapai |
| | `TabM-mini` | E1: Embedding PLE | `0.8570 ± 0.0009` | `0.8540` | `0.8598` | 99,68% | Tercapai |
| | `TabM†-mini` | E1: Embedding PLE | `0.8587 ± 0.0016` | `0.8552` | `0.8700` | 98,70% | Tercapai |
| | `MLP (lr=3e-4)` | E3: Tuning LR | `0.8547 ± 0.0017` | — | `0.8540` | 100,08% | Tercapai |
| | `TabM (lr=1e-3)` | E3: Tuning LR | `0.8573 ± 0.0012` | `0.8541` | `0.8575` | 99,98% | Tercapai |
| **California** (RMSE ↓) | `MLP` | Reproduksi utama | `0.5024 ± 0.0037` | — | `0.4948` | 98,49% | Tercapai |
| | `TabM` | Reproduksi utama | `0.4560 ± 0.0013` | `0.4783` | `0.4414` | 96,80% | Tercapai |
| | `TabM-mini` | E1: Embedding PLE | `0.4517 ± 0.0016` | `0.4743` | `0.4479` | 99,15% | Tercapai |
| | `TabM†-mini` | E1: Embedding PLE | `0.4462 ± 0.0026` | `0.4726` | `0.4275` | 95,80% | Tercapai |
| | `MLP (lr=1e-3)` | E3: Tuning LR | `0.5024 ± 0.0037` | — | `0.4948` | 98,49% | Tercapai |
| | `TabM (lr=4e-3)` | E3: Tuning LR | `0.4543 ± 0.0019` | `0.4797` | `0.4414` | 97,17% | Tercapai |
| **Higgs Small** (Acc ↑) | `MLP` | Reproduksi utama | `0.7136 ± 0.0020` | — | `0.7180` | 99,39% | Tercapai |
| | `TabM` | Reproduksi utama | `0.7361 ± 0.0009` | `0.7229` | `0.7394` | 99,55% | Tercapai |
| | `TabM-mini` | E1: Embedding PLE | `0.7325 ± 0.0014` | `0.7160` | `0.7338` | 99,83% | Tercapai |
| | `TabM†-mini` | E1: Embedding PLE | `0.7314 ± 0.0010` | `0.7156` | `0.7361` | 99,36% | Tercapai |
| | `MLP (lr=6e-4)` | E3: Tuning LR | `0.7116 ± 0.0020` | — | `0.7180` | 99,10% | Tercapai |
| | `TabM (lr=4e-3)` | E3: Tuning LR | `0.7389 ± 0.0009` | `0.7272` | `0.7394` | 99,93% | Tercapai |
| **Otto** (Acc ↑) | `MLP` | Reproduksi utama | `0.7988 ± 0.0025` | — | `0.8175` | 97,72% | Tercapai |
| | `TabM` | Reproduksi utama | `0.8226 ± 0.0014` | `0.7939` | `0.8275` | 99,41% | Tercapai |
| | `TabM-mini` | E1: Embedding PLE | `0.8230 ± 0.0012` | `0.7925` | `0.8282` | 99,37% | Tercapai |
| | `TabM†-mini` | E1: Embedding PLE | `0.8286 ± 0.0013` | `0.7997` | `0.8342` | 99,32% | Tercapai |
| | `MLP (lr=3e-4)` | E3: Tuning LR | `0.8003 ± 0.0016` | — | `0.8175` | 97,90% | Tercapai |
| | `TabM (lr=4e-3)` | E3: Tuning LR | `0.8229 ± 0.0011` | `0.7938` | `0.8275` | 99,44% | Tercapai |

### 2. Eksperimen E2: Deep Ensemble Antar-Seed (`×15` di Proyek vs `×5` di Paper)

| Dataset | `MLP ×N` | `TabM ×N` | `TabM-mini ×N` | `TabM†-mini ×N` | `MLP (lr) ×N` | `TabM (lr) ×N` | Terbaik Proyek (vs Paper `×5`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **Adult** (Acc ↑) | `0.8573` | `0.8571` | `0.8568` | **`0.8600`** | `0.8578` | `0.8573` | `TabM†-mini ×N`: **0,8600** (paper `0.8701`, 98,84%) |
| **California** (RMSE ↓) | `0.4881` | `0.4542` | `0.4492` | **`0.4429`** | `0.4881` | `0.4521` | `TabM†-mini ×N`: **0,4429** (paper `0.4244`, 95,83%) |
| **Higgs Small** (Acc ↑) | `0.7214` | `0.7372` | `0.7335` | `0.7329` | `0.7204` | **`0.7404`** | `TabM (lr) ×N`: **0,7404** (paper `0.7409`, 99,93%) |
| **Otto** (Acc ↑) | `0.8154` | `0.8253` | `0.8251` | **`0.8289`** | `0.8128` | `0.8246` | `TabM†-mini ×N`: **0,8289** (paper `0.8356`, 99,20%) |

Grafik perbandingan hasil tiap dataset tersedia pada `results/figures/` ([`adult_akurasi.png`](results/figures/adult_akurasi.png), [`california_rmse.png`](results/figures/california_rmse.png), [`higgs-small_akurasi.png`](results/figures/higgs-small_akurasi.png), [`otto_akurasi.png`](results/figures/otto_akurasi.png)).

### Analisis Selisih & Keterbatasan

1. **Hyperparameter seragam vs tuning Optuna:** Paper melakukan tuning 50–100 iterasi per dataset (*depth*, *width*, *dropout*, *weight decay*, *PLE bins*, dan *lr*), sedangkan proyek memakai satu konfigurasi tetap (`n_blocks=3`, `d_block=512`, `dropout=0.1`, `wd=3e-4`, `n_bins=32`, `d_embedding=16`). Pada Adult dengan PLE (`TabM†-mini`), setelan tetap tersebut berhenti dini di epoch 1–5 pada beberapa seed sehingga hasilnya `0.8587` vs paper `0.8700`.
2. **Perbedaan preprocessing & weight decay:** Khusus pada dataset Otto, proyek memakai *quantile transformation*, sedangkan konfigurasi resmi paper tidak memakai normalisasi tersebut untuk kasus tertentu (§D.2). Selain itu, `weight_decay` di `AdamW` ikut diterapkan ke bias dan parameter adapter.
3. **Kinerja submodel vs ensemble (§5.1):** Rata-rata skor individu submodel `TabM` selalu lebih rendah daripada prediksi gabungannya (`Adult` `0.8528` vs `0.8568`; `California` `0.4783` vs `0.4560`; `Higgs Small` `0.7229` vs `0.7361`; `Otto` `0.7939` vs `0.8226`).
4. **Keterbatasan E2 & E3:** Deep ensemble E2 menggabungkan 15 seed (`×15`), sedangkan angka *Ensemble* pada Tabel 18 paper berasal dari 5 seed (`×5`), sehingga tidak setara langsung. Pada E3, pemilihan `lr` hanya berdasar satu seed (`SEEDS[0]`), yang membuat `MLP` pada Higgs Small turun tipis (`0.7136` → `0.7116`).
