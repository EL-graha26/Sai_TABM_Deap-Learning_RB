# Tubes Deep Learning: Reimplementasi Paper TabM (ICLR 2025)

Tugas Besar Pembelajaran Mendalam (IF25-40401), Teknik Informatika, Fakultas Teknologi Industri, Institut Teknologi Sumatera.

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
- **Model target:** `MLP` (baseline), `TabM` ($k=32$), `TabM-mini`, dan `TabM†-mini` (dengan *Piecewise-Linear Embeddings*)
- **Target reproduksi (Tabel 18 paper, 15 seed):**
  - **Adult** (Accuracy $\uparrow$): target `TabM` **0,8575** (ambang $\ge 95\%$: **0,8146**); `TabM†-mini` **0,8700**
  - **California** (RMSE $\downarrow$): target `TabM` **0,4414** (ambang $\ge 95\%$: $\le$ **0,4646**); `TabM†-mini` **0,4275**
  - **Higgs Small** (Accuracy $\uparrow$): target `TabM` **0,7394** (ambang $\ge 95\%$: **0,7024**); `TabM†-mini` **0,7361**
  - **Otto** (Accuracy $\uparrow$): target `TabM` **0,8275** (ambang $\ge 95\%$: **0,7861**); `TabM†-mini` **0,8342**

## Dataset (Publik)

Arsip dataset diambil otomatis oleh notebook dari Hugging Face: [`rototoHF/tabm-data`](https://huggingface.co/datasets/rototoHF/tabm-data/resolve/main/data.tar) (`data/data.tar`), lalu hanya folder dataset terpilih yang diekstrak. Data mentah tidak disimpan di repositori.

| Dataset | Tugas | Metrik | Train | Validation | Test | Fitur Sumber | Batch |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| `adult` | Klasifikasi biner (2 kelas) | Accuracy ($\uparrow$) | 26.048 | 6.513 | 16.281 | 6 numerik, 1 biner, 7 kategorikal (101 fitur lain setelah one-hot) | 256 |
| `california` | Regresi | RMSE ($\downarrow$) | 13.209 | 3.303 | 4.128 | 8 numerik | 256 |
| `higgs-small` | Klasifikasi biner (2 kelas) | Accuracy ($\uparrow$) | 62.751 | 15.688 | 19.610 | 28 numerik | 512 |
| `otto` | Klasifikasi multikelas (9 kelas) | Accuracy ($\uparrow$) | 39.601 | 9.901 | 12.376 | 93 numerik | 512 |

Cara menyiapkan data dan rincian preprocessing dapat dilihat pada [data/README.md](data/README.md).

## Struktur Repositori

```text
Sai_TABM_Deap-Learning_RB/
├── README.md                              # Dokumen ini
├── PAPER_TO_CODE.md                       # Peta bagian paper -> kode di notebook
├── LICENSE                                # Lisensi MIT
├── requirements.txt                       # Daftar dependensi Python
├── .gitignore                             # Mengabaikan data/, *.tar, cache, checkpoint
├── paper/                                 # Ringkasan paper (PDF tidak di-commit)
├── data/                                  # Panduan unduhan & folder data lokal (diabaikan git)
├── notebooks/
│   ├── 01_adult_california.ipynb          # Reproduksi + E1–E3 untuk Adult & California
│   ├── 02_higgs_small.ipynb               # Reproduksi + E1–E3 untuk Higgs Small
│   └── 03_otto.ipynb                      # Reproduksi + E1–E3 untuk Otto
├── results/
│   ├── tables/                            # Tempat tabel ringkasan CSV per dataset
│   └── figures/                           # Grafik perbandingan proyek vs Tabel 18 paper
├── report/                                # Laporan IEEE 4–6 halaman (PDF)
└── docs/
    ├── slides/                            # Slide presentasi final
    └── video/                             # Tautan video presentasi YouTube
```

Untuk pemetaan bagian paper ke fungsi implementasi, lihat [PAPER_TO_CODE.md](PAPER_TO_CODE.md).

## Baseline & Protokol Reproduksi

Ketiga notebook pada `notebooks/` menggunakan kode implementasi yang identik (hanya berbeda di variabel `DATASETS`):
- **Framework:** PyTorch + `rtdl_num_embeddings`, dijalankan di Google Colab dengan GPU CUDA dan AMP (`float16`).
- **Arsitektur dasar:** `n_blocks = 3`, `d_block = 512`, `dropout = 0.1`, `weight_decay = 3e-4`, jumlah submodel `K = 32`.
- **Optimasi:** `AdamW` tanpa learning rate schedule (`lr = 1e-3` untuk `MLP`, `lr = 2e-3` untuk `TabM`), gradient clipping `1.0`, `MAX_EPOCHS = 300`, early stopping `PATIENCE = 16` berdasarkan skor ensemble pada split validasi.
- **Evaluasi:** Dilatih dari awal pada **15 random seed (`0..14`)** per konfigurasi. Prediksi akhir ensemble dihitung dari rata-rata probabilitas softmax (klasifikasi) atau rata-rata prediksi skala asli (regresi) dari seluruh 32 submodel.
- **Menjalankan:** Buka notebook di `notebooks/` pada Google Colab (runtime GPU), lalu jalankan seluruh sel dari atas ke bawah. Hasil tiap seed di-cache otomatis sebagai berkas `.npz` di Google Drive (`/content/drive/MyDrive/tabm_hasil`) atau folder `hasil/` lokal.

## Eksperimen Tambahan (E1–E3)

Selain reproduksi utama `MLP` vs `TabM`, dijalankan 3 eksperimen tambahan pada keempat dataset dengan 15 seed (`0..14`):

| ID | Kategori | Yang Dilakukan Paper | Perubahan Kami | Alasan / Hipotesis |
| --- | --- | --- | --- | --- |
| **E1** | **Non-linear Feature Embeddings (PLE)** | `TabM†-mini` memakai *updated piecewise-linear embeddings* dengan tuning Optuna per dataset (§3.4, §D.8–D.9) | Membandingkan `TabM-mini` (tanpa embedding, adapter `R` hanya di blok pertama, `bias='shared'`) vs `TabM†-mini` (`PiecewiseLinearEmbeddings(..., n_bins=32, d_embedding=16, activation=False, version='B')`, adapter pertama `R ~ N(0,1)` sesuai §A.2) | Fitur numerik kontinyu sulit dipisahkan hanya oleh transformasi linear pertama; embedding PLE diharapkan memperkaya representasi fitur numerik pada model minimal `TabM-mini` |
| **E2** | **Deep Ensemble Antar-Seed (`×N`)** | Kolom *Ensemble* Tabel 18 menggabungkan **5** model independen (`×5`, §3.4) | Menggabungkan rata-rata prediksi **15 seed (`×15`)** untuk seluruh varian (`MLP`, `TabM`, `TabM-mini`, `TabM†-mini`, serta varian `lr terpilih`) tanpa pelatihan ulang | Menguji apakah keragaman inisialisasi dan urutan batch antar seed masih memberi peningkatan di atas parameter-efficient ensemble (`k=32`) |
| **E3** | **Tuning Learning Rate Ringan** | Tuning Optuna 50–100 iterasi per dataset untuk depth, width, dropout, wd, dan lr (§D.9–D.10) | Grid search 3 titik pada `SEEDS[0]` berdasarkan skor validasi (`MLP`: `{3e-4, 6e-4, 1e-3}`; `TabM`: `{1e-3, 2e-3, 4e-3}`), lalu dilatih ulang 15 seed | Paper mencatat `TabM` cenderung optimal pada `lr` lebih tinggi daripada `MLP` (§A.3); pemilihan `lr` per dataset diharapkan mengurangi selisih akibat konfigurasi tetap |

## Ringkasan Hasil (15 Seed)

Capaian dihitung terhadap kolom *Single model* Tabel 18 paper (kecuali baris `×N` terhadap kolom *Ensemble* Tabel 18):
- Klasifikasi ($\uparrow$): $\text{Capaian} = (\text{Proyek} / \text{Paper}) \times 100\%$
- Regresi RMSE ($\downarrow$): $\text{Capaian} = (\text{Paper} / \text{Proyek}) \times 100\%$

### 1. Reproduksi Utama & Eksperimen E1, E3 (Rata-rata ± Std, 15 Seed)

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

Grafik perbandingan tersimpan pada `results/figures/` ([`adult_akurasi.png`](results/figures/adult_akurasi.png), [`california_rmse.png`](results/figures/california_rmse.png), [`higgs-small_akurasi.png`](results/figures/higgs-small_akurasi.png), [`otto_akurasi.png`](results/figures/otto_akurasi.png)).

### Catatan Analisis Selisih & Keterbatasan

1. **Konfigurasi tetap vs Optuna:** Paper melakukan tuning hyperparameter Optuna (50–100 iterasi per dataset untuk *depth*, *width*, *dropout*, *weight decay*, *PLE bins*, dan *lr*), sedangkan proyek memakai arsitektur tetap (`n_blocks=3`, `d_block=512`, `dropout=0.1`, `wd=3e-4`, `n_bins=32`, `d_embedding=16`). Hal ini menjelaskan selisih pada `TabM†-mini` di Adult (mengalami *early stopping* dini pada epoch 1–5) dan California, serta `MLP` di Otto.
2. **Submodel lemah secara individu, kuat secara kolektif (§5.1):** Pada seluruh dataset, skor rata-rata submodel individual selalu lebih rendah daripada prediksi ensemble (`TabM` Otto: submodel `0.7939` vs ensemble `0.8226`; `TabM` California: `0.4783` vs `0.4560`), mengonfirmasi temuan utama paper tentang keragaman submodel.
3. **Perbedaan ukuran E2 & metrik Gain:** Eksperimen E2 menggabungkan **15 seed (`×15`)** sedangkan kolom *Ensemble* Tabel 18 paper memakai **5 seed (`×5`)**. Selain itu, grafik/tabel ringkasan proyek mengukur peningkatan regresi sebagai persentase penurunan RMSE langsung, bukan konversi $R^2$ seperti §3.1 paper.
4. **Efek E1 (PLE) & E3 (LR):** PLE (`TabM†-mini`) memberi peningkatan jelas pada Adult (`+0.0017`), California (`-0.0055` RMSE), dan Otto (`+0.0056`), namun sedikit turun pada Higgs Small (`-0.0011`). Pemilihan `lr` lebih tinggi (`4e-3`) meningkatkan `TabM` di California (`0.4560` $\rightarrow$ `0.4543`), Higgs Small (`0.7361` $\rightarrow$ `0.7389`), dan Otto (`0.8226` $\rightarrow$ `0.8229`), sejalan dengan §A.3 paper.

## Luaran

- **Repositori GitHub (tag `v1.0`):** `Sai_TABM_Deap-Learning_RB`
- **Laporan IEEE 4–6 halaman:** [`report/Laporan-Tubes-DL-RB- Kelompok_Sai.docx.pdf`](report/Laporan-Tubes-DL-RB-%20Kelompok_Sai.docx.pdf)
- **Slide Presentasi:** [`docs/slides/Slide-DL-RB- Kelompok_Sai.pdf`](docs/slides/Slide-DL-RB-%20Kelompok_Sai.pdf)
- **Video Presentasi (YouTube):** [Video_Presentasi_Sai_TABM_Deap-Learning_RB](https://www.youtube.com/watch?v=xcqWuqOTTwE)
