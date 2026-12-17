# Panduan Dataset (`data/`)

Folder ini menyimpan dataset benchmark lokal saat menjalankan notebook. Berkas data mentah (`.npy`, `info.json`, dan arsip `tabm-data.tar`) diabaikan oleh Git agar ukuran repositori tetap kecil.

## Sumber Unduhan

- **Arsip dataset:** [`rototoHF/tabm-data`](https://huggingface.co/datasets/rototoHF/tabm-data/resolve/main/data.tar)
- Di dalam notebook (`notebooks/01_adult_california.ipynb`, `notebooks/02_higgs_small.ipynb`, `notebooks/03_otto.ipynb`), bagian **3. siapkan dataset** otomatis mengunduh `tabm-data.tar` bila folder dataset belum ada di `data/` dan mengekstrak dataset yang diperlukan saja.

## Rincian 4 Dataset Terpilih (Tabel 4 Paper)

| Dataset | Tugas | Metrik | Train | Validation | Test | Fitur Sumber | Batch |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| `adult` | Klasifikasi biner (2 kelas) | Accuracy (↑) | 26.048 | 6.513 | 16.281 | 6 numerik, 1 biner, 7 kategorikal (101 fitur non-numerik setelah one-hot) | 256 |
| `california` | Regresi | RMSE (↓) | 13.209 | 3.303 | 4.128 | 8 numerik | 256 |
| `higgs-small` | Klasifikasi biner (2 kelas) | Accuracy (↑) | 62.751 | 15.688 | 19.610 | 28 numerik | 512 |
| `otto` | Klasifikasi multikelas (9 kelas) | Accuracy (↑) | 39.601 | 9.901 | 12.376 | 93 numerik | 512 |

## Ringkasan Preprocessing (`siapkan()`)

Seluruh parameter preprocessing dihitung **hanya dari split `train`**:
1. Kolom numerik konstan (`std == 0` pada `train`) dibuang.
2. Fitur numerik dinormalisasi dengan `QuantileTransformer(..., output_distribution='normal')` dan derau Gaussian kecil (`1e-5`, seed `0`).
3. Fitur biner dipertahankan bernilai `{0, 1}` bertipe `float32`; fitur kategorikal diubah dengan `OneHotEncoder(handle_unknown='ignore')`.
4. Pada `california`, target `Y` distandardisasi memakai mean dan std `train` saat training, lalu prediksi dikembalikan ke skala asli untuk menghitung RMSE.
