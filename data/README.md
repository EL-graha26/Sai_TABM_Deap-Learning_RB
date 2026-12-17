# Panduan Dataset (`data/`)

Folder ini digunakan untuk menyimpan dataset benchmark lokal saat menjalankan notebook. Berkas data mentah (`.npy`, `info.json`, dan arsip `tabm-data.tar`) diabaikan oleh Git agar repositori tetap ringan.

## Sumber Unduhan

- **Arsip resmi benchmark TabM:** [`rototoHF/tabm-data`](https://huggingface.co/datasets/rototoHF/tabm-data/resolve/main/data.tar)
- Di dalam notebook (`notebooks/01_adult_california.ipynb`, `notebooks/02_higgs_small.ipynb`, `notebooks/03_otto.ipynb`), sel **3. siapkan dataset** mengunduh `tabm-data.tar` secara otomatis jika folder dataset belum tersedia di `data/` dan mengekstrak dataset yang diperlukan saja.

## Rincian 4 Dataset Terpilih (Tabel 4 Paper)

| Dataset | Tugas | Metrik | Train | Validation | Test | Fitur Sumber | Batch |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| `adult` | Klasifikasi biner (2 kelas) | Accuracy ($\uparrow$) | 26.048 | 6.513 | 16.281 | 6 numerik, 1 biner, 7 kategorikal (101 fitur lain setelah one-hot) | 256 |
| `california` | Regresi | RMSE ($\downarrow$) | 13.209 | 3.303 | 4.128 | 8 numerik | 256 |
| `higgs-small` | Klasifikasi biner (2 kelas) | Accuracy ($\uparrow$) | 62.751 | 15.688 | 19.610 | 28 numerik | 512 |
| `otto` | Klasifikasi multikelas (9 kelas) | Accuracy ($\uparrow$) | 39.601 | 9.901 | 12.376 | 93 numerik | 512 |

## Ringkasan Preprocessing (`siapkan()`)

Seluruh statistik preprocessing dihitung **hanya dari split `train`** untuk mencegah kebocoran data (*data leakage*):
1. Fitur numerik konstan (`std == 0` pada `train`) dibuang.
2. Fitur numerik dinormalisasi dengan `QuantileTransformer(..., output_distribution='normal')` dan sedikit derau Gaussian (`1e-5`, seed `0`).
3. Fitur biner dipertahankan sebagai `{0, 1}` bertipe `float32`; fitur kategorikal diubah dengan `OneHotEncoder(handle_unknown='ignore')`.
4. Untuk tugas regresi (`california`), target `Y` distandardisasi menggunakan mean dan std `train` saat pelatihan, lalu prediksi dikembalikan ke skala asli saat evaluasi RMSE.
