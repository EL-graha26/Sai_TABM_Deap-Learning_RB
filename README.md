# reimplementasi tabm

Proyek tugas besar Pembelajaran Mendalam ini mengimplementasikan baseline MLP
dan beberapa varian TabM dengan PyTorch. Data benchmark disimpan lokal di folder
`data/`; eksperimen dapat dijalankan dari notebook maupun terminal tanpa Google
Colab.

## identitas proyek

Mata kuliah Pembelajaran Mendalam (IF25-40401), kelas RB.

| Anggota | NIM |
| --- | ---: |
| Andini Rahma Kemala | 123140067 |
| Zahwa Natasya Hamzah | 123140069 |
| Hanifah Hasanah | 123140082 |
| Muhammad Piela Nugraha | 123140200 |

Paper utama: [TabM: Advancing Tabular Deep Learning with Parameter-Efficient
Ensembling](https://openreview.net/forum?id=Sd4wYYOhmY), ICLR 2025.
Implementasi referensi tersedia di [yandex-research/tabm](https://github.com/yandex-research/tabm).

## alur kerja

1. Siapkan Python 3.12 dan PyTorch yang sesuai dengan GPU lokal.
2. Jalankan `notebooks/01_data.ipynb` atau `python -m src.prepare_data` untuk
   mengunduh arsip, mengekstrak empat dataset terpilih, dan memeriksa datanya.
3. Jalankan `notebooks/02_experiments.ipynb` atau perintah CLI di bawah.
4. Buka `notebooks/03_analysis.ipynb` untuk membuat tabel dan grafik hasil.

Jika memasang PyTorch CUDA di Windows, pasang build CUDA terlebih dahulu, lalu
dependensi lainnya:

```powershell
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Pastikan interpreter/kernel yang dipakai adalah environment tersebut dan
`torch.cuda.is_available()` bernilai `True`. GPU terdeteksi tidak menjamin
benchmark lokal lebih cepat daripada GPU cloud; durasi aktual disimpan per run.

## dataset lokal

`src/prepare_data.py` mengambil arsip dari
[Hugging Face](https://huggingface.co/datasets/rototoHF/tabm-data) hanya jika
dataset yang diperlukan belum lengkap dan arsip belum tersedia. Arsip yang
diunduh disimpan sebagai `data/data.tar`; hanya folder dataset terpilih yang
diekstrak.

| Dataset | Tugas | Train | Validation | Test | Fitur sumber |
| --- | --- | ---: | ---: | ---: | --- |
| Adult | klasifikasi biner | 26.048 | 6.513 | 16.281 | 6 numerik, 1 biner, 7 kategorikal (arsip aktual; Table 4 paper: 8) |
| Higgs Small | klasifikasi biner | 62.751 | 15.688 | 19.610 | 28 numerik |
| California | regresi | 13.209 | 3.303 | 4.128 | 8 numerik |
| Otto | klasifikasi 9 kelas | 39.601 | 9.901 | 12.376 | 93 numerik |

`data/` dan arsip unduhan tidak dimasukkan ke Git; sedangkan `results/`
(ringkasan JSON/CSV, log pipeline, tabel analisis, dan grafik PNG) disimpan sebagai
bukti reproduksi. Jalankan persiapan data
lagi dengan aman: folder yang sudah lengkap akan dipakai kembali, sedangkan
folder yang tidak lengkap tidak ditimpa diam-diam.

## struktur proyek

```text
src/
  prepare_data.py   unduh arsip dan ekstrak dataset terpilih
  data.py           baca split, preprocessing, dan encoding target
  models.py         MLP, TabM, TabM-mini, TabM-naive, dan TabM-packed
  train.py          loop training, early stopping, dan metrik
  experiments.py    benchmark, k-sweep, ablation, dan CLI
notebooks/
  01_data.ipynb         persiapan dan audit dataset
  02_experiments.ipynb  eksperimen utama dan ablation
  03_analysis.ipynb     tabel serta grafik hasil
data/                   data lokal, diabaikan oleh Git
results/                JSON/CSV, log pipeline, tabel, dan grafik bukti eksperimen
```

Untuk hubungan komponen dengan paper, lihat [PAPER_TO_CODE.md](PAPER_TO_CODE.md).
Training memakai AdamW, gradient clipping, early stopping berdasarkan skor
validasi ensemble, dan rata-rata prediksi submodel. Target California
distandardisasi dari split train; skor akhirnya dikembalikan ke skala RMSE asli.
Pengukuran `seconds` menyinkronkan CUDA sebelum dan sesudah evaluasi agar
durasi GPU tidak hanya menghitung waktu peluncuran operasi secara asynchronous.

## menjalankan eksperimen

Perintah berikut dijalankan dari root repositori. Bentuk `python -m` menjaga
impor package tetap konsisten; `python src\experiments.py` juga didukung.

```powershell
# benchmark utama: mlp dan tabm, empat dataset, lima seed
python -m src.experiments --mode main --datasets adult higgs-small california otto --seeds 0 1 2 3 4 --device cuda

# pengaruh jumlah submodel pada adult
python -m src.experiments --mode k-sweep --datasets adult --k-values 1 4 8 16 32 --seeds 0 1 2 --device cuda

# bandingkan varian pada adult dengan tiga seed
python -m src.experiments --mode variant-ablation --datasets adult --variants tabm tabm-shared-batches tabm-mini tabm-naive --seeds 0 1 2 --device cuda
```

`--device auto` memilih CUDA jika tersedia dan CPU jika tidak. Hasil tiap seed
disimpan agar proses yang terputus dapat dilanjutkan dengan konfigurasi sama.
Nama file hasil yang sudah ada hanya dapat digunakan kembali jika metadata
konfigurasinya cocok.

Varian shared-batches pada eksperimen ini berarti `tabm` dengan
`share_batches=True`; tiga
varian lainnya memakai pengaturan batch sesuai konfigurasi masing-masing.
Benchmark utama memakai konfigurasi tetap, bukan tuning ulang Optuna.
California dilaporkan dengan RMSE (lebih rendah lebih baik); dataset klasifikasi
dilaporkan dengan accuracy (lebih tinggi lebih baik). Jumlah seed proyek perlu
disebutkan apa adanya dan tidak diklaim sebagai 15-seed reproduction.

Eksperimen Piecewise-Linear Embeddings pada TabM-mini belum ditambahkan. Itu
pengembangan opsional, bukan
prasyarat untuk menjalankan benchmark dan ablation yang tercantum di atas.

## pengujian

Jalankan pengujian terarah dengan:

```powershell
python -m unittest discover -s tests -v
```
