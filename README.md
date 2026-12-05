# Reimplementasi TabM (ICLR 2025) — Kelompok Sai (RB)

Repositori Tugas Besar mata kuliah **Pembelajaran Mendalam (IF25-40401)** Kelas **RB**. Proyek ini fokus pada studi dan reimplementasi paper **TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling** (ICLR 2025) menggunakan dataset tabular **Adult**.

## Anggota Kelompok

| No | Nama | NIM |
| :---: | :--- | :---: |
| 1 | Andini Rahma Kemala | 123140067 |
| 2 | Zahwa Natasya Hamzah | 123140069 |
| 3 | Hanifah Hasanah | 123140082 |
| 4 | Muhammad Piela Nugraha | 123140200 |

## Tentang Proyek

Untuk data tabular, model *deep learning* biasanya masih kalah saing dengan GBDT dari sisi akurasi maupun efisiensi komputasi. Paper **TabM** (Yandex Research, ICLR 2025) menawarkan pendekatan berbasis **MLP** yang dimodifikasi memakai konsep *parameter-efficient ensembling* dari **BatchEnsemble**.

Bedanya dengan *ensemble* biasa yang melatih banyak MLP secara terpisah, TabM menjalankan *k* submodel sekaligus di dalam satu jaringan. Semua submodel memakai bobot utama yang sama (*shared weights*) dan hanya menambah sedikit parameter (*rank-1*) di tiap cabangnya. Di tugas besar ini, kami mereimplementasikan arsitektur TabM tersebut dan mengujinya untuk klasifikasi pada dataset **Adult**.
## Tujuan

1. Memahami cara kerja *parameter-efficient ensembling* dan inisialisasi pada arsitektur TabM.
2. Mereimplementasikan alur pelatihan TabM beserta baseline **MLP** agar hasilnya dapat direproduksi.
3. Mengevaluasi performa model pada dataset **Adult** (metrik *Accuracy* dan *ROC-AUC*).
4. Menganalisis perbandingan performa, efisiensi parameter, pengaruh jumlah submodel (*k*), serta dinamika *overfitting* terhadap baseline.

## Referensi & Sumber Daya

- **Paper (ICLR 2025 — OpenReview):** [TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling](https://openreview.net/forum?id=Sd4wYYOhmY) ([PDF](https://openreview.net/pdf?id=Sd4wYYOhmY))
- **Repo Resmi:** [yandex-research/tabm](https://github.com/yandex-research/tabm)
- **Dataset Adult:** [rototoHF/tabm-data (Hugging Face)](https://huggingface.co/datasets/rototoHF/tabm-data)

## Fokus Reimplementasi

- **Preprocessing Data:** Memuat dataset Adult, pengolahan fitur numerik & kategorikal, serta *split* data (*train/val/test*).
- **Model:** Implementasi baseline **MLP** dan **TabM** (termasuk varian **TabM-mini** jika diperlukan) dengan konfigurasi *k* submodel.
- **Training & Tuning:** Eksperimen *hyperparameter* di set validasi dan pelatihan ulang pada beberapa *random seed*.
- **Evaluasi:** Perbandingan metrik uji, kurva pelatihan, dan efisiensi parameter antar model.

## Timeline Pengerjaan

*(Tanggal akan disesuaikan dengan jadwal resmi tugas besar)*

| Tahap | Kegiatan | Tenggat | Status |
| :---: | :--- | :---: | :---: |
| 1 | Penentuan paper, dataset, & inisialisasi repo | `[Tanggal]` | Selesai |
| 2 | Studi paper & metodologi TabM | `[Tanggal]` | Berjalan |
| 3 | Pengecekan 1 — Preprocessing & baseline MLP | `[Tanggal]` | Belum |
| 4 | Reimplementasi TabM & eksperimen awal | `[Tanggal]` | Belum |
| 5 | Pengecekan 2 — Tuning & evaluasi model | `[Tanggal]` | Belum |
| 6 | Finalisasi kode, laporan, & presentasi akhir | `[Tanggal]` | Belum |

---

*Dibuat untuk keperluan akademik mata kuliah Pembelajaran Mendalam (IF25-40401). Kredit penuh untuk arsitektur dan kode referensi asli milik penulis paper TabM (Yandex Research, ICLR 2025).*
