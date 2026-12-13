# peta paper ke kode

Dokumen ini menunjukkan lokasi bagian utama implementasi. Kode model dan
training adalah reimplementasi proyek; hasilnya tidak otomatis sama dengan
reproduksi resmi karena preprocessing dan jumlah seed dapat berbeda.

| Konsep | Implementasi |
| --- | --- |
| BatchEnsemble dengan bobot utama bersama dan adapter rank-1 | `LinearBatchEnsemble` di `src/models.py` |
| TabM dengan inisialisasi adapter sesuai paper | `arch_type="tabm"` di `src/models.py` |
| TabM-mini dengan adapter pada blok pertama | `arch_type="tabm-mini"` di `src/models.py` |
| BatchEnsemble dengan inisialisasi acak | `arch_type="tabm-naive"` di `src/models.py` |
| MLP baseline dan ensemble tanpa weight sharing | `arch_type="mlp"` dan `arch_type="tabm-packed"` di `src/models.py` |
| Prediksi ensemble, loss, early stopping, accuracy dan RMSE | `src/train.py` |
| Memuat split dan fit preprocessing hanya pada train | `src/data.py` |
| Benchmark, sweep jumlah submodel, dan ablation varian | `src/experiments.py` |

`d_block` adalah lebar hidden layer, bukan jumlah fitur dataset. Higgs Small
memiliki 28 fitur sumber dan Otto 93; konfigurasi modelnya memakai
`d_block=944` dan `d_block=976`. Fitur kategorikal Adult menjadi 107 kolom
setelah one-hot encoding.

Eksperimen Piecewise-Linear Embeddings belum termasuk dalam implementasi ini.
Varian tersebut opsional dan memerlukan preprocessing serta evaluasi tersendiri.
