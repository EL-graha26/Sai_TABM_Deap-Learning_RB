# Ringkasan Paper Rujukan

Berkas PDF paper tidak di-commit ke repositori ini. Tautan resmi dan catatan ringkas disertakan di bawah ini sebagai acuan implementasi.

- **Judul:** *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*
- **Publikasi:** ICLR 2025
- **Penulis:** Yury Gorishniy, Akim Kotelnikov, Artem Babenko
- **Tautan:** [OpenReview](https://openreview.net/forum?id=Sd4wYYOhmY) | [Kode Resmi (`yandex-research/tabm`)](https://github.com/yandex-research/tabm)

## Inti Metode

1. **Parameter-Efficient Ensembling (`LinearBE`):** Satu model TabM merepresentasikan $k = 32$ submodel MLP implisit yang dilatih paralel dengan bobot utama $W$ dipakai bersama, sedangkan adapter rank-1 ($R, S, B$) tidak dipakai bersama:
   $$l_{\text{BE}}(X) = ((X \odot R)W) \odot S + B$$
2. **Varian Arsitektur:**
   - `TabM`: seluruh blok linear memakai adapter $R, S, B$, namun semua $R$ (kecuali blok pertama) dan seluruh $S$ diinisialisasi deterministik dengan $1$.
   - `TabM-mini`: hanya menyimpan adapter $R$ pada blok pertama dengan bias bersama (`bias='shared'`), tanpa adapter pada blok berikutnya.
   - `TabM†-mini`: `TabM-mini` yang dilengkapi *updated piecewise-linear embeddings* (PLE) untuk fitur numerik dan adapter pertama $R \sim \mathcal{N}(0, 1)$.
3. **Pelatihan & Evaluasi:** Dilatih pada 15 random seed dengan `AdamW` (tanpa learning rate schedule), gradient clipping `1.0`, early stopping (`patience = 16`) berdasarkan skor validasi **ensemble**, serta prediksi akhir berupa rata-rata prediksi $k$ submodel.
