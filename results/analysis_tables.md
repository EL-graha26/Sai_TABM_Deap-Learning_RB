# Ringkasan Hasil Eksperimen & Analisis TabM
_Dibuat otomatis pada 2026-12-13 12:49:32_

## 1. Benchmark Utama vs Target Paper
| dataset | task | model | metric | n_seeds | test_mean | test_std | mean_individual_metric | mean_seconds | paper_15seed | capaian_pct | status_tubes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adult | binary | mlp | accuracy | 5 | 0.8561 | 0.0014 | 0.8561 | 28.4140 | 0.8540 | 100.2500 | Tercapai (>=95%) |
| adult | binary | tabm | accuracy | 5 | 0.8578 | 0.0007 | 0.8561 | 150.3999 | 0.8575 | 100.0400 | Tercapai (>=95%) |
| california | regression | mlp | RMSE | 5 | 0.4973 | 0.0060 | 0.4973 | 22.6088 | 0.4948 | 99.4900 | Tercapai (>=95%) |
| california | regression | tabm | RMSE | 5 | 0.4501 | 0.0023 | 0.4602 | 315.2763 | 0.4414 | 98.0700 | Tercapai (>=95%) |
| higgs-small | binary | mlp | accuracy | 5 | 0.7165 | 0.0028 | 0.7165 | 78.6814 | 0.7180 | 99.7900 | Tercapai (>=95%) |
| higgs-small | binary | tabm | accuracy | 5 | 0.7375 | 0.0012 | 0.7326 | 2117.1072 | 0.7394 | 99.7500 | Tercapai (>=95%) |
| otto | multiclass | mlp | accuracy | 5 | 0.7911 | 0.0025 | 0.7911 | 16.0005 | 0.8175 | 96.7700 | Tercapai (>=95%) |
| otto | multiclass | tabm | accuracy | 5 | 0.8059 | 0.0016 | 0.7712 | 1071.7083 | 0.8275 | 97.3900 | Tercapai (>=95%) |

## 2. Ablation Jumlah Submodel (k-sweep pada Adult)
| dataset | task | k | metric | n_seeds | test_mean | test_std | mean_individual_metric | mean_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adult | binary | 1 | accuracy | 3 | 0.8573 | 0.0004 | 0.8573 | 16.2438 |
| adult | binary | 4 | accuracy | 3 | 0.8561 | 0.0004 | 0.8535 | 23.6011 |
| adult | binary | 8 | accuracy | 3 | 0.8568 | 0.0010 | 0.8539 | 38.6612 |
| adult | binary | 16 | accuracy | 3 | 0.8577 | 0.0001 | 0.8556 | 71.7733 |
| adult | binary | 32 | accuracy | 3 | 0.8582 | 0.0003 | 0.8563 | 118.5949 |

## 3. Ablation Varian TabM (Adult)
| dataset | task | variant | metric | n_seeds | test_mean | test_std | mean_individual_metric | mean_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adult | binary | tabm | accuracy | 3 | 0.8582 | 0.0003 | 0.8563 | 118.6417 |
| adult | binary | tabm-mini | accuracy | 3 | 0.8572 | 0.0000 | 0.8547 | 118.3265 |
| adult | binary | tabm-naive | accuracy | 3 | 0.8560 | 0.0004 | 0.8551 | 224.1705 |
| adult | binary | tabm-shared-batches | accuracy | 3 | 0.8571 | 0.0003 | 0.8553 | 160.8036 |
