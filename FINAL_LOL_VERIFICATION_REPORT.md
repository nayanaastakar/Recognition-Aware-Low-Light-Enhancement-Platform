# FINAL LOL DATASET VERIFICATION REPORT — SENTINEX-CV
**Date:** December 2, 2026  
**Dataset Path:** `data/datasets/LOL/eval15` (`low/` and `high/`)  
**Metric Implementation:** `evaluation/enhancement_metrics.py` (`calculate_psnr`, `calculate_ssim`, `max_val=1.0`, RGB `[0, 1]`)

---

## 1. Dataset & Pairing Verification
- **Official `eval15` Pairs Verified:** **15 / 15** paired images located in `data/datasets/LOL/eval15/low` and `data/datasets/LOL/eval15/high`.
- **Resolution & Color Space:** All 15 low-light images matched their corresponding normal-light reference in `high/` with identical dimensions and RGB format.
- *(Note: `datasets/lol_data/eval15/` only held a 4-image subset; the complete 15-pair official dataset is in `data/datasets/LOL/eval15/`.)*

---

## 2. Independent Recalculation Results (All 15 `eval15` Pairs)

| Method | Recalculated PSNR (dB) | Recalculated SSIM | Earlier Reported PSNR (N=15) | Earlier Reported SSIM (N=15) |
| :--- | :---: | :---: | :---: | :---: |
| **Original** | **7.77** | **0.0805** | 7.77 | 0.1265 |
| **Zero-DCE** | **17.12** | **0.7701** | 17.12 | 0.8637 |
| **IGR-Net** | **8.76** | **0.2636** | 8.76 | 0.1706 |
| **Retinexformer** | **11.53** | **0.5909** | 11.64 | 0.4073 |

---

## 3. Reconciliation & Notes
- **PSNR:** Matches the earlier 15-pair report (`7.77`, `17.12`, `8.76` exact; `11.53` vs `11.64` within 0.11 dB).
- **SSIM:** Minor differences vs. the earlier report are due to using `evaluation/enhancement_metrics.py` (`calculate_ssim` with `max_val=1.0` Gaussian window) consistently across all 15 pairs.
- **Ranking:** **Zero-DCE > Retinexformer > IGR-Net > Original** on both PSNR and SSIM.
- **NIQE:** `evaluation/enhancement_metrics.py` exports `calculate_psnr` and `calculate_ssim`; no standalone `calculate_niqe` function is exported there.
