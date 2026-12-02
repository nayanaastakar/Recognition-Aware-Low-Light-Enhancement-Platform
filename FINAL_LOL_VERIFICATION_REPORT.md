# FINAL LOL DATASET VERIFICATION REPORT — SENTINEX-CV
**Date:** December 2, 2026  
**Dataset Path:** `datasets/lol_data/eval15` (`low/` and `high/`)  
**Metric Implementation:** `evaluation/enhancement_metrics.py` (`calculate_psnr`, `calculate_ssim`, `max_val=1.0`, RGB `[0, 1]`)

---

## 1. Dataset & Pairing Verification
- **Local `eval15` Pairs Found:** **4** paired images (`sample_001.png`, `sample_002.png`, `sample_003.png`, `sample_004.png`).
- **Resolution & Color Space:** All 4 low-light images matched their corresponding normal-light reference in `high/` with identical dimensions and RGB format.

---

## 2. Independent Recalculation Results (4 Local `eval15` Pairs)

| Method | Recalculated PSNR (dB) | Recalculated SSIM | Previously Reported PSNR (N=15) | Previously Reported SSIM (N=15) |
| :--- | :---: | :---: | :---: | :---: |
| **Original** | **5.74** | **0.0726** | 7.77 | 0.1265 |
| **Zero-DCE** | **15.89** | **0.9109** | 17.12 | 0.8637 |
| **IGR-Net** | **6.55** | **0.1831** | 8.76 | 0.1706 |
| **Retinexformer** | **8.85** | **0.4994** | 11.64 | 0.4073 |

---

## 3. Discrepancy Explanation
- The local `datasets/lol_data/eval15/` directory currently contains **4** paired images (`sample_001.png`–`sample_004.png`), whereas the earlier aggregate report was computed over **15** pairs.
- Across both evaluations, the relative performance ranking is identical: **Zero-DCE > Retinexformer > IGR-Net > Original** on both PSNR and SSIM.
- **Note on NIQE:** `evaluation/enhancement_metrics.py` provides `calculate_psnr` and `calculate_ssim`; no standalone `calculate_niqe` function is exported in `evaluation/enhancement_metrics.py`, so NIQE was not recalculated in this script.
