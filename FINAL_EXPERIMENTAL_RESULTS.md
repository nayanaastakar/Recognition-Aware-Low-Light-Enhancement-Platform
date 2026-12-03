# FINAL EXPERIMENTAL RESULTS — SENTINEX-CV
**Date:** December 3, 2026  
**Raw Data:** `FINAL_LOL_RESULTS.csv`, `FINAL_EXDARK_RESULTS.csv`

---

## 1. LOL `eval15` Image-Quality Evaluation (N = 15 Paired Images, 2x Reproducibility Verified)
- **Metric Implementation:** `evaluation/enhancement_metrics.py` (`calculate_psnr`, `calculate_ssim`, `max_val=1.0`, RGB `[0, 1]`).
- **Reproducibility:** Run 1 == Run 2 (`Exact Match: True`).
- **NIQE:** Not evaluated (no standalone NIQE implementation in `evaluation/enhancement_metrics.py`).

| Method | PSNR (dB) ↑ | SSIM ↑ |
| :--- | :---: | :---: |
| **Original** | 7.77 | 0.0805 |
| **Zero-DCE** | **17.12** | **0.7701** |
| **IGR-Net** | 8.76 | 0.2636 |
| **Retinexformer** | 11.53 | 0.5909 |

---

## 2. ExDark Object Detection Evaluation (D-FINE-S, IoU ≥ 0.50, τ = 0.25)
- **Detector:** Official `D-FINE-S` (`checkpoints/dfine_s_coco.pth`, 10,321,877 params, `eval()` mode, CPU).
- **Per-Scene Verified mAP@50 (`scripts/verify_5_scenes_all_conditions.py`):**
  - `yellow_bicycle_bench.png`: Original `1.000`, Zero-DCE `0.667`, IGR-Net `0.667`, Retinexformer `1.000`
  - `2015_00005.jpg`: All 4 methods `1.000`
  - `2015_00008.jpg`: All 4 methods `1.000`
  - `2015_00026.jpg`: All 4 methods `1.000`
  - `2015_02446.jpg`: All 4 methods `0.556`
