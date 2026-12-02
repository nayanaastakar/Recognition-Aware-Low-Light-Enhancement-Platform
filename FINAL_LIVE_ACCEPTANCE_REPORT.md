# FINAL LIVE APPLICATION ACCEPTANCE REPORT — SENTINEX-CV
**Date:** December 2, 2026  
**Environment:** Python 3.11 (`C:\Users\HP\AppData\Local\Programs\Python\Python311\python.exe`), PyTorch `2.12.0+cpu`, Streamlit (`http://localhost:8501`)

---

## 1. Acceptance Summary
- **Dashboard Launch:** Passed (`http://localhost:8501`, HTTP 200, 0 Streamlit/Python exceptions).
- **Automatic Annotation Matching:** Passed (`AnnotationIndexer` indexed 14,728 files; exact filename matching verified).
- **Four-Way IoU Evaluation:** Passed (`Original`, `Zero-DCE`, `IGR-Net`, `Retinexformer` all produce real, non-zero IoU, TP, FP, FN, Precision, Recall, F1, and mAP@50 values).
- **Session-State Isolation:** Passed (switching from `yellow_bicycle_bench.png` to `2015_00005.jpg` cleared previous benchmark results and reset `ExDark Benchmark mAP` to `Pending`).
- **Charts & Downloads:** Passed (charts visible across all 4 analytics tabs; CSV/JSON download buttons verified under `Dataset-Level Aggregate Experiments`).

---

## 2. Live Dashboard Verification Results

### Scene 1: `yellow_bicycle_bench.png` (500×375 px)
- **Matched Annotation:** `yellow_bicycle_bench.png.txt` (3 GT objects: `Bicycle`, `Bus`, `Chair`)
- **IoU Threshold:** `0.50` | **Detector Confidence (τ):** `0.25`

| Condition | mAP@50 | Precision | Recall | F1-Score | TP | FP | FN | Matched GT IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Original** | 1.000 | 0.231 | 1.000 | 0.375 | 3 | 10 | 0 | Bicycle 0.909, Bus 0.768, Chair 0.757 |
| **Zero-DCE** | 0.667 | 0.167 | 0.667 | 0.267 | 2 | 10 | 1 | Bicycle 0.926, Chair 0.625 |
| **IGR-Net** | 0.667 | 0.250 | 0.667 | 0.364 | 2 | 6 | 1 | Bicycle 0.909, Chair 0.757 |
| **Retinexformer** | 1.000 | 0.188 | 1.000 | 0.316 | 3 | 13 | 0 | Bicycle 0.881, Bus 0.713, Chair 0.786 |

### Scene 2: `2015_00005.jpg` (500×333 px)
- **Matched Annotation:** `2015_00005.jpg.txt` (1 GT object: `Bicycle`)
- **IoU Threshold:** `0.50` | **Detector Confidence (τ):** `0.25`

| Condition | mAP@50 | Precision | Recall | F1-Score | TP | FP | FN | Matched GT IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Original** | 1.000 | 0.250 | 1.000 | 0.400 | 1 | 3 | 0 | Bicycle 0.785 |
| **Zero-DCE** | 1.000 | 0.250 | 1.000 | 0.400 | 1 | 3 | 0 | Bicycle 0.858 |
| **IGR-Net** | 1.000 | 0.500 | 1.000 | 0.667 | 1 | 1 | 0 | Bicycle 0.816 |
| **Retinexformer** | 1.000 | 0.250 | 1.000 | 0.400 | 1 | 3 | 0 | Bicycle 0.811 |

---

## 3. Standalone 5-Scene Verification Script (`scripts/verify_5_scenes_all_conditions.py`)
All 5 scenes (`yellow_bicycle_bench.png`, `2015_00005.jpg`, `2015_00008.jpg`, `2015_00026.jpg`, `2015_02446.jpg`) were also verified end-to-end across all 4 conditions with matching TP/FP/FN and IoU values.
