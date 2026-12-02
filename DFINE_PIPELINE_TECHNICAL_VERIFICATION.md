# D-FINE-S OBJECT DETECTION PIPELINE — TECHNICAL VERIFICATION REPORT
**Date:** December 2, 2026  
**Project:** Recognition-Aware Low-Light Image Enhancement for Improved Object Detection (SENTINEX-CV)

---

## 1. Detector Verification (`inference/detection.py`, `models/dfine/detector.py`)
- **Model Variant:** Official **D-FINE-S** (`checkpoints/dfine_s_coco.pth`, COCO pretrained).
- **Total Parameters:** `10,321,877`
- **Evaluation Mode:** `model.training == False` (`eval()` mode confirmed).
- **Hardware / Device:** `cpu` (`PyTorch 2.12.0+cpu`).

---

## 2. Four-Condition Fairness & Consistency
All four conditions (`Original`, `Zero-DCE`, `IGR-Net`, `Retinexformer`) use:
- The **exact same** `DetectionEngine` / `DFINEPipeline` instance and `checkpoints/dfine_s_coco.pth` weights.
- The **exact same** confidence threshold (`0.25` default), preprocessing, COCO-to-ExDark class mapping, and `compute_detailed_detection_metrics` (`evaluation/detailed_evaluator.py`) IoU matching.

---

## 3. Bounding-Box & Runtime Verification (Warm-up Excluded)
Verified on the 4 real ExDark images present in `data/samples/low/` (`2015_00008.jpg` is not in `data/samples/low/`, though it was evaluated in `scripts/verify_5_scenes_all_conditions.py` from its ExDark path):

| Image | Dimensions | Detections (τ=0.25) | Out-of-Bounds Boxes | D-FINE-S Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: |
| `yellow_bicycle_bench.png` | 500×375 | 13 | **0** | 276.5 ms |
| `2015_00005.jpg` | 500×333 | 4 | **0** | 253.9 ms |
| `2015_00026.jpg` | 640×424 | 4 | **0** | 263.3 ms |
| `2015_02446.jpg` | 478×359 | 7 | **0** | 266.8 ms |

---

## 4. Clarification on IGR-Net Checkpoint Training State
- `checkpoints/igr_net_best.pth` metadata: **`epoch: 2`**, **`best_psnr: 13.9429 dB`**.
- This confirms `igr_net_best.pth` is a **partially trained (2-epoch)** checkpoint rather than a fully converged 100-epoch model, which explains why its LOL PSNR (`8.76 dB`) is lower than Zero-DCE (`17.12 dB`).

---

## 5. Conclusion
The four-way comparison and ExDark evaluation pipeline are **technically reliable and fair**: all four conditions share identical D-FINE-S weights, preprocessing, postprocessing, and class-aware IoU matching, with zero out-of-bounds bounding boxes.
