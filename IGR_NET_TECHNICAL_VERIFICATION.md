# IGR-NET TECHNICAL VERIFICATION REPORT
**Date:** December 2, 2026  
**Project:** Recognition-Aware Low-Light Image Enhancement for Improved Object Detection (SENTINEX-CV)

---

## 1. Architecture Verification (`models/igr_net/model.py`)
All proposed modules are implemented and connected in `IGRNet.forward(self, x)`:
- **Channel Attention:** `ChannelAttention(nn.Module)` (`models/igr_net/model.py:26`)
- **Noise-Aware Spatial Attention:** `NoiseAwareAttention(nn.Module)` (`models/igr_net/model.py:44`)
- **Local-Global Feature Learning:** `LocalGlobalFeatureModule(nn.Module)` (`models/igr_net/model.py:70`)
- **Retinex Decomposition & Reconstruction:** `IGRNet(nn.Module)` (`models/igr_net/model.py:107`)
  - Input `(B, 3, H, W)` → Outputs `(enhanced_img (B, 3, H, W), R (B, 3, H, W), L_init (B, 1, H, W), L_enhanced (B, 1, H, W))`.
  - **Total Parameters:** `62,060` (all `62,060` trainable).

---

## 2. Checkpoint Verification (`checkpoints/igr_net_best.pth`)
- **Checkpoint Keys:** `['epoch', 'state_dict', 'best_psnr']`
- **State Dict Match:** `Missing keys: []`, `Unexpected keys: []` (100% exact match with `IGRNet`).

---

## 3. Real-Image Inference Verification (`EnhancementEngine`, method=`"IGR-Net"`)
Verified on real ExDark low-light images (`RGB`, no NaN/Inf, exact input/output spatial dimensions):

| Image | Input / Output Size | Pixel Range | Mean In → Mean Out | Mean Abs Diff | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `yellow_bicycle_bench.png` | 500×375 | [15, 133] | 24.1 → 34.5 | 12.80 | 256.6 ms |
| `2015_00005.jpg` | 500×333 | [15, 135] | 49.3 → 47.6 | 16.58 | 210.0 ms |
| `2015_00026.jpg` | 640×424 | [15, 132] | 17.0 → 29.7 | 14.05 | 393.1 ms |
| `2015_02446.jpg` | 478×359 | [15, 133] | 18.4 → 29.3 | 14.53 | 226.9 ms |

---

## 4. Academic Correctness Note
- `IGRNetLoss` (`models/igr_net/losses.py:16`, `forward(self, enhanced_img, R, L_init, L_enhanced, low_img, high_img=None)`) optimizes image enhancement/Retinex losses **without** a joint object-detection/recognition loss term.
- Accordingly, the system evaluates the **downstream effect** of IGR-Net enhancement on D-FINE-S object detection rather than claiming joint end-to-end recognition-aware training.
