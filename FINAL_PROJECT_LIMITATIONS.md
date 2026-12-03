# FINAL PROJECT LIMITATIONS — SENTINEX-CV
**Date:** December 3, 2026

1. **IGR-Net Training Convergence:** `checkpoints/igr_net_best.pth` is a 2-epoch checkpoint (`best_psnr: 13.94 dB`), which limits its PSNR (`8.76 dB` on LOL `eval15`) compared to Zero-DCE (`17.12 dB`).
2. **Downstream vs. Joint Recognition-Aware Training:** `IGRNetLoss` (`models/igr_net/losses.py`) optimizes Retinex/enhancement losses without a joint object-detection loss term. The system evaluates the downstream effect of enhancement on D-FINE-S detection.
3. **NIQE Metric:** `evaluation/enhancement_metrics.py` exports `calculate_psnr` and `calculate_ssim`; NIQE is not implemented there and is marked as not evaluated in the final verification.
4. **Hardware / Runtime:** All local verifications ran on CPU (`PyTorch 2.12.0+cpu`), resulting in ~250–280 ms D-FINE-S inference latency per image.
