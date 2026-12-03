# FINAL DEMONSTRATION SCRIPT (5–7 MINUTES) — SENTINEX-CV
**Project:** Recognition-Aware Low-Light Image Enhancement for Improved Object Detection  

---

### 1. Introduction (30 seconds)
> "Good morning/afternoon respected faculty members. My M.Tech Minor Project Phase-II is titled **Recognition-Aware Low-Light Image Enhancement for Improved Object Detection**, implemented as the **SENTINEX-CV** evaluation platform."

### 2. Problem Statement (45 seconds)
> "In real-world applications like nighttime surveillance and autonomous driving, images suffer from severe photon starvation, low contrast, and heavy sensor noise. Standard object detectors trained on daytime datasets fail in these conditions. While traditional low-light enhancers make images look brighter for human eyes, they often amplify noise or blur edges—which can actually degrade machine object detection."

### 3. Proposed Methodology (45 seconds)
> "To study this gap, we built a controlled **four-way benchmarking pipeline**. We compare four conditions on the exact same input image:
> 1. **Original** (raw low-light baseline),
> 2. **Zero-DCE** (zero-reference curve estimation, CVPR 2020),
> 3. **IGR-Net** (our proposed lightweight Retinex network), and
> 4. **Retinexformer** (adapted illumination-guided transformer).
> All four outputs are passed through the exact same fixed, official pretrained **D-FINE-S** object detector."

### 4. IGR-Net Architecture (45 seconds)
> "Our proposed **IGR-Net** has **62,060 parameters** and is based on physical Retinex decomposition ($S = R \times L$). It includes:
> - A **Local-Global Feature Module** to capture both fine edges and broad lighting context,
> - **Noise-Aware Spatial Attention** modulated by $(1 - L_{init})$ to suppress noise specifically in dark regions, and
> - **Channel Attention** to prevent color distortion.
> Currently, IGR-Net is trained with Retinex and enhancement losses without joint D-FINE-S detection-loss feedback."

### 5. Four-Way Comparison & D-FINE-S Detection (45 seconds)
> "For downstream detection, we use **D-FINE-S** (10.32 million parameters, official MS-COCO checkpoint) in `eval()` mode at confidence threshold $\tau = 0.25$ and IoU threshold $0.50$. Keeping the detector fixed ensures that any difference in TP, FP, FN, or mAP@50 comes purely from the enhancement method."

### 6. ExDark & LOL Evaluation (45 seconds)
> "We evaluate two complementary aspects:
> - **Image Quality on LOL `eval15` (15 paired images):** Using PSNR and SSIM against paired normal-light ground truth.
> - **Object Detection on ExDark:** Using class-aware IoU matching ($\ge 0.50$) against ExDark ground-truth bounding boxes."

### 7. Live Dashboard Demonstration (90 seconds)
*(Open `http://localhost:8501` in browser)*
> "Let me demonstrate the live **SENTINEX-CV** dashboard:
> 1. In the sidebar, we can upload any image, capture from webcam, or select a verified sample like `yellow_bicycle_bench.png`.
> 2. The dashboard runs all 4 branches—Original, Zero-DCE, IGR-Net, and Retinexformer—and displays the D-FINE-S bounding boxes, latency, mean luminance, and contrast side by side.
> 3. Scrolling to **Module A**, our `AnnotationIndexer` automatically matches `yellow_bicycle_bench.png.txt` (3 ground-truth objects: Bicycle, Bus, Chair).
> 4. Clicking **Run Benchmark with Matched Ground Truth** computes TP, FP, FN, Precision, Recall, F1, mAP@50, and the exact Bounding Box IoU table for all 4 conditions. For example, on `Original`, Bicycle achieves **IoU = 0.909**, Bus **0.768**, and Chair **0.757** (`mAP@50 = 1.000`).
> 5. In **Tab 4 (Dataset-Level Aggregate Experiments)**, we can inspect the $N=15$ LOL and $N=100$ ExDark cohort charts, threshold ablations, and download the JSON/CSV reports."

### 8. Results & Honest Limitations (45 seconds)
> "Our verified results show an important scientific finding:
> - On **LOL `eval15`**, **Zero-DCE** achieved the highest PSNR (**17.12 dB**) and SSIM (**0.7701**), followed by Retinexformer (11.53 dB / 0.5909) and IGR-Net (8.76 dB / 0.2636), compared to Original (7.77 dB / 0.0805).
> - On **ExDark**, enhancement does not automatically beat the raw baseline because enhancers can introduce artifacts that increase false positives.
> - **Limitations:** IGR-Net was trained for 2 epochs on limited compute without joint D-FINE-S detection-loss feedback, and NIQE was not evaluated."

### 9. Conclusion (30 seconds)
> "In conclusion, SENTINEX-CV provides a reproducible, end-to-end benchmark coupling Retinex enhancement with D-FINE-S detection. In future work, we plan to train IGR-Net for full epochs on GPU with joint detection-loss feedback. Thank you—I am happy to answer any questions."
