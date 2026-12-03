# FINAL VIVA PREPARATION — SENTINEX-CV
**Project Title:** Recognition-Aware Low-Light Image Enhancement for Improved Object Detection  
**Dashboard:** SENTINEX-CV (`app/app.py`)  
**Detector:** Pretrained D-FINE-S (`checkpoints/dfine_s_coco.pth`, 10,321,877 parameters)  

---

## Section 1: Motivation, Problem Statement & Low-Light Enhancement

**Q1. What is the main problem your project addresses?**  
**A:** Object detectors trained on normal daytime datasets (like MS-COCO) suffer severe accuracy drops in low-light environments due to photon starvation, low signal-to-noise ratio (SNR), and poor contrast. Standard enhancement models improve human visual brightness, but often amplify sensor noise or blur edges, which can hurt downstream object detection.

**Q2. What does "Recognition-Aware" mean in your project?**  
**A:** It means evaluating and designing low-light enhancement not only for human visual quality (PSNR/SSIM), but specifically for how well a downstream object detector (**D-FINE-S**) can detect objects in the enhanced images.

**Q3. Why not just use a standard brightness/contrast adjustment or histogram equalization?**  
**A:** Classical methods (like gamma correction or CLAHE) amplify dark-region sensor noise uniformly and cause over-saturation in bright areas. Deep learning methods learn spatially adaptive illumination and noise suppression.

**Q4. What is the Retinex theory?**  
**A:** Introduced by Edwin Land (1977), Retinex theory models an observed image $S$ as the element-wise product of **Reflectance** $R$ (intrinsic object color and texture) and **Illumination** $L$ (incident lighting): $S = R \times L$. Enhancing low-light images involves estimating and adjusting $L$ while preserving $R$.

**Q5. What is Zero-DCE and how does it work?**  
**A:** Zero-DCE (CVPR 2020) is a zero-reference deep curve estimation method (`79,416` parameters). It predicts pixel-wise quadratic light-enhancement curves iteratively without requiring paired normal-light ground-truth images during training.

---

## Section 2: IGR-Net Architecture & Contributions

**Q6. What is IGR-Net and what is its parameter count?**  
**A:** **IGR-Net** (Illumination-Guided and Recognition-Aware Enhancement Network) is our proposed lightweight Retinex-based architecture with **62,060 trainable parameters**.

**Q7. What are the main components of IGR-Net?**  
**A:** IGR-Net (`models/igr_net/model.py`) consists of:
1. **Retinex Decomposition Encoder** (estimates initial reflectance $R_{init}$ and illumination $L_{init}$).
2. **Local-Global Feature Module** (combines $3\times 3$ convolutions, dilated convolutions $d=2$, and global average pooling).
3. **Noise-Aware Spatial Attention** (suppresses noise in dark regions modulated by $1 - L_{init}$).
4. **Channel Attention** (reduces chromatic/color distortion).
5. **Retinex Reconstruction** (recombines refined reflectance and adjusted illumination).

**Q8. How does Noise-Aware Spatial Attention work in IGR-Net?**  
**A:** Dark regions have the lowest SNR and highest sensor noise. Using the inverse illumination map $(1 - L_{init})$, the attention module focuses noise suppression specifically on dark pixels while leaving well-lit object edges sharp.

**Q9. What is the role of Channel Attention in IGR-Net?**  
**A:** Channel Attention re-weights RGB/feature channels using global pooling and a bottleneck MLP, preventing color shifts and chromatic distortion during brightness enhancement.

**Q10. What is the role of Local-Global Feature Learning?**  
**A:** Local $3\times 3$ convolutions capture fine edges and textures, while dilated convolutions ($d=2$) and global average pooling capture broad illumination context so that brightness is adjusted consistently across the whole scene.

**Q11. Does IGR-Net use joint D-FINE-S detection-loss feedback during training?**  
**A:** **No.** In the current implementation, IGR-Net is trained using enhancement and Retinex losses (`models/igr_net/losses.py`)—specifically reconstruction, illumination smoothness, reflectance consistency, and perceptual/edge losses—without joint backpropagation from D-FINE-S detection loss.

**Q12. What is Retinexformer in your comparison?**  
**A:** Retinexformer (ICCV 2023) is an Illumination-Guided Transformer baseline (`28,708` parameters in our adapted PyTorch implementation) using IG-MSA (Illumination-Guided Multi-head Self-Attention) for low-light restoration.

---

## Section 3: Downstream Object Detection (D-FINE-S)

**Q13. What object detector is used in SENTINEX-CV?**  
**A:** **D-FINE-S** (Distribution Refinement DETR - Small), using the official pretrained MS-COCO checkpoint (`checkpoints/dfine_s_coco.pth`, **10,321,877 parameters**).

**Q14. Why was D-FINE-S selected over YOLO or Faster R-CNN?**  
**A:** D-FINE-S is a modern real-time DETR-based detector that uses Fine-Grained Distribution Refinement (FDR) for bounding box regression and an HGNetv2-B0 backbone + HybridEncoder, offering strong accuracy and NMS-free/end-to-end transformer decoding.

**Q15. How is D-FINE-S configured during evaluation?**  
**A:** It runs in `eval()` mode on CPU with a default confidence threshold of $\tau = 0.25$ and IoU threshold of $0.45$ for NMS/postprocessing, resizing inputs to $640\times 640$ and mapping predicted boxes back to original image pixel coordinates (`XYXY` format).

**Q16. Why do we keep the same D-FINE-S weights fixed across all 4 conditions?**  
**A:** Keeping D-FINE-S fixed ensures a fair, controlled benchmark: any change in detection metrics (TP, FP, FN, mAP@50) comes solely from the image enhancement method, not from detector retraining.

---

## Section 4: Datasets & Evaluation Metrics

**Q17. What are the two datasets used in this project?**  
**A:**
1. **LOL (`eval15`)**: 15 paired low-light and normal-light images used to evaluate image quality (**PSNR** and **SSIM**).
2. **ExDark**: 7,363 real-world low-light images across 12 object classes with bounding-box annotations, used to evaluate object detection (**mAP@50, Precision, Recall, F1**).

**Q18. Why can't PSNR and SSIM be computed on ExDark?**  
**A:** PSNR and SSIM are full-reference metrics that require a paired normal-light ground-truth image for every low-light image. ExDark only has low-light images and bounding-box labels, not paired normal-light photos.

**Q19. What is PSNR and what is SSIM?**  
**A:**
- **PSNR (Peak Signal-to-Noise Ratio, in dB):** Measures pixel-level reconstruction error (higher is better).
- **SSIM (Structural Similarity Index, 0 to 1):** Measures luminance, contrast, and structural similarity (higher is better).

**Q20. What is NIQE, and was it evaluated in your final verified CSV?**  
**A:** NIQE (Naturalness Image Quality Evaluator) is a no-reference image quality metric. In our final verified evaluation (`FINAL_LOL_RESULTS.csv` and `FINAL_EXPERIMENTAL_RESULTS.md`), **NIQE is marked as not evaluated** because `evaluation/enhancement_metrics.py` implements `calculate_psnr` and `calculate_ssim` only.

**Q21. What is IoU (Intersection over Union)?**  
**A:** $\text{IoU} = \frac{\text{Area of Overlap}}{\text{Area of Union}}$ between a predicted bounding box and a ground-truth bounding box. We use $\text{IoU} \ge 0.50$ as the threshold for a valid match.

**Q22. Define TP, FP, and FN in object detection.**  
**A:**
- **TP (True Positive):** Predicted box matches a ground-truth box of the same/compatible class with $\text{IoU} \ge 0.50$ (each GT box can be matched at most once).
- **FP (False Positive):** Predicted box has no matching GT box with $\text{IoU} \ge 0.50$ (or is a duplicate detection).
- **FN (False Negative):** Ground-truth box that was missed by the detector.

**Q23. Define Precision, Recall, F1-Score, and mAP@50.**  
**A:**
- **Precision** $= \frac{TP}{TP + FP}$ (how many predicted boxes are correct).
- **Recall** $= \frac{TP}{TP + FN}$ (how many ground-truth objects are found).
- **F1-Score** $= \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$.
- **mAP@50:** Mean Average Precision across all classes at $\text{IoU} \ge 0.50$.

**Q24. How do you map ExDark classes to MS-COCO classes?**  
**A:** `evaluation/detailed_evaluator.py` uses a strict semantic synonym map (e.g., `person` $\leftrightarrow$ `people`, `motorcycle` $\leftrightarrow$ `motorbike`, `bench` $\leftrightarrow$ `chair`, `bicycle` $\leftrightarrow$ `bicycle`, `car` $\leftrightarrow$ `car`, `bus` $\leftrightarrow$ `bus`) without mapping unrelated classes.

---

## Section 5: Experimental Results, Observations & Limitations

**Q25. What were your verified LOL `eval15` (N=15) results?**  
**A:**
- **Original:** PSNR = `7.77 dB`, SSIM = `0.0805`
- **Zero-DCE:** PSNR = **`17.12 dB`**, SSIM = **`0.7701`** (best on LOL)
- **IGR-Net:** PSNR = `8.76 dB`, SSIM = `0.2636`
- **Retinexformer:** PSNR = `11.53 dB`, SSIM = `0.5909`

**Q26. Is IGR-Net the best-performing method overall?**  
**A:** **No.** Zero-DCE achieved the highest PSNR (`17.12 dB`) and SSIM (`0.7701`) on LOL `eval15`, and on the 100-image ExDark cohort, the raw **Original** baseline achieved the highest mAP@50 (`0.487`). We report these empirical findings honestly.

**Q27. Why does enhancement sometimes reduce object detection mAP compared to the Original image?**  
**A:** Pretrained detectors like D-FINE-S are sensitive to unnatural color shifts, amplified sensor noise, and texture artifacts introduced by enhancers. Even when an image looks brighter to humans, high-frequency artifacts can trigger extra False Positives or slightly shift bounding boxes.

**Q28. What are the main training limitations of IGR-Net in this project?**  
**A:**
1. The current checkpoint (`checkpoints/igr_net_best.pth`) was trained for only **2 epochs** (`best_psnr = 13.94 dB`) on CPU/limited compute.
2. It was trained with Retinex/enhancement losses only, without joint end-to-end D-FINE-S detection-loss feedback.

**Q29. How does the SENTINEX-CV dashboard prevent coordinate mismatch or wrong-annotation errors?**  
**A:**
1. `AnnotationIndexer` (`evaluation/annotation_indexer.py`) indexes all 7,363 ExDark annotations and matches the exact image filename.
2. `exdark_parser.py` uses `outputs/cache/exdark_image_sizes.json` to align Roboflow $640\times 640$ letterboxed uploads with native ExDark coordinates.
3. Changing images in Streamlit automatically clears stale session state.

**Q30. What is the future scope of this work?**  
**A:**
1. Train IGR-Net for full epochs (50–100 epochs) on GPU with larger paired/unpaired datasets.
2. Add **joint recognition-aware loss** by backpropagating D-FINE-S feature/detection losses into IGR-Net.
3. Evaluate on the full 7,363-image ExDark test set and add NIQE/brisque no-reference metrics.
