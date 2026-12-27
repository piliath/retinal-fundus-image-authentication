# Retinal Fundus Image Authentication

<p align="center">
  <a href="README.md">中文</a> | <strong>English</strong>
</p>

<p align="center">
  <a href="https://www.modelscope.cn/datasets/Lihuahua2022/retinal-fundus-image-authentication"><img src="https://img.shields.io/badge/Dataset-ModelScope-624AFF?style=flat-square" alt="ModelScope Dataset"/></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.11%20%7C%20CUDA%2012.8-EE4C2C?style=flat-square" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Benchmark-Vistel%20%26%20FIRE-1F2937?style=flat-square" alt="Benchmark"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22C55E?style=flat-square" alt="License: MIT"/></a>
</p>

## Overview

Retinal vasculature lies deep inside the eye, forming a unique, stable, and spoof-resistant biometric pattern. Built on **Vistel (40 eyes, 198 images)** and **FIRE (41 eyes, 122 images after deduplication)**, this repository provides a complete, reproducible pipeline spanning leakage-free data cleaning, five parallel matching paradigms, and system-level integration.

We begin with two-stage MD5 + pixel-MAE deduplication and lossless PNG circular masking to eliminate cross-pair reuse and boundary shortcuts. On this unified pure-RGB benchmark, five technical routes are systematically investigated and refined: **Traditional Global (HOG)** tackles large translations via shift matching and 3-clue automatic optic-disc localization; **Deep Global (Frozen ResNet50)** combines green-channel CLAHE, optic-disc ROI zooming, and gallery-only PCA drop5 to remove shared fundus bias; **Generic Keypoints (SIFT)** achieves 100.0% Top-1 on both datasets via green CLAHE, inward circular masking, and 4-pt Homography RANSAC; **Vascular Keypoints** extracts ~44 pure-RGB vessel bifurcations with an orientation-preserving polar descriptor and 2-pt similarity RANSAC (~40× faster than SIFT); and **Deep Keypoints (SuperRetina)** reaches 100.0% / 0.00% EER on FIRE while resolving large-angle rotation collapse via zero-leakage self-supervised fine-tuning. Finally, we cascade HOG coarse filtering with SuperRetina re-ranking (`8.7 ms`) and calibrate open-set FAR/FRR gate thresholds.

- **Cleaned Dataset (ModelScope)**: https://www.modelscope.cn/datasets/Lihuahua2022/retinal-fundus-image-authentication

---

## Pipeline Outline

```text
1. Data Auditing & Standardized Cleaning (预处理/)
├── 1.1  Integrity check, resolution normalization & two-stage MD5 + MAE deduplication
└── 1.2  Rim shortcut validation & lossless PNG circular masking (17.5%/23.1% → 2.5%/2.4%)

2. Global Image Feature Routes (Millisecond retrieval & spatial-shift boundaries)
├── 2.1  Traditional Global: HOG (模块一/) — 6-feature benchmark → shift diagnosis → ±2 shift + 3-clue OD crop
└── 2.2  Deep Global: Frozen ResNet50 (模块二/) — Grad-CAM diagnosis → Green CLAHE + OD ROI + PCA drop5

3. Local Keypoint Routes (Breaking the large-shift & out-of-frame OD ceiling)
├── 3.1  Generic Keypoints: SIFT (模块三/) — Green CLAHE + inward circle mask + Lowe Ratio + 4-pt RANSAC
├── 3.2  Vascular Keypoints (模块四/) — Pure-RGB Frangi+Sato skeleton (~44 pts) + polar hist + 2-pt RANSAC
└── 3.3  Deep Keypoints: SuperRetina (模块五/) — End-to-end PKE (~474 pts) + zero-leakage self-sup Rot-FT

4. Unified Comparison & System Integration (模块五/)
├── 4.1  5-route benchmark comparison & accuracy-latency Pareto frontier
├── 4.2  Two-stage cascade: 2.1 HOG coarse ranking + 3.3 SuperRetina (knn = 0.80) re-ranking
└── 4.3  Open-set 1:N gate calibration (FAR / FRR) & deployment guide
```

---

## 1. Data Auditing & Standardized Cleaning (`预处理/`)

### 1.1 Auditing & Two-Stage Deduplication
Auditing both datasets reveals two hidden evaluation risks: Vistel mixes 6 raw resolutions where 3 rare sizes belong exclusively to single individuals (requiring fixed input resizing across all routes), while FIRE's 134 registration pairs (268 files) heavily reuse identical fundus scans. Applying **MD5 hashing (`268 → 124`) + pairwise pixel MAE residual comparison (`0.13` for re-encoded duplicates vs. `2.66` for the closest genuine pair, `124 → 122`)** and connected-component clustering yields **41 independent eyes (41 Query / 81 Gallery)** for FIRE and **40 eyes (40 Query / 158 Gallery)** for Vistel with zero cross-split leakage.

### 1.2 Boundary Shortcut Proof & Lossless Circular Cleaning
FIRE carries a 234 px rim notch at 1:30 and Vistel exhibits non-circular flat-cut corners. Testing purely on zero-vessel binary silhouettes yields **17.5% (Vistel)** and **23.1% (FIRE)** Top-1 accuracy (vs. 2.5% chance), and SIFT locks false matches directly onto the rim notch. Applying unified centered circular masking (`R = 0.462` on FIRE, `R = 0.470` on Vistel) and saving as **lossless PNG** (eliminating ~38k exterior JPEG q=98 ringing pixels) removes all boundary artifacts and returns silhouette retrieval to random chance (**2.5% / 2.4%**).

<p align="center">
  <img src="assets/01_rim_shortcut.png" width="88%" alt="Boundary shortcut proof"/>
</p>

<p align="center">
  <img src="assets/02_lossless_cleaning.png" width="86%" alt="Lossless circular cleaning before and after"/>
</p>

---

## 2. Global Image Feature Routes

### 2.1 Traditional Global Features: HOG (`模块一/`)
Benchmarking 6 classical descriptors (HOG, thumbnail, Gabor, DCT, color histogram, LBP) across 36 conditions ranks HOG first; adding Lab illumination normalization and multi-scale vessel enhancement sets a 77.5% / 41.5% baseline. Trying OD-macula rotation alignment and ±8° matching yields **+0.0%** gain; geometric statistics reveal tabletop fundus rotations remain `< 7°`, whereas center shifts reach **61.3%**. Switching to `±2 cell shift matching` (95.0% / 73.2%) plus `3-clue automatic OD localization (brightest, vessel-densest, vessel convergence) with 0.6R crop fusion` lifts accuracy to **100.0% (Vistel) / 87.8% (FIRE)** (all gains on FIRE-P: `3/27 → 22/27`) in **0.35 ms** per `1:81` query. Ablation confirms 79% of matching score stems from vessels (47%) and OD contour (32%); remaining errors occur when the OD moves completely out of frame or illumination flips sharply.

<p align="center">
  <img src="assets/03_route21_hog.png" width="88%" alt="2.1 Traditional Global HOG progression"/>
</p>

### 2.2 Deep Global Features: Frozen ResNet50 (`模块二/`)
Evaluating frozen pretrained backbones with ResNet50 gives an 80.0% / 46.3% RGB baseline. Grad-CAM reveals only 5.1%–6.4% attention energy on the OD, while hard exterior black masking destroys vessel context and drops accuracy to 60.0% / 41.5%. Switching to `Green CLAHE + 30% OD ROI zoom` improves performance to 87.5% / 61.0%. Because shared retinal background color inflates impostor cosine similarity to 0.75, gallery-only mean centering + **PCA drop5** widens positive-negative separation from `0.15` to `0.58`, reaching **95.0% (Vistel) / 65.9% (FIRE)** (mAP 91.6% / 68.9%, **0.42 ms**) with zero weight fine-tuning.

<p align="center">
  <img src="assets/04_route22_resnet.png" width="88%" alt="2.2 Deep Global ResNet50 diagnosis"/>
</p>

---

## 3. Local Keypoint Routes

Although both global routes match in under 1 ms, whole-image vectors hit an accuracy ceiling under 61.3% translations and out-of-frame optic discs. Three local keypoint routes overcome this without requiring global alignment.

### 3.1 Generic Local Keypoints: SIFT (`模块三/`)
Grayscale SIFT + nearest-neighbor matching detects only 143 points on FIRE (Top-1 92.5% / 65.9%, EER >40%). Applying `Green CLAHE` boosts FIRE keypoints to 1,957, and an inward 3–5 px circular mask cuts Vistel rim points from 13.7% to 1.4%. Comparing Baseline, CrossCheck, Lowe's Ratio (`d1 < 0.75 d2`), and Ratio + 4-pt Homography RANSAC shows that Lowe's Ratio reaches **100.0% / 100.0%** Top-1 while RANSAC drives FIRE EER down to **1.48%** (mAP 99.3%). However, ~2,000 generic points incur **3,578 ms** per `1:81` query, leave 3 FIRE open-set pair errors, and scatter many points onto non-vascular texture.

<p align="center">
  <img src="assets/05_route31_sift.png" width="88%" alt="3.1 Generic Keypoints SIFT progression"/>
</p>

### 3.2 Vascular Bifurcation Keypoints (`模块四/`)
Taking a medical-prior approach strictly on pure RGB (no Vistel ground-truth vessel maps), `Frangi + 0.5×Sato → adaptive Otsu (0.7) → skeletonization` extracts only **~44 semantic vessel bifurcations/crossings** (<3% of SIFT). Leveraging the `< 7°` tabletop rotation prior, a `3-ring × 16-sector` local polar histogram preserves absolute branch orientation (+12.2% over rotation-invariant Shape Context on FIRE), while 2-pt similarity RANSAC eliminates Hungarian local mismatches. Pure-RGB five-step progression reaches **100.0% (Vistel) / 97.6% (FIRE)** (mAP 97.3%) at **91.3 ms** (~40× faster than SIFT), missing only `eye_24` (<5 shared bifurcations).

<p align="center">
  <img src="assets/06_route32_vessel.png" width="88%" alt="3.2 Vascular Keypoints pipeline"/>
</p>

### 3.3 Deep Keypoints: SuperRetina & Rotation Fine-Tuning (`模块五/`)
Reproducing ECCV 2022 SuperRetina yields end-to-end keypoint heatmaps and 256-D descriptors in a single pass, with Progressive Keypoint Expansion (PKE) spreading **~474 uniform keypoints** across the fundus (94.9% outside the OD). Excluded from Vistel rankings due to pretraining overlap, SuperRetina achieves **100.0% Top-1 and 0.00% EER** on FIRE (`45.2 ms`) and remains 100.0% under severe blur and dark+noise, yet collapses to **9.8%** at `+30°` rotation due to hardcoded `degrees=[-3, 3]` augmentation in `train_util.py` (line 35). Zero-leakage self-supervised rotation fine-tuning using **only Vistel Gallery's 158 images** (frozen teacher + `1 : 3.75` layered LR, 18 epochs / 5.4 min) restores single-pass (`1×`) FIRE `+25° / +30°` accuracy to **100.0%** and `+45°` to **61.0%** (vs. 5× TTA-5 at 100.0% across `0°–45°`).

<p align="center">
  <img src="assets/07_route33_superretina_pke.png" width="86%" alt="SuperRetina keypoints and PKE expansion"/>
</p>

<p align="center">
  <img src="assets/08_route33_rotation_ft.png" width="88%" alt="SuperRetina rotation fine-tuning results"/>
</p>

---

## 4. Unified Comparison, Two-Stage Cascade & Open-Set Gate (`模块五/`)

### 4.1 Five-Route Benchmark & Pareto Frontier

| Route | Directory | FIRE Top-1 | Vistel Top-1 | 1:81 Latency | Training | Key Characteristics & Boundaries |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **2.1 Traditional Global (HOG)** | `模块一/` | 87.8% | 100.0% | **0.35 ms** | None | Sub-ms speed; fails when OD leaves FOV or contrast flips |
| **2.2 Deep Global (ResNet50)** | `模块二/` | 65.9% | 95.0% | 0.42 ms | Frozen | Training-free deep features; limited by large shifts |
| **3.1 Generic Keypoints (SIFT)** | `模块三/` | **100.0%** | **100.0%** | 3578 ms | None | Training-free 100%; ~2k points very slow, FIRE EER 1.48% |
| **3.2 Vascular Keypoints** | `模块四/` | 97.6% | **100.0%** | 91.3 ms | None | Pure-CPU ~44 pts; misses tiny overlap (<5 bifurcations) |
| **3.3 Deep Keypoints (SuperRetina)** | `模块五/` | **100.0%** | Excluded\* | 45.2 ms | Semi-sup + FT | FIRE EER 0.00%; Rot-FT handles ±30° in a single pass |

> \* Official SuperRetina weights include Vistel-source images and are excluded from Vistel rankings for fairness. Latency reflects online `1:81` matching with pre-extracted gallery features.

<p align="center">
  <img src="assets/09_pareto_frontier.png" width="86%" alt="Speed-accuracy Pareto frontier on FIRE"/>
</p>

### 4.2 Two-Stage Cascade & Open-Set FAR/FRR Calibration
Bridging the two-order-of-magnitude gap between **2.1 HOG (0.35 ms)** and **3.3 SuperRetina (45.2 ms)**, we pair **HOG coarse ranking** (95.1% Top-15 recall vs. 85.4% for ResNet50) with **SuperRetina (`knn = 0.80`) re-ranking** (~3× faster than default `0.90`). On FIRE, Top-15 cascade reaches **95.1%** in **8.7 ms** (**5.2×** faster than full `knn = 0.80` matching); on Vistel, Top-5 achieves **100.0%** in **3.8 ms**. Under the FIRE `1:N` open-set gate protocol (max impostor 12 inliers vs. min recalled genuine 88 inliers), setting **`T = 35`** within the 76-inlier safe band `[13, 88]` achieves **`FAR = 0.0%`** and **`FRR = 4.9%`** (`0.0%` FRR under full-gallery matching).

<p align="center">
  <img src="assets/10_cascade_results.png" width="86%" alt="Two-stage cascade accuracy and latency"/>
</p>

<p align="center">
  <img src="assets/11_far_frr_curve.png" width="76%" alt="Open-set FAR and FRR threshold calibration"/>
</p>

---

## Repository Structure & Quickstart

```text
retinal-fundus-image-authentication/
├── README.md                # Chinese README
├── README_EN.md             # English README
├── assets/                  # 11 README visual figures
├── 预处理/                  # 1. Auditing, MD5+MAE deduplication, lossless circular cleaning & splits
│   ├── src/                 # Cleaning & verification scripts
│   ├── results/             # Audit tables & zero-leakage splits
│   └── README_DATA.md       # Dataset documentation
├── 模块一/                  # 2.1 Traditional Global (6-feature benchmark, HOG shift & 3-clue OD crop)
│   ├── main.py              # Main evaluation entry
│   ├── parts_test.py        # Vessel/OD structural occlusion ablation
│   └── retina/              # Core feature & OD localization code
├── 模块二/                  # 2.2 Deep Global (Frozen ResNet50, Grad-CAM diagnosis, OD ROI & PCA drop5)
│   ├── module2_deep_global.py
│   ├── module2_diagnose.py
│   └── README_MODULE2.md
├── 模块三/                  # 3.1 Generic Keypoints (Green CLAHE SIFT, circular mask & 4-pt RANSAC)
│   ├── ver9.py              # Full evaluation & visualization script
│   └── results_v9/          # Pairwise score matrices & visual diagnostics
├── 模块四/                  # 3.2 Vascular Keypoints (Pure-RGB Frangi+Sato skeleton, polar hist & 2-pt RANSAC)
│   ├── README_MODULE4.md
│   └── REPORT_MODULE4.md
├── 模块五/                  # 3.3 & 4. SuperRetina reproduction, Rot-FT, two-stage cascade & FAR/FRR calibration
│   ├── src/                 # Inference, stress test, fine-tuning & HOG/ResNet cascade scripts
│   ├── weights/             # Rotation fine-tuned checkpoint
│   ├── results/             # Metrics JSON & score matrices
│   ├── requirements.txt     # Module 5 dependencies
│   └── MODULE5_REPORT_V2.md
├── 可视化/                  # Final 62-slide PPT & report figure generation scripts and assets
│   ├── src/                 # Final PPT builder (build_ppt_v22.py) & 19 figure scripts
│   ├── ppt_assets/          # 139 active high-DPI assets used in the final deck
│   └── report_figures/      # 16 composite high-DPI report figures
├── 展示PPT/                 # Anonymized final presentation deck (62 slides) & speaker notes (DOCX + MD)
└── LICENSE                  # MIT License
```

### Environment & Reproduction
- **Tested Environment**: Windows 11 / Intel Core i5-14600K / NVIDIA GeForce RTX 5070 (CUDA 12.8) / Python 3.12.10 / PyTorch 2.11.0+cu128 / OpenCV 5.0.0 / NumPy 2.4.4 / scikit-learn 1.9.1
- **Quickstart**:
  1. Clone the repository: `git clone https://github.com/piliath/retinal-fundus-image-authentication.git`
  2. Download the cleaned lossless PNG Vistel & FIRE benchmark from [ModelScope](https://www.modelscope.cn/datasets/Lihuahua2022/retinal-fundus-image-authentication) (or regenerate it via `预处理/src/`).
  3. Follow each module's `README.md` / `README_MODULE*.md` to run individual benchmarks, fine-tuning, or cascade evaluation.

---

## References

1. Liu J, Li X, Wei Q, et al. *Semi-supervised Keypoint Detector and Descriptor for Retinal Image Matching*. ECCV 2022.
2. Hernandez-Matas C, Zabulis X, Triantafyllou A, et al. *FIRE: Fundus Image Registration Dataset*. Modeling and Artificial Intelligence in Ophthalmology, 2017.
3. Lowe D G. *Distinctive Image Features from Scale-Invariant Keypoints*. IJCV, 2004.
4. Dalal N, Triggs B. *Histograms of Oriented Gradients for Human Detection*. CVPR 2005.
5. He K, Zhang X, Ren S, Sun J. *Deep Residual Learning for Image Recognition*. CVPR 2016.
6. Fischler M A, Bolles R C. *Random Sample Consensus: A Paradigm for Model Fitting*. Communications of the ACM, 1981.
