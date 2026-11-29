# IEEE Research Documentation Source: Interpretable Five-Grade Diabetic Retinopathy Severity Classification Using CLAHE Preprocessing, Class-Weighted Focal Loss, and EfficientNet-B1

> **Document Purpose & Provenance Notice:** This document serves as the verified primary technical knowledge source for drafting an IEEE conference paper on the diabetic retinopathy severity classification system implemented in this repository. Every architectural detail, hyperparameter, dataset count, preprocessing operation, and experimental metric is traced directly to the source code, manifest files, saved checkpoint (`checkpoints/best_model.pth`), and evaluation artifacts in the repository. **No synthetic results or unverified clinical claims are included.** This system is an academic research prototype and is **not** clinically validated or suitable for autonomous medical diagnosis.

---

## 1. Proposed Research Title

**An Interpretable Deep Learning Pipeline for Five-Grade Diabetic Retinopathy Severity Classification Using LAB-CLAHE Preprocessing, Class-Weighted Focal Loss, and EfficientNet-B1**

---

## 2. Abstract

Diabetic retinopathy (DR) is a progressive retinal microvascular complication of diabetes mellitus and a leading cause of preventable visual impairment globally. Automated severity grading from color retinal fundus photographs offers potential utility for research-grade screening support, yet remains challenging due to severe class imbalance, substantial inter-image illumination and resolution variability, subtle morphological boundaries between adjacent clinical grades, and the presence of exact duplicate and conflicting-label records in public benchmark datasets. This study presents an end-to-end, reproducible deep learning classification pipeline built on the APTOS 2019 Blindness Detection dataset and an ImageNet-pretrained EfficientNet-B1 backbone (`6,519,589` trainable parameters). Prior to modeling, a cryptographic SHA-256 deduplication audit of the `3,662` original training images identified `123` exact duplicate groups (`251` involved images, `128` redundant copies), including `30` groups (`62` records) carrying conflicting severity labels; excluding ambiguous records and retaining one representative per consistent group yielded `3,504` clean images partitioned via stratified sampling into `2,803` training, `350` validation, and `351` held-out test samples. A deterministic preprocessing pipeline applies Contrast Limited Adaptive Histogram Equalization (CLAHE, clip limit `2.0`, `8 × 8` tile grid) strictly to the CIE LAB luminance channel before resizing to `224 × 224` pixels and applying ImageNet normalization. To mitigate extreme class imbalance across the five ordinal grades (No DR, Mild, Moderate, Severe, Proliferative DR), the model is trained for `30` epochs using the AdamW optimizer (`lr = 0.0002`, weight decay `0.0001`) and a class-weighted Focal Loss (`gamma = 2.0`) incorporating label smoothing (`0.05`). On the strictly held-out test set (`n = 351`), the selected epoch-30 checkpoint (`best_model.pth`) achieves an overall accuracy of `0.82051` (`82.05%`), a Quadratic Weighted Kappa (QWK) of `0.87956`, a Macro ROC-AUC of `0.87237`, a Weighted ROC-AUC of `0.93212`, a Weighted F1-score of `0.81577`, and a Macro F1-score of `0.64499`. Per-class evaluation reveals strong discrimination on No DR (`F1 = 0.9778`, `AUC = 0.9811`) and Moderate DR (`F1 = 0.7551`, `AUC = 0.9112`), contrasted with lower recall in minority Severe (`F1 = 0.4375`, `AUC = 0.7286`) and Proliferative DR (`F1 = 0.4545`, `AUC = 0.8194`) classes alongside an observed training-to-validation generalization gap. Qualitative inspection using Gradient-weighted Class Activation Mapping (Grad-CAM) over the final convolutional block illustrates spatial attention on both correct and misclassified test samples, underscoring the value and current limitations of post-hoc saliency in non-clinically-validated research pipelines.

---

## 3. Keywords

Diabetic Retinopathy, Fundus Photography, EfficientNet-B1, Transfer Learning, Contrast Limited Adaptive Histogram Equalization (CLAHE), Focal Loss, Class Imbalance, Quadratic Weighted Kappa, Grad-CAM, APTOS 2019.

---

## 4. Introduction

### 4.1 Research Problem and Motivation

Diabetic retinopathy (DR) is a sight-threatening microvascular sequela of chronic hyperglycemia affecting the retinal capillary network. Progressive microvascular damage manifests through characteristic retinal lesions—including microaneurysms, intraretinal hemorrhages, hard exudates, cotton-wool spots, venous beading, intraretinal microvascular abnormalities (IRMA), and neovascularization—which, if undetected and unmanaged, can progress to irreversible vision loss. Routine ophthalmic screening through color retinal fundus photography enables earlier identification of referable disease stages. However, manual grading of large screening volumes is labor-intensive, requires trained specialist expertise, and exhibits inter-observer variability, particularly near boundary thresholds separating mild, moderate, and severe non-proliferative grades.

### 4.2 Clinical Significance of Multi-Grade Severity Classification

Rather than reducing diabetic retinopathy to a binary presence/absence task, clinical grading systems stratify disease progression across five ordinal severity categories:

| Label | Severity Category | Clinical Disease Stage |
| :---: | :--- | :--- |
| **0** | **No DR** | No visible signs of diabetic retinopathy |
| **1** | **Mild** | Mild non-proliferative diabetic retinopathy (NPDR) |
| **2** | **Moderate** | Moderate non-proliferative diabetic retinopathy (NPDR) |
| **3** | **Severe** | Severe non-proliferative diabetic retinopathy (NPDR) |
| **4** | **Proliferative DR** | Proliferative diabetic retinopathy (PDR) |

Distinguishing among all five severity grades is clinically and methodologically important because follow-up intervals, referral urgency, and intervention thresholds differ substantially across the spectrum. Confusing *No DR* (Grade 0) with *Mild* (Grade 1) affects early surveillance sensitivity, whereas under-grading *Severe NPDR* (Grade 3) or *Proliferative DR* (Grade 4) as *Moderate NPDR* (Grade 2) carries elevated risk of delayed specialist referral.

### 4.3 Challenges in Automated Retinal Image Classification

Automated multi-grade DR classification from real-world fundus datasets presents four primary technical challenges observed directly in the APTOS 2019 cohort:

1. **Severe Class Imbalance:** Healthy retinas (No DR) and Moderate NPDR dominate the dataset, whereas Mild, Severe, and Proliferative DR constitute minority categories, biasing standard cross-entropy optimization toward majority classes.
2. **Image Acquisition Heterogeneity:** Fundus photographs vary widely in native spatial resolution (ranging from `474 × 358` to `4,288 × 2,848` pixels in the clean cohort), aspect ratio (`1.00` to `1.51`), mean brightness (`13.32` to `119.08` on a `0–255` scale), and contrast (`11.63` to `92.67`), reflecting diverse camera hardware, pupil dilation, and illumination conditions.
3. **Dataset Duplication and Label Noise:** Exact binary-identical image files appear multiple times within the raw APTOS 2019 training set, including groups assigned contradictory severity diagnoses, creating risks of train/validation/test data leakage and noisy supervision if left unaudited.
4. **Fine-Grained Ordinal Boundaries and Interpretability:** Subtle microaneurysms or peripheral neovascular tufts occupy a small fraction of the retinal field, complicating visual discrimination at downsampled neural network input resolutions (`224 × 224`) and necessitating visual attribution mechanisms to inspect model behavior.

### 4.4 Research Objectives, Scope, and Contributions

The objective of this work is to design, verify, and rigorously evaluate a reproducible, interpretable deep learning pipeline for five-class diabetic retinopathy severity classification using the APTOS 2019 dataset. Specifically, the scope encompasses:

- **Cryptographic Data Auditing and Leak-Controlled Splitting:** Detecting exact file duplicates via SHA-256 hashing, excluding conflicting-label duplicate groups, and establishing a permanent stratified 80/10/10 train/validation/test manifest (`split_manifest.csv`).
- **Luminance-Specific Fundus Preprocessing:** Applying deterministic CIE LAB CLAHE enhancement prior to `224 × 224` resizing and ImageNet standardization.
- **Imbalance-Aware Transfer Learning:** Fine-tuning an ImageNet-pretrained EfficientNet-B1 architecture under a custom inverse-frequency class-weighted Focal Loss with label smoothing (`epsilon = 0.05`) and AdamW optimization.
- **Rigorous, Uninflated Evaluation and Explainability:** Reporting held-out test metrics across accuracy, precision, recall, Macro/Weighted F1, Quadratic Weighted Kappa, multiclass One-vs-Rest ROC-AUC, full confusion matrices, generalization-gap diagnostics, and Grad-CAM visualizations over both correct and misclassified predictions.

**Scope Disclaimer:** This system is an academic computer vision research prototype developed on a single benchmark dataset. It has **not** undergone prospective clinical validation, external multi-center testing, or regulatory review, and is **not** intended for autonomous clinical diagnosis.

---

## 5. Related Work

Automated diabetic retinopathy grading has evolved from handcrafted lesion detectors (targeting microaneurysms, exudates, and vascular morphology) to end-to-end convolutional neural networks (CNNs) trained directly on fundus photographs [1]. Early competition benchmarks such as the Kaggle APTOS 2019 Blindness Detection challenge standardized five-grade severity evaluation using Quadratic Weighted Kappa (QWK) to penalize predictions proportional to squared ordinal distance [2].

### 5.1 EfficientNet Architectures and Compound Scaling

Tan and Le [3] introduced the EfficientNet family by pairing neural architecture search (NAS) for a baseline network (EfficientNet-B0) with a principled compound scaling strategy that uniformly scales network depth, width, and input resolution under a fixed resource constraint. Compared with heavier residual backbones, EfficientNet variants achieve strong representational efficiency per parameter, making them attractive for medical imaging workflows constrained by single-GPU memory budgets.

### 5.2 Contrast Enhancement in Fundus Imaging

Uneven retinal illumination and low local contrast frequently obscure microaneurysms and intraretinal hemorrhages. Contrast Limited Adaptive Histogram Equalization (CLAHE), formulated by Zuiderveld [4], partitions an image into contextual tile regions and constrains histogram amplification via a clip limit to prevent noise over-amplification. Applying CLAHE selectively to the luminance (`L`) channel in CIE LAB color space enhances local structural contrast while preserving retinal chromaticity cues.

### 5.3 Handling Class Imbalance and Calibration

To counter extreme class imbalance in visual recognition, Lin et al. [5] proposed Focal Loss, introducing a modulating factor $(1 - p_t)^\gamma$ that down-weights well-classified majority examples and concentrates gradient updates on harder, underrepresented instances. Szegedy et al. [6] demonstrated that Label Smoothing Regularization (LSR) softens hard one-hot targets, mitigating overconfident logit divergence and acting as an empirical regularizer. Loshchilov and Hutter [7] introduced AdamW by decoupling $L_2$ weight decay from adaptive gradient moment scaling, improving generalization stability in deep network fine-tuning.

### 5.4 Post-Hoc Visual Interpretability

In safety-sensitive imaging domains, scalar class predictions alone provide limited diagnostic insight. Selvaraju et al. [8] proposed Gradient-weighted Class Activation Mapping (Grad-CAM), which uses gradients flowing into the final convolutional feature layer to produce coarse spatial localization heatmaps highlighting image regions positively influencing a target class logit without modifying the underlying network architecture.

### 5.5 Reference Pipeline Literature

The overall methodological direction of this project was informed by recent literature combining EfficientNet feature extraction with Grad-CAM interpretability for diabetic retinopathy grading, specifically *"A clinically interpretable deep learning pipeline for diabetic retinopathy classification using EfficientNet, advanced data augmentation and GradCAM"* (Ghadai, Nayak, and Senapati, *BMC Ophthalmology*, 2026) [9]. In contrast to pipelines emphasizing complex training-time augmentations, the final system documented in this work isolates a clean, deterministic LAB-CLAHE preprocessing pipeline paired with EfficientNet-B1, inverse-frequency class-weighted Focal Loss with label smoothing, and Grad-CAM attribution on a deduplicated APTOS 2019 split.

---

## 6. Dataset Description

### 6.1 APTOS 2019 Blindness Detection Dataset

Experiments were conducted using the Asia Pacific Tele-Ophthalmology Society (APTOS) 2019 Blindness Detection dataset [2], accessed locally under `data/APTOS/`. The raw repository distribution comprises:

- **Original Training Records (`data/APTOS/train.csv`):** `3,662` labeled fundus images (`train_images/`).
- **Competition Test Records (`data/APTOS/test.csv`):** `1,928` unlabeled images (`test_images/`), which lack public ground-truth labels and therefore were **not** used for model training or quantitative evaluation. All supervised training, validation, and held-out test evaluation in this work were performed exclusively on audited partitions derived from the `3,662` labeled records.

### 6.2 Original Class Distribution and Imbalance

The raw `3,662` labeled records exhibit pronounced class imbalance across the five DR grades:

| Label | Severity Class | Original Count | Share of Dataset (%) | Imbalance Ratio (vs. Severe) |
| :---: | :--- | :---: | :---: | :---: |
| 0 | No DR | 1,805 | 49.29% | 9.35 : 1 |
| 1 | Mild | 370 | 10.10% | 1.92 : 1 |
| 2 | Moderate | 999 | 27.28% | 5.18 : 1 |
| 3 | Severe | 193 | 5.27% | 1.00 : 1 |
| 4 | Proliferative DR | 295 | 8.06% | 1.53 : 1 |
| **Total** | **All Grades** | **3,662** | **100.00%** | — |

Nearly half of all images belong to *No DR* (`49.29%`), and combined *No DR* + *Moderate* records account for `76.57%` of the dataset, whereas *Severe* represents only `5.27%`.

### 6.3 Image Integrity Audit and Physical Characteristics

An automated image integrity audit (`src/data/dataset_audit.py`, saved to `reports/dataset_audit.csv`) verified all `3,662` training records:

- **Readable Images:** `3,662 / 3,662` (`100%`)
- **Missing Images:** `0`
- **Corrupted Images:** `0`
- **File Format and Color Mode:** `3,662` `PNG` files (`100%`), all in `RGB` mode (`100%`)
- **File Size (`size_kb`):** Mean `2,294.22 KB`, minimum `216.54 KB`, maximum `7,494.43 KB`.
- **Native Dimensions (Raw `3,662` Images):** Width mean `2,015.18 px` (SD `884.30`, range `474–4,288 px`); Height mean `1,526.83 px` (SD `542.66`, range `358–2,848 px`).

Exploratory data analysis (`src/data/run_eda.py`, saved to `reports/eda_statistics.csv` and `data/processed/eda_manifest.csv`) on the `3,504` cleaned images quantified per-class resolution, aspect ratio, mean RGB brightness (`0–255` scale evaluated on `128 × 128` downsampled thumbnails), and contrast (pixel intensity standard deviation):

| Class | Width Mean ± SD (Min–Max, px) | Height Mean ± SD (Min–Max, px) | Aspect Ratio Mean (Range) | Brightness Mean ± SD (Min–Max) | Contrast Mean ± SD (Min–Max) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **No DR (0)** | 1,428.49 ± 627.09 (819–3,216) | 1,204.02 ± 406.45 (614–2,136) | 1.17 (1.00–1.51) | 58.36 ± 17.99 (13.32–119.08) | 56.29 ± 15.09 (14.21–85.37) |
| **Mild (1)** | 2,477.03 ± 651.25 (819–4,288) | 1,790.27 ± 410.62 (614–2,848) | 1.37 (1.00–1.51) | 62.22 ± 12.54 (27.41–110.10) | 55.87 ± 11.77 (16.64–92.67) |
| **Moderate (2)** | 2,632.65 ± 727.26 (474–4,288) | 1,874.00 ± 482.70 (358–2,848) | 1.40 (1.00–1.51) | 63.62 ± 14.27 (24.39–118.56) | 54.34 ± 14.66 (11.63–88.55) |
| **Severe (3)** | 2,630.32 ± 576.70 (640–4,288) | 1,876.19 ± 370.76 (480–2,848) | 1.40 (1.00–1.51) | 60.17 ± 15.14 (30.70–102.56) | 50.43 ± 13.64 (17.70–83.39) |
| **Proliferative (4)** | 2,673.80 ± 776.74 (474–4,288) | 1,909.06 ± 515.11 (358–2,848) | 1.39 (1.00–1.51) | 61.09 ± 13.96 (26.26–114.81) | 52.56 ± 13.12 (12.96–81.18) |
| **Overall (3,504)** | **2,003.50 ± 891.36 (474–4,288)** | **1,525.34 ± 546.63 (358–2,848)** | **1.28 (1.00–1.51)** | **60.42 ± 16.32 (13.32–119.08)** | **55.15 ± 14.55 (11.63–92.67)** |

*Notable Acquisition Pattern:* Mean image resolution in *No DR* (`1,428 × 1,204 px`, aspect ratio `1.17`) is substantially smaller and more square-cropped than in DR-positive grades (`2,477–2,674 px` width, aspect ratio `1.37–1.40`), reflecting differences in camera field-of-view and framing across clinic sites within APTOS 2019. Additionally, wide brightness (`13.32–119.08`) and contrast (`11.63–92.67`) spreads highlight substantial illumination variability, motivating local luminance normalization via CLAHE.

---

## 7. Data Cleaning and Preparation

### 7.1 Cryptographic Duplicate Detection

Exact binary duplicate detection was implemented in `src/data/analyze_duplicates.py` and `src/data/create_clean_manifest.py` by computing the SHA-256 cryptographic digest (`hashlib.sha256`) of the raw bytes of all `3,662` training PNG files. Grouping images by identical SHA-256 hash revealed (`reports/duplicate_analysis.csv`):

| Audit Metric | Verified Count |
| :--- | :---: |
| Readable original training images | 3,662 |
| Exact duplicate hash groups (`group_size > 1`) | 123 |
| Total images involved in duplicate groups | 251 |
| Redundant extra duplicate copies (`251 - 123`) | 128 |
| Duplicate groups with conflicting severity labels | 30 |
| Ambiguous image records excluded (`data/processed/ambiguous_duplicates.csv`) | 62 |
| **Unique clean images retained (`data/processed/clean_manifest.csv`)** | **3,504** |

### 7.2 Deduplication Policy and Rationale

The cleaning script (`src/data/create_clean_manifest.py`) enforced two deterministic rules:

1. **Exclusion of Conflicting-Label Groups:** Any hash group containing more than one distinct diagnosis label (`len(labels) > 1`) was treated as label-ambiguous (`30` groups totaling `62` records) and excluded entirely from modeling. Retaining either copy would inject contradictory supervision or evaluate predictions against an unreliable ground-truth label.
2. **Representative Retention for Consistent Duplicates:** For the `93` duplicate groups sharing an identical diagnosis label (`251 - 62 = 189` images collapsing to `93` unique hashes, removing `96` redundant copies), only the first representative (`images[0]`) was retained.

Accounting check: `3,662` original records `− 62` ambiguous records `− 96` consistent duplicate copies `= 3,504` unique clean records.

**Why Cleaning Improves Evaluation Reliability (and Scope Boundary):** Removing exact duplicate copies prevents identical images from appearing simultaneously in training and validation/test splits, which would otherwise cause direct memorization-based data leakage and artificially inflate validation/test metrics. However, because deduplication was performed using exact-file SHA-256 byte hashes rather than perceptual hashing or patient-level metadata (patient IDs are not available in APTOS 2019), this procedure eliminates *exact byte-identical* duplicates but does **not** guarantee the absence of near-duplicate crops, re-encoded variants, or contralateral-eye / same-patient images across splits.

### 7.3 Clean Class Distribution

| Label | Severity Class | Clean Count | Share of Clean Cohort (%) | Records Removed |
| :---: | :--- | :---: | :---: | :---: |
| 0 | No DR | 1,796 | 51.26% | 9 |
| 1 | Mild | 338 | 9.65% | 32 |
| 2 | Moderate | 922 | 26.31% | 77 |
| 3 | Severe | 177 | 5.05% | 16 |
| 4 | Proliferative DR | 271 | 7.73% | 24 |
| **Total** | **All Grades** | **3,504** | **100.00%** | **158** |

### 7.4 Stratified Training, Validation, and Test Split

Using `src/data/prepare_splits.py` (`RANDOM_SEED = 42`), the `3,504` clean images were partitioned via a two-stage stratified `train_test_split` into an `80% / 10% / 10%` split saved permanently to `data/processed/split_manifest.csv`:

1. Stage 1: `80%` Training (`2,803` images) and `20%` Temporary (`701` images), stratified by `diagnosis`.
2. Stage 2: Temporary pool divided `50% / 50%` into Validation (`350` images) and Testing (`351` images), stratified by `diagnosis`.

Programmatic assertions verified `is_unique` across `id_code`, complete set disjointness among all three splits, and presence of all five severity classes in every partition.

| Split | No DR (0) | Mild (1) | Moderate (2) | Severe (3) | Proliferative DR (4) | Total | Share (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Training** | 1,437 | 270 | 737 | 142 | 217 | **2,803** | 79.99% |
| **Validation** | 179 | 34 | 92 | 18 | 27 | **350** | 9.99% |
| **Testing (Held-Out)** | 180 | 34 | 93 | 17 | 27 | **351** | 10.02% |
| **Total Clean Cohort** | **1,796** | **338** | **922** | **177** | **271** | **3,504** | **100.00%** |

The held-out test split (`351` images) was strictly isolated from training, hyperparameter tuning, and checkpoint selection, and loaded only during final evaluation (`src/models/evaluate.py`) and Grad-CAM visual inspection (`src/models/gradcam.py`).

---

## 8. Proposed Methodology

### 8.1 End-to-End Pipeline Diagram

```mermaid
flowchart LR
    A["Raw APTOS 2019 Fundus Cohort<br/>(3,662 PNG images)"] --> B["SHA-256 Audit & Cleaning<br/>Exclude 30 conflicting groups (62 imgs)<br/>Deduplicate 93 consistent groups"]
    B --> C["Clean Manifest (3,504 images)<br/>Stratified Split (Seed 42)"]
    C --> D1["Train: 2,803 (80%)"]
    C --> D2["Validation: 350 (10%)"]
    C --> D3["Held-Out Test: 351 (10%)"]

    D1 --> E["Deterministic Preprocessing<br/>RGB -> LAB (CLAHE L-ch: clip=2.0, 8x8)<br/>-> LAB2RGB -> Resize 224x224 (INTER_AREA)<br/>-> Tensor [0,1] -> ImageNet Norm"]
    D2 --> E
    D3 --> E

    E --> F["EfficientNet-B1 Backbone<br/>(ImageNet Pretrained, 6,519,589 params)<br/>Dropout (p=0.2) + Linear (1280 -> 5)"]
    F --> G["Training Loop (30 Epochs, Batch 16)<br/>Class-Weighted Focal Loss (gamma=2.0, eps=0.05)<br/>AdamW (lr=2e-4, wd=1e-4)"]
    G --> H["Checkpoint Selection<br/>Max Val Macro F1 (tie-break: Min Val Loss)<br/>-> checkpoints/best_model.pth (Epoch 30)"]

    H --> I["Held-Out Test Evaluation<br/>Accuracy, F1, QWK, Confusion Matrix, ROC-AUC"]
    H --> J["Grad-CAM Explainability<br/>Target Layer: features[-1] (20 Test Cases)"]
```

Text-based sequential overview:

```text
[Raw PNG Image]
   --> (1) PIL Image.open().convert("RGB") -> uint8 (H, W, 3)
   --> (2) cv2.cvtColor(RGB -> LAB) -> split (L, A, B)
   --> (3) cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(L)
   --> (4) cv2.merge(L_clahe, A, B) -> cv2.cvtColor(LAB -> RGB)
   --> (5) cv2.resize(..., (224, 224), interpolation=cv2.INTER_AREA)
   --> (6) torchvision.transforms.functional.to_tensor() -> float32 [3, 224, 224] in [0, 1]
   --> (7) Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
   --> (8) EfficientNet-B1 -> Logits [B, 5] -> Softmax Probabilities
   --> (9) Predicted Grade argmax + Grad-CAM on model.features[-1]
```

### 8.2 Exact Image Preprocessing Pipeline

The frozen deterministic preprocessing pipeline is implemented in `src/data/preprocessing.py` (`preprocess_image`) and invoked uniformly across training, validation, testing, and Grad-CAM evaluation via `RetinaDataset` (`src/data/retina_dataset.py`). **No stochastic data augmentation is applied.** The exact execution order is:

1. **Image Loading & RGB Conversion:** The PNG file is opened via `PIL.Image.open(image_path)` and converted to 3-channel `uint8` RGB (`img.convert("RGB")`).
2. **CIE LAB Color Space Conversion:** The RGB array is transformed into CIE LAB space via `cv2.cvtColor(image, cv2.COLOR_RGB2LAB)`, separating perceptual luminance ($L$) from chromatic opponent channels ($a$, $b$).
3. **Luminance-Only CLAHE:** Contrast Limited Adaptive Histogram Equalization (`cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))`) is applied **exclusively to the $L$ channel** (`apply_clahe_rgb`), and the enhanced $L$ channel is re-merged with the unmodified $a$ and $b$ channels before converting back to RGB (`cv2.COLOR_LAB2RGB`).
4. **Spatial Resizing (Post-CLAHE):** *After* CLAHE enhancement, the image is resized to `224 × 224` pixels using area interpolation (`cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)`), which minimizes aliasing when downsampling high-resolution fundus photographs.
5. **Tensor Conversion:** `PIL.Image.fromarray(image)` followed by `torchvision.transforms.functional.to_tensor` converts the `uint8` `[0, 255]` array into a `float32` tensor of shape `[3, 224, 224]` scaled to `[0.0, 1.0]`.
6. **ImageNet Standardization:** Each channel $c \in \{R, G, B\}$ is normalized using standard ImageNet statistics:
   $$\hat{x}_c = \frac{x_c - \mu_c}{\sigma_c}, \quad \mu = (0.485,\ 0.456,\ 0.406), \quad \sigma = (0.229,\ 0.224,\ 0.225)$$

**Rationale for Operation Ordering:** Applying CLAHE at native resolution prior to `INTER_AREA` downsampling preserves fine vascular and lesion contrast enhancement across local `8 × 8` tiles before spatial compression to `224 × 224`, while restricting equalization to the $L$ channel prevents unnatural color shifts in retinal hemorrhages and exudates.

---

## 9. Model Architecture

The classification network is defined in `src/models/model.py` (`build_model`):

- **Backbone:** `torchvision.models.efficientnet_b1` initialized with `EfficientNet_B1_Weights.DEFAULT` (ImageNet-1K pretrained weights).
- **Input Resolution:** `[B, 3, 224, 224]` (`float32`).
- **Feature Extractor & Classifier Head:**
  - Convolutional stem and seven MBConv stage blocks (`model.features`, ending at `model.features[-1]`, which outputs `1,280` channels).
  - Global average pooling (`model.avgpool`) producing a `1,280`-dimensional feature embedding.
  - Classifier (`model.classifier`):
    - `(0): Dropout(p=0.2, inplace=True)` — preserved from the pretrained EfficientNet-B1 head.
    - `(1): Linear(in_features=1280, out_features=5, bias=True)` — replaces the original 1,000-class ImageNet layer with a 5-class linear projection corresponding to DR grades `0–4`.
- **Verified Parameter Count (`count_parameters`):**
  - Total parameters: **`6,519,589`**
  - Trainable parameters: **`6,519,589`** (`100%` end-to-end fine-tuned)
  - Non-trainable parameters: **`0`**

**Selection Rationale:** EfficientNet-B1 scales baseline EfficientNet-B0 depth, width, and resolution via compound scaling [3] while maintaining a compact `~6.52M` parameter footprint (`~25 MB` fp32 weights). This balances representational capacity against overfitting risk on `2,803` training samples and fits comfortably within the `6.0 GB` VRAM constraint of the NVIDIA GeForce RTX 4050 Laptop GPU at batch size `16`.

---

## 10. Training Configuration

All training hyperparameters are centralized in `src/models/training_config.py` and executed by `src/models/train.py`:

| Hyperparameter / Setting | Verified Value | Source File |
| :--- | :--- | :--- |
| Architecture | `EfficientNet-B1` (ImageNet pretrained) | `src/models/model.py` |
| Input image dimensions | `224 × 224 × 3` | `src/data/preprocessing.py` |
| Output classes ($C$) | `5` (`0: No DR` … `4: Proliferative DR`) | `src/models/model.py` |
| Total epochs | `30` | `src/models/training_config.py` |
| Batch size | `16` | `src/models/training_config.py` |
| Optimizer | `AdamW` | `src/models/training_config.py` |
| Learning rate ($\eta$) | `0.0002` (`2e-4`) | `src/models/training_config.py` |
| Weight decay ($\lambda$) | `0.0001` (`1e-4`) | `src/models/training_config.py` |
| Learning rate scheduler | None implemented | `src/models/train.py` |
| Loss function | Class-weighted Focal Loss + Label Smoothing | `src/models/loss.py` |
| Focal loss gamma ($\gamma$) | `2.0` | `src/models/training_config.py` |
| Label smoothing ($\epsilon$) | `0.05` | `src/models/training_config.py` |
| Random seed | `42` (Python, NumPy, PyTorch CPU & CUDA) | `src/models/train.py` |
| DataLoader workers | `4` (`pin_memory=True`, `persistent_workers=True`) | `src/data/retina_dataset.py` |
| Training augmentation | None (deterministic preprocessing only) | `src/data/retina_dataset.py` |
| Early stopping | None (runs all 30 epochs) | `src/models/train.py` |

### 10.1 Class-Weighted Focal Loss with Label Smoothing

To address class imbalance without resampling the training distribution, `src/models/training_config.py` computes inverse-frequency weights from the training split counts $\mathbf{n} = [1437, 270, 737, 142, 217]$ ($N = 2803$, $C = 5$):

$$w_c = \frac{\sum_{j=0}^{C-1} n_j}{C \cdot n_c}$$

This produces the verified per-class weight vector:

| Class ($c$) | Training Count ($n_c$) | Computed Weight ($w_c$) |
| :---: | :---: | :---: |
| 0 (No DR) | 1,437 | `0.390118` |
| 1 (Mild) | 270 | `2.076296` |
| 2 (Moderate) | 737 | `0.760651` |
| 3 (Severe) | 142 | `3.947887` |
| 4 (Proliferative DR) | 217 | `2.583410` |

In `src/models/loss.py` (`FocalLoss`), given raw logits $\mathbf{z} \in \mathbb{R}^{B \times C}$ and ground-truth labels $y_i \in \{0, \dots, C-1\}$, log-probabilities $\log p_{i,c} = \log \text{softmax}(\mathbf{z}_i)_c$ and probabilities $p_{i,c} = \exp(\log p_{i,c})$ are computed alongside label-smoothed target distributions $\tilde{y}_{i,c}$:

$$\tilde{y}_{i,c} = \begin{cases} 1 - \epsilon + \dfrac{\epsilon}{C}, & c = y_i \\[6pt] \dfrac{\epsilon}{C}, & c \neq y_i \end{cases}$$

For $\epsilon = 0.05$ and $C = 5$, $\tilde{y}_{i, y_i} = 0.96$ and $\tilde{y}_{i, c \neq y_i} = 0.01$. The per-sample focal loss modulates each class term by $(1 - p_{i,c})^\gamma$ ($\gamma = 2.0$) and scales by $w_c$:

$$\mathcal{L}_{\text{Focal-LS}} = \frac{1}{B} \sum_{i=1}^{B} \sum_{c=0}^{C-1} -\tilde{y}_{i,c} \cdot w_c \cdot (1 - p_{i,c})^\gamma \cdot \log p_{i,c}$$

### 10.2 Checkpoint Selection Criterion

No early-stopping patience mechanism was implemented; training executed for all `30` epochs. After each epoch, `src/models/train.py` evaluated the model on the validation split (`350` images) and saved `checkpoints/best_model.pth` whenever:

$$\text{Val Macro F1} > \text{Best Val Macro F1} \quad \text{or} \quad \left(\text{Val Macro F1} = \text{Best Val Macro F1} \;\land\; \text{Val Loss} < \text{Best Val Loss}\right)$$

The highest validation Macro F1 occurred at **Epoch 30** (`0.77868`), which was saved as the final checkpoint (`checkpoints/best_model.pth`).

---

## 11. Experimental Setup

### 11.1 Computational Environment

The hardware and software stack verified in this workspace comprises:

- **GPU Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (`6.0 GB` VRAM, CUDA enabled)
- **Operating System:** Windows 10/11 (`Windows-10-10.0.26300-SP0`)
- **Python Runtime:** Python `3.11.15` (active PyTorch CUDA Conda environment `intentiq`; `Python 3.10.11` also present on host)
- **Core Libraries Verified:**
  - `torch 2.11.0+cu128`
  - `torchvision 0.26.0+cu128`
  - `opencv-python (cv2) 5.1.0`
  - `Pillow 12.3.0`
  - `numpy 2.4.6`
  - `pandas 3.0.3`
  - `scikit-learn 1.9.0`
  - `matplotlib 3.11.0`
  - `seaborn 0.13.2`
  - `tqdm 4.68.3`

### 11.2 Numerical Safety & Reproducibility Controls

Both `src/models/train.py` and `src/models/evaluate.py` enforce explicit finiteness checks (`torch.isfinite`) on logits, losses, gradients, and updated model parameters at every epoch and inference pass, with `RANDOM_SEED = 42` fixed across `random`, `numpy`, `torch.manual_seed`, and `torch.cuda.manual_seed_all`.

### 11.3 Evaluation Metrics Definitions

Let $N$ be sample count, $C = 5$ classes, $y_i$ true label, $\hat{y}_i$ predicted label, and $TP_c, FP_c, FN_c$ class-$c$ counts:

- **Overall Accuracy:** $\text{Acc} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}(\hat{y}_i = y_i)$.
- **Per-Class Precision, Recall, and F1-Score:**
  $$P_c = \frac{TP_c}{TP_c + FP_c}, \quad R_c = \frac{TP_c}{TP_c + FN_c}, \quad F1_c = \frac{2 P_c R_c}{P_c + R_c}$$
- **Macro vs. Weighted Averaging:** Macro F1 averages $F1_c$ uniformly across all $C$ classes ($\frac{1}{C}\sum_c F1_c$), treating rare classes (*Severe*, *Proliferative DR*) equally with *No DR*. Weighted F1 weights each $F1_c$ by class support ($\sum_c \frac{n_c}{N} F1_c$), making it sensitive to majority-class accuracy.
- **Quadratic Weighted Kappa ($\kappa_w$):** Measures inter-rater agreement between true and predicted ordinal grades with quadratic disagreement penalty weights $W_{a,b} = \frac{(a-b)^2}{(C-1)^2}$:
  $$\kappa_w = 1 - \frac{\sum_{a,b} W_{a,b} O_{a,b}}{\sum_{a,b} W_{a,b} E_{a,b}}$$
  where $O_{a,b}$ is the observed confusion count and $E_{a,b}$ is the expected count under independence.
- **Multiclass One-vs-Rest (OvR) ROC-AUC:** Area under the receiver operating characteristic curve computed per class $c$ by binarizing $y_i = c$ against all other classes using predicted softmax probabilities $p_{i,c}$, then aggregated via unweighted Macro average and support-weighted average.

---

## 12. Results and Evaluation

### 12.1 Training Progression and Epoch-30 Logs

Training (`src/models/train.py`, logged in `reports/training_history.csv`) ran for `30` epochs. Key milestone epochs from the saved CSV log are summarized below:

| Epoch | Train Loss | Train Acc (`model.train()`)* | Val Loss | Val Acc (`model.eval()`) | Val Macro F1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.73894 | 0.6272 | 0.52733 | 0.7514 | 0.6066 |
| 2 | 0.53477 | 0.7727 | 0.43647 | 0.8400 | 0.7434 |
| 5 | 0.32778 | 0.9040 | 0.47531 | 0.8486 | 0.7345 |
| 8 | 0.25582 | 0.9679 | 0.51710 | 0.8571 | 0.7522 |
| 10 | 0.23681 | 0.9779 | 0.48634 | 0.8257 | 0.7167 |
| 15 | 0.22219 | 0.9889 | 0.52924 | 0.8343 | 0.7204 |
| 20 | 0.22006 | 0.9875 | 0.54732 | 0.8371 | 0.7086 |
| 25 | 0.22274 | 0.9839 | 0.54630 | 0.8429 | 0.7214 |
| 28 | 0.20833 | 0.9943 | 0.51948 | 0.8657 | 0.7672 |
| **30 (Best)** | **0.20341** | **0.9971** | **0.52474** | **0.8714** | **0.7787** |

*\*Methodological Note:* Training-loop accuracy (`0.9971` at Epoch 30) was accumulated across mini-batches while `model.train()` was active (with Dropout `p = 0.2` and batch-updating BatchNorm statistics) and therefore is **not** directly comparable to evaluation-mode validation accuracy.

### 12.2 Evaluation-Mode Generalization Gap Diagnostic

To establish an apples-to-apples comparison between training and validation performance under identical deterministic inference (`model.eval()`, fixed BatchNorm statistics, zero dropout), `src/models/diagnose_generalization.py` evaluated `checkpoints/best_model.pth` (Epoch 30) on both splits (`reports/diagnostics/generalization_diagnostic.json`, `generalization_summary.csv`):

| Split | Samples | Loss | Accuracy | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Training (`model.eval()`)** | 2,803 | 0.19739 | 0.9979 (`0.99786`) | 0.9933 (`0.99334`) | 0.9979 (`0.99786`) |
| **Validation (`model.eval()`)** | 350 | 0.52474 | 0.8714 (`0.87143`) | 0.7787 (`0.77868`) | 0.8751 (`0.87514`) |
| **Generalization Gap** | — | **+0.32734** | **12.64 pp** | **21.47 pp** | **12.27 pp** |

Per-class diagnostic breakdown (`generalization_diagnostic.json`):

| Class | Train P / R / F1 (`n=2,803`) | Validation P / R / F1 (`n=350`) | Validation Support |
| :--- | :---: | :---: | :---: |
| No DR | 1.0000 / 1.0000 / 1.0000 | 0.9943 / 0.9665 / 0.9802 | 179 |
| Mild | 1.0000 / 1.0000 / 1.0000 | 0.6053 / 0.6765 / 0.6389 | 34 |
| Moderate | 1.0000 / 0.9986 / 0.9993 | 0.8085 / 0.8261 / 0.8172 | 92 |
| Severe | 0.9789 / 0.9789 / 0.9789 | 0.5455 / 0.6667 / 0.6000 | 18 |
| Proliferative DR | 0.9862 / 0.9908 / 0.9885 | 0.9545 / 0.7778 / 0.8571 | 27 |

The `12.64` percentage-point accuracy gap and `21.47` percentage-point Macro F1 gap indicate substantial memorization of the `2,803` training images (near-100% training Macro F1) relative to unseen validation samples, particularly for *Mild* (`0.6389` F1) and *Severe* (`0.6000` F1).

### 12.3 Final Held-Out Test Set Results (`n = 351`)

Final single-pass evaluation of `checkpoints/best_model.pth` on the untouched test split (`reports/test_metrics.json`) yielded:

| Evaluation Metric | Held-Out Test Result (`n = 351`) |
| :--- | :---: |
| **Test Accuracy** | **0.82051** (`288 / 351 = 82.05%`) |
| **Macro Precision** | 0.66689 |
| **Macro Recall** | 0.63465 |
| **Macro F1-score** | **0.64499** |
| **Weighted Precision** | 0.81614 |
| **Weighted Recall** | 0.82051 |
| **Weighted F1-score** | **0.81577** |
| **Quadratic Weighted Kappa (QWK)** | **0.87956** |
| **Macro ROC-AUC (OvR)** | **0.87237** |
| **Weighted ROC-AUC (OvR)** | **0.93212** |

### 12.4 Per-Class Held-Out Test Results

Exact per-class metrics from `reports/per_class_metrics.csv` (and rounded to two decimal places for summary comparison):

| Class | Precision (Exact / 2 d.p.) | Recall (Exact / 2 d.p.) | F1-score (Exact / 2 d.p.) | Support |
| :--- | :---: | :---: | :---: | :---: |
| **No DR (0)** | 0.9778 / **0.98** | 0.9778 / **0.98** | 0.9778 / **0.98** | 180 |
| **Mild (1)** | 0.5833 / **0.58** | 0.6176 / **0.62** | 0.6000 / **0.60** | 34 |
| **Moderate (2)** | 0.7184 / **0.72** | 0.7957 / **0.80** | 0.7551 / **0.76** | 93 |
| **Severe (3)** | 0.4667 / **0.47** | 0.4118 / **0.41** | 0.4375 / **0.44** | 17 |
| **Proliferative DR (4)** | 0.5882 / **0.59** | 0.3704 / **0.37** | 0.4545 / **0.45** | 27 |
| **Macro / Total** | **0.6669** | **0.6347** | **0.6450** | **351** |

**Why Accuracy Alone Is Insufficient:** With `51.28%` (`180 / 351`) of test samples belonging to *No DR* and `77.78%` (`273 / 351`) belonging to *No DR* or *Moderate*, overall accuracy (`82.05%`) and Weighted F1 (`0.8158`) are heavily dominated by majority classes. By contrast, Macro F1 (`0.6450`) exposes weak recall on clinically critical minority grades (*Severe* recall `0.4118`, *Proliferative DR* recall `0.3704`). Quadratic Weighted Kappa (`0.8796`) remains relatively high because most misclassifications fall into adjacent ordinal grades rather than distant extremes.

---

## 13. Confusion Matrix Analysis

### 13.1 Held-Out Test Confusion Matrix (`n = 351`)

Verified directly from `reports/test_predictions.csv` and `reports/figures/test_confusion_matrix.png`:

| True Grade \ Predicted Grade | No DR (0) | Mild (1) | Moderate (2) | Severe (3) | Proliferative DR (4) | Total Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **No DR (0)** | **176** | 3 | 1 | 0 | 0 | 180 |
| **Mild (1)** | 2 | **21** | 11 | 0 | 0 | 34 |
| **Moderate (2)** | 2 | 10 | **74** | 4 | 3 | 93 |
| **Severe (3)** | 0 | 0 | 6 | **7** | 4 | 17 |
| **Proliferative DR (4)** | 0 | 2 | 11 | 4 | **10** | 27 |
| **Total Predicted** | **180** | **36** | **103** | **15** | **17** | **351** |

### 13.2 Observed Error Patterns

1. **Strong Separation of Healthy Retinas:** Out of `180` true *No DR* test images, `176` (`97.78%`) were correctly classified; only `3` were predicted as *Mild* and `1` as *Moderate*, with `0` false predictions in *Severe* or *Proliferative DR*.
2. **Neighboring Ordinal Boundary Confusion:** Misclassifications concentrate strongly between adjacent grades:
   - `11` of `34` *Mild* images (`32.35%`) were over-predicted as *Moderate*, while `10` of `93` *Moderate* images (`10.75%`) were under-predicted as *Mild*.
   - `6` of `17` *Severe* images (`35.29%`) were under-predicted as *Moderate*, and `4` (`23.53%`) were predicted as *Proliferative DR*.
3. **Under-Recognition of Proliferative and Severe Cases:** Only `7 / 17` (`41.18%`) *Severe* and `10 / 27` (`37.04%`) *Proliferative DR* images were correctly recalled. Notably, `11 / 27` (`40.74%`) *Proliferative DR* cases were classified as *Moderate* and `4 / 27` (`14.81%`) as *Severe*, while `2 / 27` (`7.41%`) were predicted as *Mild*. Thus, `62.96%` (`17 / 27`) of *Proliferative DR* cases in the test split were under-graded. Notice also that validation-set *Proliferative DR* recall (`21 / 27 = 77.78%` in `validation_confusion_matrix.csv`) did not transfer stably to the held-out test set (`10 / 27 = 37.04%`), demonstrating high variance across small `n = 27` minority test partitions.

---

## 14. ROC-AUC Analysis

Multiclass One-vs-Rest (OvR) ROC curves were generated in `src/models/evaluate.py` (`reports/figures/test_roc_curves.png`) using `label_binarize` and continuous softmax class probabilities over the `351` test images:

| Class | OvR ROC-AUC (`reports/figures/test_roc_curves.png` / Exact) | Test Support |
| :--- | :---: | :---: |
| **No DR (0)** | **0.981** (`0.981059`) | 180 |
| **Mild (1)** | **0.922** (`0.921600`) | 34 |
| **Moderate (2)** | **0.911** (`0.911186`) | 93 |
| **Severe (3)** | **0.729** (`0.728602`) | 17 |
| **Proliferative DR (4)** | **0.819** (`0.819387`) | 27 |
| **Macro ROC-AUC** | **0.87237** (`0.872367`) | 351 |
| **Weighted ROC-AUC** | **0.93212** (`0.932123`) | 351 |

**Interpretation:** High ranking separability for *No DR* (`0.981`), *Mild* (`0.922`), and *Moderate* (`0.911`) shows that the softmax probabilities rank healthy vs. early/intermediate cases well across operating thresholds. In contrast, *Severe* exhibits the lowest OvR ROC-AUC (`0.729`), and *Proliferative DR* achieves `0.819` ROC-AUC despite low hard-threshold recall (`0.3704`), indicating that probability rankings retain partial signal for *Proliferative DR* even when the `argmax` decision rule assigns cases to *Moderate* or *Severe*.

---

## 15. Grad-CAM Interpretability

### 15.1 Implementation

Post-hoc visual explanations were generated using `src/models/gradcam.py` (`GradCAM`) loading `checkpoints/best_model.pth`. Forward activation maps $A^k$ and backpropagated gradients $\frac{\partial y^c}{\partial A^k}$ were captured via PyTorch hooks attached to the final convolutional feature block (`target_layer = model.features[-1]`), where $y^c$ is the raw pre-softmax logit of the predicted class $c$:

$$\alpha_k^c = \frac{1}{H \cdot W} \sum_{i=1}^{H} \sum_{j=1}^{W} \frac{\partial y^c}{\partial A_{i,j}^k}, \quad L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_{k} \alpha_k^c A^k\right)$$

The resulting activation map $L_{\text{Grad-CAM}}^c$ is bilinearly upsampled to `224 × 224`, min-max normalized to `[0, 1]`, colorized with OpenCV `COLORMAP_JET`, and alpha-blended (`0.55` preprocessed image + `0.45` heatmap) to produce 3-panel comparison figures (`Preprocessed Fundus Image`, `Grad-CAM Heatmap`, `Grad-CAM Overlay`).

### 15.2 Selected Test Cases and Qualitative Observations

In `reports/gradcam/gradcam_results.csv`, `20` held-out test samples were selected (`2` correct and `2` incorrect per true class across all `5` grades; `10` correct, `10` incorrect). All `351` predictions in `reports/gradcam/all_test_predictions.csv` exactly match `reports/test_predictions.csv`.

| Image ID (`id_code`) | True Class | Predicted Class | Softmax Confidence | Outcome |
| :--- | :--- | :--- | :---: | :--- |
| `5728b8aa98ef` | 0 (No DR) | 0 (No DR) | 0.6194 | Correct |
| `8dafa62f9322` | 0 (No DR) | 0 (No DR) | 0.5897 | Correct |
| `cb02bb47fdc5` | 0 (No DR) | 1 (Mild) | 0.7920 | Incorrect |
| `b0f8613305a3` | 0 (No DR) | 1 (Mild) | 0.6368 | Incorrect |
| `a19ecd0a706e` | 1 (Mild) | 1 (Mild) | 0.7630 | Correct |
| `5090917a2676` | 1 (Mild) | 1 (Mild) | 0.4269 | Correct |
| `4cae247d9909` | 1 (Mild) | 0 (No DR) | 0.6058 | Incorrect |
| `64eb5a79dfdd` | 1 (Mild) | 2 (Moderate) | 0.6155 | Incorrect |
| `c3acf47700ea` | 2 (Moderate) | 2 (Moderate) | 0.6582 | Correct |
| `1c578b72d7b3` | 2 (Moderate) | 2 (Moderate) | 0.6373 | Correct |
| `7102f29e052e` | 2 (Moderate) | 4 (Proliferative DR) | 0.5160 | Incorrect |
| `c7e827fc7f41` | 2 (Moderate) | 3 (Severe) | 0.4689 | Incorrect |
| `8a234d68b27e` | 3 (Severe) | 3 (Severe) | 0.8130 | Correct |
| `74eee788edee` | 3 (Severe) | 3 (Severe) | 0.7021 | Correct |
| `7e160c8b611e` | 3 (Severe) | 2 (Moderate) | 0.4855 | Incorrect |
| `8958a4d17b7e` | 3 (Severe) | 2 (Moderate) | 0.3539 | Incorrect |
| `58b866484a05` | 4 (Proliferative DR) | 4 (Proliferative DR) | 0.5397 | Correct |
| `08a3875063c3` | 4 (Proliferative DR) | 4 (Proliferative DR) | 0.6846 | Correct |
| `94ef1d14597f` | 4 (Proliferative DR) | 2 (Moderate) | 0.5959 | Incorrect |
| `fa59221cf464` | 4 (Proliferative DR) | 3 (Severe) | 0.7735 | Incorrect |

Visual inspection of saved overlays (e.g., `8a234d68b27e_correct.png` and `fa59221cf464_incorrect.png`) confirms that Grad-CAM localizes broad supero-temporal/parafoveal retinal regions at the spatial resolution of `model.features[-1]` (`7 × 7` feature map upsampled to `224 × 224`). However, because Grad-CAM produces coarse spatial heatmaps and lacks pixel-level lesion segmentation ground truth in APTOS 2019, it serves only as a qualitative debugging aid and **does not prove** that the model relies on clinically valid retinal pathology. For example, in `fa59221cf464_incorrect.png` (true *Proliferative DR* misclassified as *Severe* at confidence `0.7735`), panretinal photocoagulation laser scars are visible across the superior retina where high Grad-CAM activation concentrates, highlighting how treated or scarred retinas can confound severity classification.

---

## 16. Discussion

1. **Disparity Between Overall Metrics and Minority-Class Sensitivity:** Observed test accuracy (`82.05%`), Weighted F1 (`0.8158`), Weighted ROC-AUC (`0.9321`), and QWK (`0.8796`) appear strong in aggregate, yet Macro F1 (`0.6450`) and per-class recall for *Severe* (`41.18%`) and *Proliferative DR* (`37.04%`) demonstrate that aggregate metrics mask under-performance on advanced disease stages.
2. **Generalization Gap (`12.64 pp` Accuracy, `21.47 pp` Macro F1):** Evaluation-mode diagnostics show near-ceiling training performance (`99.79%` accuracy, `0.9933` Macro F1) against `87.14%` validation accuracy (`0.7787` Macro F1) and `82.05%` test accuracy (`0.6450` Macro F1). Several repository-observed factors plausibly contribute to this drop: (a) small minority sample sizes (`142` training / `18` validation / `17` test for *Severe*, and `217` / `27` / `27` for *Proliferative DR*), (b) absence of training data augmentation or learning-rate decay across `30` epochs, and (c) high capacity (`6.52M` parameters) relative to `2,803` training samples.
3. **Confounding Acquisition Differences Across Grades:** As documented in Section 6.3, *No DR* images exhibit substantially lower mean resolution (`1,428 × 1,204 px`) and more square aspect ratios (`1.17`) than DR-positive grades (`2,477–2,674 px` width, aspect ratio `1.37–1.40`). While CLAHE standardizes local luminance, resizing heterogeneous aspect ratios (`1.00` to `1.51`) directly to `224 × 224` without black-border cropping or aspect-preserving padding may introduce camera-specific or framing shortcuts that aid *No DR* separation (`F1 = 0.9778`) without transferring equally across finer *Mild/Moderate/Severe/Proliferative* distinctions.
4. **Effect of `224 × 224` Resolution:** Small lesions such as isolated microaneurysms (defining *Mild DR*) and fine neovascular fronds (defining *Proliferative DR*) suffer spatial attenuation when downsampled from `2,000–4,288 px` native widths to `224 × 224`, offering a plausible explanation for frequent *Mild*/*Moderate* and *Proliferative*/*Moderate* confusion.
5. **Value and Limits of Grad-CAM:** Grad-CAM provides transparent post-hoc inspection of coarse spatial focus and successfully surfaces failure cases (including high-confidence errors such as `cb02bb47fdc5` at `0.7920` and `fa59221cf464` at `0.7735`), but lacks quantitative localization verification.

---

## 17. Limitations

1. **Single-Dataset Training and Lack of External Validation:** All training, validation, and held-out testing rely on `3,504` images from APTOS 2019 alone; cross-dataset generalization to external cohorts (e.g., EyePACS, Messidor-2, IDRiD) has not been evaluated.
2. **Dataset Size and Minority Class Scarcity:** After cleaning, *Severe* (`177` total, `17` test) and *Proliferative DR* (`271` total, `27` test) contain very few examples, producing high variance in validation-to-test minority recall (`77.78%` vs. `37.04%` for *Proliferative DR*).
3. **Generalization Gap and Overfitting:** Near-`100%` training accuracy paired with `82.05%` test accuracy (`0.6450` Macro F1) indicates substantial overfitting under the current 30-epoch, unaugmented training schedule.
4. **Absence of Patient-Level Grouping & Perceptual Deduplication:** Deduplication used exact SHA-256 byte hashing; without patient identifiers or perceptual similarity matching, near-duplicate or bilateral-eye correlations across splits cannot be ruled out.
5. **Low Input Resolution (`224 × 224`) and Lack of Black-Border Cropping:** Direct resizing of varied fundus aspect ratios (`1.00–1.51`) to `224 × 224` without circular fundus ROI cropping compresses small retinal lesions.
6. **No Clinical Validation or Calibration Verification:** Softmax probabilities are uncalibrated confidence scores, and the system has not been evaluated in any clinical reader study.
7. **Coarse Visual Explanations:** Grad-CAM over `features[-1]` yields `7 × 7` spatial resolution heatmaps without lesion-level quantitative localization metrics.

---

## 18. Future Work

The following research directions remain open and have **not** been implemented in this selected baseline:

1. **External Multi-Center Validation:** Evaluate generalization on independent public fundus cohorts (such as IDRiD or Messidor-2) to test robustness against domain shift in camera optics and population demographics.
2. **Higher-Resolution Input & Fundus ROI Cropping:** Introduce automated circular field-of-view cropping and higher input resolutions (e.g., `384 × 384` or `512 × 512`) to preserve microaneurysms and fine neovascular structures.
3. **Ordinal Regression & Threshold Calibration:** Explore ordinal classification heads or QWK-aligned threshold optimization and temperature scaling to reduce adjacent-grade under-grading of *Severe* and *Proliferative DR* and improve probability calibration.
4. **Regularization & Learning-Rate Scheduling:** Investigate cosine annealing learning-rate schedules, early stopping based on validation Macro F1/QWK, and clinically safe geometric/photometric regularization evaluated rigorously against overfitting.
5. **Quantitative Explainability & Reader Studies:** Benchmark saliency localization against pixel-level lesion annotations (microaneurysms, hemorrhages, exudates) and conduct prospective clinician-in-the-loop evaluations before any clinical translation.

---

## 19. Conclusion

This work documents a reproducible, end-to-end deep learning pipeline for five-grade diabetic retinopathy severity classification built on a rigorously audited subset of the APTOS 2019 Blindness Detection dataset. By removing `62` conflicting-label duplicate records and `96` redundant exact copies via SHA-256 hashing, standardizing local fundus luminance through CIE LAB CLAHE (`2.0`, `8 × 8`), and fine-tuning an ImageNet-pretrained EfficientNet-B1 (`6,519,589` parameters) with inverse-frequency class-weighted Focal Loss (`gamma = 2.0`, label smoothing `0.05`), the final checkpoint (`checkpoints/best_model.pth`, Epoch 30) achieves `82.05%` accuracy, `0.87956` QWK, `0.87237` Macro ROC-AUC, and `0.93212` Weighted ROC-AUC on the held-out `351`-image test set. At the same time, transparent per-class reporting (`Macro F1 = 0.64499`), confusion matrix inspection, evaluation-mode generalization diagnostics (`12.64 pp` accuracy gap), and Grad-CAM case analysis expose concrete challenges in minority-class sensitivity (*Severe* and *Proliferative DR*) and overfitting. Together, these verified artifacts establish an honest, traceable empirical baseline for future higher-resolution, externally validated ophthalmic screening research.

---

## 20. References

### Verified IEEE References

[1] M. D. Abràmoff, P. T. Lavin, M. Birch, N. Shah, and J. C. Folk, "Pivotal trial of an autonomous AI-based diagnostic system for detection of diabetic retinopathy in primary care offices," *npj Digital Medicine*, vol. 1, art. no. 39, 2018. *(General clinical context; verify bibliographic page/DOI details if cited directly in final manuscript.)*

[2] Karthik, Maggie, and S. Dane, "APTOS 2019 Blindness Detection," *Kaggle*, 2019. [Online]. Available: https://kaggle.com/competitions/aptos2019-blindness-detection

[3] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. 36th Int. Conf. Mach. Learn. (ICML)*, 2019.

[4] K. Zuiderveld, "Contrast limited adaptive histogram equalization," in *Graphics Gems IV*, P. S. Heckbert, Ed. Academic Press, 1994, pp. 474–485.

[5] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object detection," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017.

[6] C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, "Rethinking the Inception architecture for computer vision," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016.

[7] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019.

[8] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017.

[9] K. K. Ghadai, S. K. Nayak, and B. R. Senapati, "A clinically interpretable deep learning pipeline for diabetic retinopathy classification using EfficientNet, advanced data augmentation and GradCAM," *BMC Ophthalmology*, 2026, doi: 10.1186/s12886-026-04897-4.

### References Requiring Bibliographic Verification

- **Reference [1] (Abràmoff et al., 2018):** Volume/issue/DOI should be cross-checked against publisher metadata before final IEEE submission if retained in the Introduction.
- **References [3], [5], [6], [7], [8]:** Conference proceeding page numbers (e.g., PMLR `vol. 97, pp. 6105–6114` for ICML 2019; IEEE Xplore page ranges and DOIs for ICCV 2017 / CVPR 2016) were not retrieved in full and should be confirmed against IEEE Xplore / PMLR before camera-ready submission.
- **Reference [9] (Ghadai et al., 2026):** Article number / volume / pagination in *BMC Ophthalmology* should be verified directly via `https://doi.org/10.1186/s12886-026-04897-4` prior to submission.
- **Additional Related Work:** Any further comparative diabetic retinopathy classification papers added during manuscript drafting must be independently verified by the authors; none were assumed or fabricated here.
