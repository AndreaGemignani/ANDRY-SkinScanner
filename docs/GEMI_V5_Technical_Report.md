# GEMI V5 — Technical Report & Architectural Specification

**Version:** `GEMI_V5_SOURCE_FINAL_V1` (Internal frozen build `ANDRY_V57b_SOURCE_FINAL_V1`, frozen `2026-12-22T09:16:10Z`)  
**Author:** Andrea Gemignani  
**Code Repository:** https://github.com/AndreaGemignani/ANDRY-SkinScanner  
**Model Weights:** https://huggingface.co/AndreaGemignani/GEMI-V5-SkinScanner  

> **MANDATORY SCOPE BOUNDARY:** **Research only.** GEMI V5 is **not clinically validated**, is **not a medical device**, and is **not approved for clinical diagnosis, screening, or treatment**. Benchmark performance on public retrospective dermoscopy datasets does not equate to prospective clinical safety or regulatory clearance.

---

## 1. Executive Summary

**GEMI V5** is a frozen, deterministic, cross-architecture dermoscopic image classification ensemble designed for safety-oriented research on malignant vs. lower-risk skin lesions across the canonical 8-class ISIC taxonomy:

- **Dangerous / Suspicious classes (`y = 1`):** `MEL` (Melanoma), `BCC` (Basal Cell Carcinoma), `AKIEC` (Actinic Keratosis / Intraepithelial Carcinoma), `SCC` (Squamous Cell Carcinoma).
- **Lower-Risk classes (`y = 0`):** `NV` (Melanocytic Nevus), `BKL` (Benign Keratosis-like Lesion), `DF` (Dermatofibroma), `VASC` (Vascular Lesion).

GEMI V5 combines two structurally complementary backbones—a Vision Transformer (**`google/medsiglip-448`** with LoRA `r=8` + last 6 blocks unfrozen) and a continuous Convolutional Network (**`facebook/convnextv2-base-22k-384`** at `448 × 448` with all 4 stages unfrozen)—both equipped with an internal GPU **Beer-Lambert & Difference-of-Gaussians (DoG) physical chromophore branch**.

Key verified findings:
1. **Strict Zero-Leakage SOTA Arena (`n = 5,729` clean dermoscopy images across `MILK10k_Derm`, `ISIC 2018 Test`, `PH2`):** GEMI V5 ranks **#1 overall (`74.2` Dermoscopy Arena Index)** and **#1 on 14 of 18 scorecard rows**, sweeping 5/5 metrics on the July 2025 histopathology-heavy **`MILK10k_Derm` (`n = 5,137`, 95.7% biopsy-confirmed)** cohort (`ROC-AUC 90.1%`, `MEL AUC 83.4%` — `+10.5 pts` over `DermFM-Zero` and `+13.4 pts` over `DermLIP-PanDerm`).
2. **Untouched Lockbox (`ISIC 2019 Fold 5`, `n = 5,066`):** Passes **5/5 hard safety gates** (`ROC-AUC 0.9498`, `MEL AUC 0.9292`, `MEL vs BKL 0.8862`, `Spec@98% simultaneous 50.67%`, `Histopathology-only MEL AUC 0.9044`, `ECE 0.0133`), with `P(ΔROC > 0) = 1.000` against both constituent experts.
3. **Elimination of Hospital/Border Shortcuts:** On biopsied nevi (`NV`) in the Lockbox, the `BCN / VIDIR` median risk score ratio reaches **`0.900`** (ideal `1.00`), confirming that GEMI V5 discriminates biological lesion features rather than circular hospital borders or unbiopsied follow-up metadata.
4. **Domain Discipline:** GEMI V5 is strictly **100% dermoscopy** (`0` smartphone images in training, validation, or benchmarking). Ordinary smartphone photography (`PAD-UFES-20`) exhibits severe optical domain shift and is intentionally excluded rather than used for cross-domain benchmaxing.

---

## 2. Motivation & Failure-Mode Diagnosis

Early generations (`ANDRY V3A` / `ANDRY V3B`) demonstrated strong aggregate ROC-AUC on ISIC 2019 (`0.9185`), but forensic auditing across clinical centers (`BCN` Barcelona, `VIDIR` Vienna, `MSK` New York) exposed four structural failure modes common across dermatology AI models:

1. **Hospital Border & Framing Shortcuts:** `BCN` images frequently exhibit deep black circular dermatoscope diaphragms (`>60%` dead black pixels) alongside higher biopsy malignancy rates, whereas `VIDIR` serial-imaging follow-up controls are full-frame rectangles with `0%` malignancy. Naive models exploit frame geometry and vignette darkness as a proxy for malignancy.
2. **ViT Patch-Seam Blindness on Micro-Lesions & Fine Borders:** Standard `14 × 14` patch tokenization introduces grid discontinuities that degrade fine capillary/border discrimination compared to continuous convolutional receptive fields.
3. **Color-Temperature & Specular Glare Shift:** Different dermatoscopes (polarized vs. non-polarized LED illuminants) shift raw RGB channels, confounding pigmentary (`MEL`) vs. vascular (`VASC` / amelanotic `MEL`) vs. hyperkeratotic (`BKL`) cues.
4. **Melanoma vs. Benign Keratosis (`MEL vs BKL`) Ambiguity & Unbiopsied Control Inflation:** Ranking melanoma against easy serial-imaging nevi inflates overall AUC without improving the clinically hardest separation: biopsied melanoma vs. biopsied seborrheic keratosis / atypical nevi.

GEMI V5 addresses every single one of these mechanisms directly in preprocessing, network physics, training loss, and cross-architecture ensembling.

---

## 3. Complete 11-Step Frozen Inference Pipeline

At inference time, **zero hospital metadata, zero patient demographics, and zero stochastic augmentations** are used. Every input dermoscopic RGB image traverses the exact deterministic contract below:

| Step | Execution Stage | Exact Process & Mathematical Formula | Purpose / Failure Mode Solved | Tensor / Data Shape |
|---|---|---|---|---|
| **01 · Decode & Guards** | CPU Preproc (`config.py`) | Decode RGB 8-bit image with `0` metadata fields (no center, device, age, or site). | Guarantees 100% metadata-free, hospital-agnostic inference. | `JPEG/PNG/BMP → PIL RGB (W × H)` |
| **02 · Tight Optical FOV Crop** | CPU Preproc (`safe_dermoscopic_border_crop`) | Trims black circular dermatoscope frames (`allow_deep_diaphragm_crop=True`, down to `0.35` preserved area). **Guard:** fires *only* if all 4 outer sides are `≥95%` pitch black (`luma ≤ 14`). Full rectangular frames remain 100% untouched (`enable_canonical_circle_mask=False`). | Recovers small circular diaphragms (e.g., BCN frames with `>60%` dead black margin) without ever amputating full-frame rectangular or acral/nail lesions. | `RGB (W × H) → RGB (W' × H')` |
| **03 · Color Constancy** | CPU Preproc (`shades_of_gray_color_constancy`) | Shades-of-Gray Minkowski norm `p = 6` with adaptive blending `α = 0.50`, ignoring black border pixels and saturated specular highlights. | Neutralizes warm/cool LED color temperature shifts across dermatoscopes while preserving true pigment chroma. | `RGB (W' × H') → Balanced RGB` |
| **04 · Global + Guided ROI TTA (`d4_4_roi8020`)** | CPU Preproc (`build_tta_views`, `detect_lesion_roi_box`) | Generates **6 deterministic aspect-preserving Lanczos views** (`448 × 448`):<br>• **4 Global D4 views** (`0°, 90°, 180°, 270°`, weight `0.20` each = `80%`)<br>• **2 Guided Lesion ROI zooms** (automatic chroma/luminance lesion detector with `1.80×` perilesional margin + horizontal flip, weight `0.10` each = `20%`). | D4 rotations eliminate orientation variance; the `20%` guided ROI second opinion magnifies small off-center lesions without losing global context. | `1 PIL → 6 PIL (448 × 448)` |
| **05 · Tensor Normalization** | CPU Preproc (`pil_to_medsiglip_tensor`) | Linear scaling `[0, 255] → [-1.0, +1.0]` in `float32`: `(x / 255 − 0.5) / 0.5`. | Canonical input contract shared across MedSigLIP-448, ConvNeXtV2-Base, and the physical chromophore branch. | `6 PIL → (6, 3, 448, 448) FP32` |
| **06 · Beer-Lambert & DoG Chromophores** | GPU `nn.Module` FP32 (`extract_physical_maps`) | Downsample to `224 × 224`, convert to optical density `OD_c = −log(c + 0.02)` (`c ∈ {R,G,B}`), compute 4 live physical maps:<br>1. **Melanin:** `0.65·OD_R + 0.35·OD_B`<br>2. **Hemoglobin / Erythema:** `OD_G − 0.88·OD_R`<br>3. **Blue-White Veil (scattering):** `OD_R − OD_B`<br>4. **Micro-Texture DoG 7×7:** `L_OD − AvgPool7×7(L_OD)`<br>Per-image z-score clamped to `[-4, +4]`, computed **strictly on `bright_tissue` pixels (`max RGB > 0.14`)**. | Decouples melanin absorption, vascularity (crucial for pink amelanotic melanoma), blue-white veil scattering, and superficial micro-structures (milia-like cysts / comedo openings for `MEL vs BKL`) while ignoring any residual black corners. | `(6, 3, 448, 448) → (6, 4, 224, 224) FP32` |
| **07 · Chromophore Mini-CNN + Gate** | GPU `nn.Module` FP32 (`PhysicalChromophoreBranch`) | `3×3` Conv stem + 3 Depthwise-Separable residual blocks (`32 → 64 → 128 → 256`, GroupNorm + GELU) → `GatedSpatialAttentionPool` → scaled by learned scalar `self.gate` (`≈ 0.22–0.24` in frozen weights). | Extracts a compact 256-d biophysical feature embedding without perturbing pretrained RGB representations at initialization. | `(6, 4, 224, 224) → (6, 256) FP32` |
| **08 · Parallel Dual Backbones + Dual Pooling** | GPU `nn.Module` (`ANDRYV5Model` & `ANDRYV5ConvNeXtModel`) | Both independent experts process the exact same 6 views:<br>• **Expert A (`gemi_v5_lora.pt`):** `google/medsiglip-448` ViT (`32×32` tokens), LoRA `r=8` across frozen prefix + last 6 blocks unfrozen → `MAP (1152) || GatedSpatialAttention (1152) || Chromophore (256) = 2,560-d`.<br>• **Expert B (`gemi_v5_convnext.pt`):** `facebook/convnextv2-base-22k-384` @448 (`14×14` continuous feature map, all 4 stages unfrozen) → `GlobalAvg+LN (1024) || GatedSpatialAttention (1024) || Chromophore (256) = 2,304-d`. | Combines global ViT self-attention with continuous CNN inductive bias (zero patch borders) and exposes inspectable spatial attention maps for visual auditing. | `(6, 3, 448, 448) → (6, 2560)` ViT & `(6, 2304)` CNN |
| **09 · Strict FP32 Dual Heads + TTA Mean** | GPU strict FP32 (`V5SafetyHead`) | Evaluated outside AMP autocast in strict FP32: binary suspicious head (`LayerNorm → Linear(1)`) + 8-class auxiliary head (`LayerNorm → Linear(8)`). Weighted mean of logits across the 6 views (`0.20×4 + 0.10×2`). | Eliminates FP16 numerical drift near high-sensitivity operating thresholds and stabilizes predictions on asymmetric lesions. | `6 views → z_bin (1) + z_aux (8)` per expert |
| **10 · Binary/Aux + Logit Ensemble Fusion** | Post-Proc FP32 (`combine_expert_logits`) | Per expert: `z_fus = 0.50·z_bin + 0.50·logit(Σ_{c ∈ danger} p_c)`.<br>Cross-architecture ensemble (frozen pre-lockbox): `z_ens = 0.50·z_LoRA + 0.50·z_ConvNeXt` (same 50/50 logit average for 8-class logits). | Merges binary triage ranking with fine-grained 8-class structure and cancels non-shared ViT/CNN errors (`P(ΔROC > 0) = 1.000`). | `2 experts → z_ens, p_suspicious, 8 class probs` |
| **11 · Calibration & Disagreement Signal** | Safety Policy (`inference.py`) | Optional monotonic Platt calibration `p_cal = σ(a·z_ens + b)` (rank-preserving, `ECE ≈ 0.007–0.013`) + uncertainty diagnostics: margin `|z_ens − z_thr|` and inter-architecture disagreement `|z_LoRA − z_ConvNeXt|`. | Produces well-calibrated probabilities and flags borderline or architecturally ambiguous lesions for deferral/human review in research workflows. | `z_ens → p_cal, top_class, |Δz|` |

### Modules Strictly Disabled at Inference (Training-Only)

- **No synthetic augmentations:** No `RandomResizedCrop`, no illuminant/gamma/contrast jitter, no synthetic rulers (`artifact_ruler_p = 0.30`), no synthetic corner vignettes (`artifact_corner_vignette_p = 0.25`), no synthetic hairs (`artifact_hair_p = 0.0`). Inference is **100% deterministic**.
- **No metadata or loss terms:** Sub-Domain CCLA, Histopathology-Weighted MEL Ranking (`3×` on biopsied negatives), and Border Attention Penalty (`0.05`) act solely during gradient updates.
- **No artificial circle masking:** `enable_canonical_circle_mask = False` preserves all full-frame rectangular images untouched.

---

## 4. Real Visual Simulation & Multi-Center Forensic Audit

### 4.1 End-to-End 11-Step Walkthrough (`ISIC_0055701` — Barcelona `BCN`, Ground Truth = `MEL`)

Every image crop, physical Beer-Lambert/DoG map, attention heatmap, and probability below was computed directly from the frozen codebase (no mock illustrations):

![GEMI V5 11-Step Visual Walkthrough](assets/gemi_v5_pipeline_walkthrough.png)

### 4.2 Comparative 4-Case Forensic Matrix Across 3 Hospitals (`BCN · MSK · VIDIR`)

The figure below demonstrates how the frozen pipeline adapts across four distinct clinical acquisition regimes:
- **Case A (`BCN · ISIC_0068717`):** Small circular dermatoscope field — Step 02 automatically trims dead black margin from `66.3% → 23.9%` (`+126%` usable lesion pixels).
- **Case B (`MSK · ISIC_0012887`):** Micro-melanoma with black millimeter ruler — Full rectangular frame preserved (`0%` corner clipping); real ConvNeXtV2 spatial attention completely ignores the ruler and locks onto the micro-lesion, while high expert disagreement `|z_LoRA − z_ConvNeXt| = 1.71` flags the borderline case.
- **Case C (`VIDIR · ISIC_0033603`):** Full-frame pink amelanotic melanoma — Low melanin signal, but the live **Hemoglobin** map cleanly isolates the atypical vascular plexus and the **7×7 DoG** layer extracts micro-texture.
- **Case D (`BCN · ISIC_0055701`):** Pigmented melanoma with clear 4-chromophore separation and tight ViT/CNN agreement (`|Δz| = 0.22`).

![GEMI V5 4-Case Multi-Center Forensic Matrix](assets/gemi_v5_forensic_matrix.png)

---

## 5. Anti-Shortcut Training Methodology

Both experts were trained on ISIC 2019 (`25,331` images; `PAD-UFES-20 = 0`; `ISIC 2018 Val = 0`) using four synergistic anti-shortcut mechanisms:

1. **Sub-Domain Center-Conditional Logit Adjustment (Sub-Domain CCLA):** Splits each clinical center into histopathology (`*_HISTO`) vs. non-histopathology (`*_OTHER`) during training loss computation (clamped `±1.15`). This prevents the `0%`-malignancy `VIDIR` serial-imaging subset from distorting logits of `VIDIR` biopsied lesions.
2. **Histopathology-Weighted Pairwise MEL Ranking (`3×` Ratio) & `MEL vs BKL` Upweighting (`1.75×`):** Within-center pairwise ranking weights biopsied negatives `1.50` vs. serial-imaging negatives `0.50` (`3:1`), forcing gradient capacity onto hard biopsied mimics (`MEL vs biopsied NV/BKL`).
3. **Spatial Border Attention Penalty (`weight = 0.05`):** Directly penalizes spatial attention mass placed on the outer perimeter ring of the feature grid, breaking corner/frame attention sinks.
4. **Training-Only Dermoscopic Artifact Immunization:** Randomly injects synthetic black millimeter rulers (`p = 0.30`), dark corner vignettes (`p = 0.25`), and mild physical LED illuminant jitter (`p = 0.55`, hue strictly locked) during training so neither backbone can use rulers or vignettes as shortcuts.

### Frozen Training Hyperparameters (`V5.7b` Recipe)

| Parameter | Expert A (`gemi_v5_lora.pt`) | Expert B (`gemi_v5_convnext.pt`) |
|---|---|---|
| Base Model (Pinned Revision) | `google/medsiglip-448` (`9cea28a1...`) | `facebook/convnextv2-base-22k-384` (`53ec0af6...`) |
| Trainable Vision Parameters | LoRA `r=8` (prefix) + last 6 ViT blocks + MAP pooler | All 4 ConvNeXtV2 stages (`drop_path = 0.15`) |
| Physical Chromophore Branch | Enabled (`4 → 256-d`, `224×224`, FP32, learned gate) | Enabled (`4 → 256-d`, `224×224`, FP32, learned gate) |
| Top Vision LR / LLRD / Weight Decay | `1e-4` (LoRA) / LLRD tail | `6e-5` / LLRD `0.72` / WD `0.06` |
| Head Dropout | `0.25` | `0.25` |
| Final Source Freeze Epochs (`n = 25,331`) | **4** fixed epochs | **3** fixed epochs |
| Final Checkpoint Size / Format | `417.4 MB` (`.pt`, trainable state + full config) | `338.9 MB` (`.pt`, trainable state + full config) |

---

## 6. Verification & Zero-Leakage Benchmark Results

### 6.1 Internal Generalization: Unseen Hospital (`LOCO VIDIR`) & Untouched Lockbox (`Fold 5`)

| Validation Regime | `n` | ROC-AUC | MEL AUC | MEL vs BKL | Spec@98% (Simul.) | Histo MEL AUC | Cal-NLL ↓ | ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ablation `Fold 4` (Dev selection) | 5,066 | 0.9428 | 0.9200 | 0.8680 | 50.59% | 0.8902 | 0.2903 | 0.0112 |
| **LOCO `VIDIR`** (Unseen Vienna hospital) | 10,015 | **0.9169** | **0.8899** | — | — | **0.8299** | **0.2690** | **0.0072** |
| **Untouched Lockbox `Fold 5`** (5/5 Gates PASS) | 5,066 | **0.9498** | **0.9292** | **0.8862** | **50.67%** | **0.9044** (`n=3,400`) | **0.2743** | **0.0133** |

On Lockbox `Fold 5`, paired lesion-grouped bootstrap confirms strict superiority of the cross-architecture ensemble over both single models:
- vs. `GEMI V5 LoRA`: `ΔROC-AUC = +0.0062` (`95% CI [+0.0026, +0.0099]`, `P > 0 = 1.000`), `ΔMEL = +0.0087` (`P > 0 = 1.000`), `ΔNLL = −0.0158`.
- vs. `GEMI V5 ConvNeXtV2`: `ΔROC-AUC = +0.0050` (`95% CI [+0.0020, +0.0081]`, `P > 0 = 1.000`), `ΔMEL = +0.0043` (`P > 0 = 0.980`), `ΔNLL = −0.0142`.

### 6.2 External Zero-Leakage Dermoscopy SOTA Benchmark Arena (`n = 5,729` Clean)

To eliminate dataset leakage across *both* supervised and foundation VLM baselines, our automated leakage auditor (`src/v5/benchmark_arena.py`) intersects every candidate dataset against both ISIC 2019 (`25,331` IDs) and `DermFM-Zero`'s official ISIC pretraining ID list (`38,404` IDs):

| External Cohort | Original `n` | Overlap Dropped | Clean Evaluated `n` | Notes |
|---|---:|---:|---:|---|
| **`MILK10k_Derm`** (July 2025) | 5,137 | 0 | **5,137** | 8 classes, 95.7% histopathology-confirmed, post-dates ISIC 2019 & VLM pretraining |
| **`ISIC 2018 Test`** (Task 3) | 1,512 | 1,120 | **392** | 7 classes (`0` ISIC 2019 overlap; 1,120 DermFM-Zero ISIC pretrain overlaps dropped) |
| **`PH2`** (Hospital Pedro Hispano) | 200 | 0 | **200** | 2 classes (`40 MEL`, `160 NV`), independent Portuguese center |
| *`ISIC 2018 Val Legacy`* *(excluded from Arena Avg)* | 193 | 155 | **38** | Historical continuity panel only |

![GEMI V5 Zero-Leakage SOTA Scorecard](assets/gemi_v5_sota_scorecard.png)

#### Complete 9-Model Leaderboard (All scores in `%`, except `Cal-NLL ↓`; Arena Avg = sample-weighted across `n = 5,729`)

| Rank | Model | Type | Arena Index ↑ | Mean AUC (w) ↑ | Mean MEL (w) ↑ | Mean Sp@98 (w) ↑ | Mean Cal-NLL (w) ↓ | MILK10k AUC | MILK10k MEL | ISIC18-T AUC | ISIC18-T MEL | PH2 MEL |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **GEMI V5 (Ensemble)** | Supervised Derm | **74.23** | **90.37** | **84.21** | 21.96 | **0.3235** | 90.15 | **83.41** | 94.30 | 92.58 | 88.37 |
| 2 | GEMI V5 ConvNeXtV2 | Supervised Derm | 74.15 | **90.50** | 83.72 | **22.29** | **0.3224** | **90.40** | 83.00 | 92.85 | 90.61 | 88.70 |
| 3 | GEMI V5 MedSigLIP-LoRA | Supervised Derm | 72.70 | 87.69 | 82.94 | 22.23 | 0.3632 | 87.22 | 82.02 | **94.43** | **93.18** | 86.70 |
| 4 | ANDRY V3B Final (Legacy) | Supervised Derm | 71.49 | 85.32 | 83.65 | 19.52 | 0.3978 | 84.54 | 82.81 | 92.32 | 90.56 | 91.78 |
| 5 | DermFM-Zero (2026 SOTA) | Zero-Shot Derm VLM | 67.59 | 86.35 | 74.63 | 15.98 | 0.3854 | 85.79 | 72.95 | 89.90 | 86.76 | 93.95 |
| 6 | DermLIP-PanDerm (ICCV'25) | Zero-Shot Derm VLM | 67.06 | 87.35 | 71.85 | 16.88 | 0.3734 | 87.05 | 70.01 | 87.23 | 84.00 | **95.44** |
| 7 | MONET (Nat. Med. '24) | Zero-Shot Derm VLM | 59.37 | 74.98 | 69.36 | 8.15 | 0.4980 | 74.16 | 67.83 | 78.20 | 78.89 | 89.89 |
| 8 | BiomedCLIP (Microsoft) | Zero-Shot Med VLM | 54.49 | 68.41 | 64.56 | 6.53 | 0.5405 | 67.92 | 63.82 | 77.26 | 74.74 | 63.64 |
| 9 | MedSigLIP-448 (Original) | Zero-Shot Med VLM | 46.31 | 63.63 | 50.93 | 2.45 | 0.5575 | 64.71 | 51.06 | 45.62 | 38.94 | 71.20 |

### 6.3 Honest Comparison Framing & Known Limitations

1. **Supervised Dermoscopy vs. Zero-Shot VLMs:** `DermFM-Zero`, `DermLIP-PanDerm`, `MONET`, `BiomedCLIP`, and base `MedSigLIP-448` are evaluated in zero-shot prompt mode without task-specific fine-tuning on the 8-class ISIC taxonomy, whereas `GEMI V5` and `ANDRY V3B` are explicitly supervised for this 8-class dermoscopy task. Conversely, foundation VLMs benefit from millions of pretraining dermatology images across broader visual distributions—which explains their strong relative performance on small external optics like `PH2`.
2. **PH2 `IMD211` Outlier Analysis:** On `PH2` (`40` melanomas, `160` nevi), `98%` sensitivity allows zero missed melanomas (`39.2 → 40/40`), meaning a **single** low-scoring melanoma dictates the entire `Spec@98%` metric. In `GEMI V5`, one outlier melanoma (`IMD211`, heavily non-typical Portuguese optical capture) pulls `PH2 Spec@98%` down to `2.5%` despite `88.4%` MEL AUC. This illustrates why high-sensitivity operating thresholds cannot be transferred blindly across unseen dermatoscopes without site-specific calibration and human-in-the-loop deferral.
3. **Scope Restrictions:**
   - **Dermoscopy only:** GEMI V5 must NOT be applied to ordinary smartphone photographs, clinical macro photos without dermoscopic contact/polarization, mucosal/ocular lesions, or non-human skin.
   - **Closed-set 8-class taxonomy:** Rare cutaneous malignancies outside `{MEL, BCC, AKIEC, SCC}` (e.g., Merkel cell carcinoma, amelanotic rare adnexal tumors, cutaneous lymphoma) are out-of-distribution.
   - **Demographics & Skin Phototypes:** Public ISIC 2019 training data predominantly represents lighter Fitzpatrick phototypes (I–III); performance on darker skin phototypes (IV–VI) is not established.
   - **No Clinical Device Claim:** Commercial clinical tools (e.g., CE MDR / FDA cleared medical devices) undergo prospective multi-center clinical trials, QMS auditing, and regulatory review. GEMI V5 has none of these and is released strictly for open scientific research.

---

## 7. Cryptographic Provenance & Reproducibility

| Component | Exact Identifier / Digest |
|---|---|
| Release Manifest | `GEMI_V5_SOURCE_FINAL_V1` (`ANDRY_V57b_SOURCE_FINAL_V1`, `2026-12-22T09:16:10Z`) |
| `weights/gemi_v5_lora.pt` SHA-256 | `520d4bec1de414b26a77fe70f7b174e71837cbeb32ba9b11d138afff15f6706b` |
| `weights/gemi_v5_convnext.pt` SHA-256 | `48d8394585bc01a606853c149377fe738f6b7be11a396d6e0f78c725dc9d1890` |
| `google/medsiglip-448` Pin | `9cea28a1a1195f665105faa6e8544c112fd960a4` |
| `facebook/convnextv2-base-22k-384` Pin | `53ec0af6e1bd11bf7eba3e9131d29b69625accf3` |
| Raw ISIC 2019 ZIP SHA-256 | `de46e88b1919c525c78baadf183edf1506b39180748f71c7d68b657abe63d7e3` |
| Reproducible Training Notebook | `notebooks/ANDRY_V57b_Lockbox_and_Freeze_Colab_Pro.ipynb` |
| Reproducible Benchmark Notebook | `notebooks/ANDRY_V5_Benchmark_Arena_Colab.ipynb` |
