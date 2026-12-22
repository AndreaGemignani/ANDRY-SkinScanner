# GEMI V5 — Physics-Guided Cross-Architecture Dermoscopy Ensemble

[![Scope: Research Only](https://img.shields.io/badge/Scope-Research%20Only-crimson)](#disclaimer)
[![Domain: Dermoscopy](https://img.shields.io/badge/Domain-100%25%20Dermoscopy-1e64c8)](#zero-leakage-sota-benchmark-arena)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-GEMI--V5--SkinScanner-ffae00)](https://huggingface.co/AndreaGemignani/GEMI-V5-SkinScanner)
[![Backbones: MedSigLIP--448 + ConvNeXtV2](https://img.shields.io/badge/Ensemble-MedSigLIP--448%20LoRA%20%2B%20ConvNeXtV2-2ea44f)](#architecture--11-step-frozen-inference-pipeline)

> **Research only. Not clinically validated. Not a medical device. Not approved for diagnosis, screening, or treatment.**

**GEMI V5** (internally frozen build `V5.7b`, successor to `ANDRY V3B`) is a frozen, deterministic, cross-architecture dermoscopic skin-lesion triage ensemble combining a Vision Transformer (**MedSigLIP-448 LoRA**) and a continuous Convolutional Network (**ConvNeXtV2-Base @448**), both augmented with an internal GPU **4-channel Beer-Lambert & DoG physical chromophore branch** (`Melanin`, `Hemoglobin/Erythema`, `Blue-White Veil`, and `7×7 Micro-Texture DoG`).

Trained exclusively on **ISIC 2019 dermoscopy (`n = 25,331`)** with zero smartphone images (`PAD-UFES-20 = 0`) and zero hospital metadata at inference time, **GEMI V5** ranks **#1 overall (`74.2` Dermoscopy Arena Index)** on a strictly zero-leakage dermoscopy benchmark (`n = 5,729` clean images across `MILK10k_Derm`, `ISIC 2018 Test`, and `PH2`), outperforming public dermatology foundation VLMs (**DermFM-Zero**, **DermLIP-PanDerm**, **MONET**), medical VLMs (**BiomedCLIP**, **MedSigLIP-448**), and legacy **ANDRY V3B**.

---

## Zero-Leakage SOTA Benchmark Arena

Every benchmark cohort below was programmatically audited for **`0%` overlap** against ISIC 2019 training (`25,331` images) and `DermFM-Zero`'s published ISIC pretraining ID list (`38,404` IDs). All 7 models were evaluated on the exact same clean image IDs under unified dermoscopy-only metrics.

<p align="center">
  <img src="docs/assets/gemi_v5_sota_scorecard.png" alt="GEMI V5 Zero-Leakage Dermoscopy SOTA Scorecard" width="100%" />
</p>

- **#1 on 14 of 18 scorecard rows** and **#1 on all 4 sample-weighted Arena Summary metrics** (`n = 5,729`, 1 lesion = 1 vote):
  - **Dermoscopy Arena Index**: **`74.2`** vs `ANDRY V3B` (`71.5`), `DermFM-Zero` (`67.6`), `DermLIP-PanDerm` (`67.1`), `MONET` (`59.4`), `BiomedCLIP` (`54.5`), `MedSigLIP-448` (`46.3`).
  - **Mean ROC-AUC (weighted)**: **`90.4%`** (unweighted `90.9%`, #1).
  - **Mean MEL AUC (weighted)**: **`84.2%`** (`+9.6 pts` vs `DermFM-Zero`, `+12.4 pts` vs `DermLIP-PanDerm`).
  - **Mean Calibrated NLL ↓ (weighted)**: **`0.3235`** (#1, unweighted `0.2793`, #1).
- **MILK10k_Derm (July 2025, `n = 5,137`, 95.7% histopathology, 8 classes, `0` overlap)** — **5/5 Clean Sweep**:
  - `ROC-AUC 90.1%`, `MEL AUC 83.4%` (`+10.5 pts` vs `DermFM-Zero`), `MEL vs BKL 76.6%` (`+20.5 pts` vs `DermFM-Zero`), `Spec@98% (simul) 22.4%` (`Spec@98% global 49.8%`), `Balanced Acc 65.7%`.
- **ISIC 2018 Test (clean `n = 392` after dropping 1,120 DermFM-Zero pretrain overlaps)**:
  - `ROC-AUC 94.3%` (#1), `MEL AUC 92.6%` (#1), `MEL vs BKL 85.8%` (#1).
- **Known failure mode reported transparently**: On small Portuguese **`PH2` (`n = 200`, 40 MEL / 160 NV)**, `GEMI V5` achieves `88.4%` MEL AUC (`2.5%` Spec@98% driven by a single outlier melanoma `IMD211`), trailing `DermLIP-PanDerm` (`95.4%`) and `DermFM-Zero` (`94.0%`). Full analysis in [`docs/GEMI_V5_Technical_Report.md`](docs/GEMI_V5_Technical_Report.md) and [`docs/benchmark/leaderboard_7Models.md`](docs/benchmark/leaderboard_7Models.md).

---

## Architecture & 11-Step Frozen Inference Pipeline

At inference time, **GEMI V5** receives **only raw RGB pixels** (zero patient/hospital/device metadata, zero synthetic augmentations, zero artificial circular masking on rectangular frames). Every input image passes through an immutable **11-step deterministic pipeline**:

1. **RGB Decoding & Guards** — Opens 8-bit RGB image with zero metadata.
2. **Tight Optical FOV Crop** — Trims real black circular dermatoscope diaphragms (`allow_deep_diaphragm_crop=True`, triggers only if all 4 outer sides are black; leaves full rectangular images 100% intact).
3. **Shades-of-Gray Color Constancy** — Minkowski `p = 6`, adaptive blending `α = 0.50`, excluding black borders and specular glare.
4. **Deterministic 6-View TTA (`d4_4_roi8020`)** — 4 global `D4` rotations (`0°/90°/180°/270°`, `0.20` each = `80%`) + 2 guided lesion ROI zoom views (`orig + hflip`, `0.10` each = `20%`), Lanczos aspect-preserving resize to `448 × 448`.
5. **Canonical Tensor Normalization** — Linear scaling `[0, 255] → [-1.0, +1.0]` (`float32`).
6. **Live GPU Beer-Lambert & DoG Chromophore Extraction (FP32)** — Computes 4 physical optical-density maps inside `nn.Module` (`224 × 224`): **Melanin** (`0.65·OD_R + 0.35·OD_B`), **Hemoglobin/Erythema** (`OD_G − 0.88·OD_R`), **Blue-White Veil** (`OD_R − OD_B`), and **Micro-Texture DoG 7×7** (`L_OD − AvgPool7×7(L_OD)`), z-scored strictly on `bright_tissue` pixels (`max RGB > 0.14`).
7. **Chromophore Mini-CNN + Learned Gate** — Depthwise-separable residual CNN (`32 → 64 → 128 → 256`) + gated spatial pooling scaled by a learned gate (`≈ 0.22–0.24`).
8. **Parallel Cross-Architecture Backbones** — Identical 6 views encoded independently by:
   - **Expert A (`gemi_v5_lora.pt`)**: `google/medsiglip-448` ViT (`32 × 32` patch tokens, LoRA `r = 8` + last 6 blocks + MAP pooler + Gated Spatial Attention + Chromophore = `2,560-d`).
   - **Expert B (`gemi_v5_convnext.pt`)**: `facebook/convnextv2-base-22k-384` continuous CNN @448 (`14 × 14` tokens, zero ViT patch seams + GlobalAvg + Gated Spatial Attention + Chromophore = `2,304-d`).
9. **Strict FP32 Dual Heads & TTA Aggregation** — Binary suspicious head + 8-class auxiliary head evaluated outside AMP autocast; weighted logit mean across all 6 views.
10. **Binary/Auxiliary + Cross-Architecture Logit Fusion** — Per expert `z_fus = 0.50·z_bin + 0.50·logit(Σ p_danger)` (`danger = {MEL, BCC, AKIEC, SCC}`), then frozen 50/50 logit-space ensemble `z_ens = 0.50·z_LoRA + 0.50·z_ConvNeXt`.
11. **Calibration & Uncertainty Signal** — Monotonic Platt probability mapping + cross-architecture disagreement diagnostic `|z_LoRA − z_ConvNeXt|`.

### Visual Pipeline Walkthrough (Real Case `ISIC_0055701` — Melanoma)

All intermediate optical crops, 6 TTA views, 4 Beer-Lambert/DoG physical maps, and the spatial attention heatmap below are computed live from the frozen GEMI V5 codebase:

<p align="center">
  <img src="docs/assets/gemi_v5_pipeline_walkthrough.png" alt="GEMI V5 End-to-End 11-Step Visual Pipeline Walkthrough" width="96%" />
</p>

### Multi-Center Forensic Behavior (`BCN · MSK · VIDIR`)

Across 4 real melanomas from 3 hospitals (small circular diaphragm, micro-melanoma with black ruler, full-frame pink amelanotic melanoma, and high-confidence pigmented melanoma), GEMI V5 adapts its optical FOV crop automatically, uses Hemoglobin/DoG when Melanin is absent, and ignores black rulers in its real attention map:

<p align="center">
  <img src="docs/assets/gemi_v5_forensic_matrix.png" alt="GEMI V5 4-Case Multi-Center Forensic Matrix" width="96%" />
</p>

Full technical whitepaper: **[`docs/GEMI_V5_Technical_Report.md`](docs/GEMI_V5_Technical_Report.md)** · Detailed 4-page visual simulation PDF: **[`docs/ANDRY_V57b_Pipeline_Inferenza_e_Simulazione_Visiva.pdf`](docs/ANDRY_V57b_Pipeline_Inferenza_e_Simulazione_Visiva.pdf)**.

---

## Untouched Lockbox Verification (`ISIC 2019 Fold 5`, `n = 5,066`)

Before fitting the final frozen checkpoints on all `25,331` ISIC 2019 images, the exact `GEMI V5` recipe passed **5/5 hard safety & anti-shortcut gates** on the untouched lesion-grouped `Fold 5` lockbox (`n = 5,066`, never used for hyperparameter, architecture, or epoch selection):

| Lockbox Metric (`Fold 5`, `n = 5,066`) | GEMI V5 (Ensemble) | Significance / Anti-Shortcut Audit |
|---|---:|---|
| **ROC-AUC (Suspicious)** | **0.9498** | `P(ΔROC > 0) = 1.000` vs both individual experts |
| **Average Precision** | **0.9250** | — |
| **MEL vs Lower-Risk AUC** | **0.9292** | `P(ΔMEL > 0) = 1.000` vs LoRA, `0.980` vs ConvNeXtV2 |
| **BCC / AKIEC / SCC AUC** | **0.9817 / 0.9373 / 0.9464** | All 4 dangerous classes `> 0.929` |
| **MEL vs BKL AUC** | **0.8862** | Dedicated `1.75×` pairwise ranking weight |
| **Spec @ 98% Sens (All 4 Danger Simul.)** | **50.67%** | Global Spec@98% `60.93%` · Spec@95% simul `68.16%` |
| **Histopathology-Only (`n = 3,400`)** | **AUC 0.9275 · MEL 0.9044** | `Spec@98% simul 36.00%` |
| **BCN / VIDIR Biopsied NV Score Ratio** | **0.900** | Ideal = `1.00` (proves hospital-border shortcut removed) |
| **Calibration (`Cal-NLL / Brier / ECE`)** | **0.2743 / 0.0838 / 0.0133** | Platt slope `1.047`, intercept `+0.017` |
| **Aux 8-Class (`Acc / Bal-Acc / Macro-F1`)** | **81.25% / 74.62% / 69.85%** | — |

---

## Model Evolution

| Generation | Architecture & Method | Key Verified Benchmark Milestone |
|---|---|---|
| `MedSigLIP-448` (Original) | Zero-shot prompts (no dermatology fine-tuning) | Arena Index `46.3` · MILK10k AUC `64.7%` |
| `ANDRY V3A` | Frozen MedSigLIP 1152-d embeddings + RBF-SVM/MLP | ISIC 2019 5-fold grouped OOF ROC-AUC `0.9166` |
| `ANDRY V3B` (Legacy) | Partial FT last 6 ViT blocks + dual heads ([HF Repo](https://huggingface.co/AndreaGemignani/ANDRY-V3B-SkinScanner)) | Arena Index `71.5` · MILK10k AUC `84.5%` |
| **`GEMI V5` (Flagship)** | **MedSigLIP-448 LoRA + ConvNeXtV2-Base @448 + 4-ch Beer-Lambert/DoG Physics + Sub-Domain CCLA + `d4_4_roi8020` TTA** | **Arena Index `74.2` (#1) · MILK10k AUC `90.1%` (#1) · Lockbox Fold 5 AUC `0.9498`** |

---

## Quickstart Inference (Research Only)

### 1. Install Dependencies

```bash
git clone https://github.com/AndreaGemignani/ANDRY-SkinScanner.git
cd ANDRY-SkinScanner
pip install -r requirements_v5.txt
```

### 2. CLI Inference (Auto-Downloads & Verifies SHA-256 from Hugging Face)

```bash
export HF_TOKEN=your_huggingface_token
python3 -m src.v5.inference --image path/to/dermoscopy_lesion.jpg
```

### 3. Python API

```python
from src.v5.inference import GEMIV5Ensemble

model = GEMIV5Ensemble.from_pretrained("AndreaGemignani/GEMI-V5-SkinScanner")
result = model.predict("path/to/dermoscopy_lesion.jpg")

print("Suspicious prob:", round(result["suspicious_probability"], 4))
print("Top 8-class:", result["top_class"])
print("Cross-architecture disagreement |Δz|:", round(result["uncertainty"]["expert_logit_disagreement"], 3))
```

---

## Frozen Checkpoint Provenance

Canonical frozen weights are hosted on Hugging Face Hub at [`AndreaGemignani/GEMI-V5-SkinScanner`](https://huggingface.co/AndreaGemignani/GEMI-V5-SkinScanner) (see [`MODEL_RELEASE.md`](MODEL_RELEASE.md)):

| Artifact | Backbone | Epochs (`n = 25,331`) | Size | Canonical SHA-256 |
|---|---|---:|---:|---|
| `weights/gemi_v5_lora.pt` | `google/medsiglip-448` (`9cea28a...`) + LoRA `r=8` + Chromophore CNN | 4 | 417.4 MB | `520d4bec1de414b26a77fe70f7b174e71837cbeb32ba9b11d138afff15f6706b` |
| `weights/gemi_v5_convnext.pt` | `facebook/convnextv2-base-22k-384` (`53ec0af...`) @448 + Chromophore CNN | 3 | 338.9 MB | `48d8394585bc01a606853c149377fe738f6b7be11a396d6e0f78c725dc9d1890` |

---

## Repository Structure

```text
├── README.md                                  # Project overview, SOTA scorecard, visual walkthrough & quickstart
├── MODEL_RELEASE.md                           # Frozen checkpoint digests (GEMI V5 + legacy ANDRY V3B)
├── NOTICE                                     # HAI-DEF & Apache-2.0 legal attributions
├── SECURITY.md                                # Credential hygiene policy
├── requirements_v5.txt                        # Core Python dependencies
├── docs/
│   ├── GEMI_V5_Technical_Report.md            # Complete explanatory technical report & error analysis
│   ├── ANDRY_V57b_Pipeline_Inferenza_e_Simulazione_Visiva.pdf  # 4-page visual pipeline simulation PDF
│   ├── assets/
│   │   ├── gemi_v5_sota_scorecard.png         # Official 7-model Zero-Leakage SOTA Scorecard
│   │   ├── gemi_v5_pipeline_walkthrough.png   # 11-step real-case visual filter walkthrough
│   │   └── gemi_v5_forensic_matrix.png        # 4-case multi-center visual filter & attention matrix
│   └── benchmark/
│       ├── GEMI_V5_SOTA_Scorecard_7Models.pdf # Vector PDF scorecard
│       ├── GEMI_V5_SOTA_Scorecard_7Models.html
│       └── leaderboard_7Models.md             # Full 9-model markdown leaderboard & leakage audit
├── notebooks/
│   ├── ANDRY_V57b_Lockbox_and_Freeze_Colab_Pro.ipynb  # Reproducible Lockbox Fold 5 + final source freeze
│   └── ANDRY_V5_Benchmark_Arena_Colab.ipynb           # Reproducible Zero-Leakage SOTA Benchmark Arena
├── splits/v5_clean_splits/                    # Deterministic lesion-grouped 5-fold splits + duplicate audit
├── src/v5/
│   ├── inference.py                           # Standalone GEMI V5 inference API & CLI (SHA-256 verified)
│   ├── model.py                               # MedSigLIP-LoRA, ConvNeXtV2, PhysicalChromophoreBranch, V5SafetyHead
│   ├── image_pipeline.py                      # Tight FOV crop, Shades-of-Gray, guided lesion ROI, d4_4_roi8020 TTA
│   ├── losses.py                              # Sub-domain CCLA, Histo-weighted MEL ranking, Border Attention Penalty
│   ├── metrics_and_calibration.py             # Safety metrics, simultaneous Spec@98%, Platt calibration
│   ├── verifier.py                            # 5-gate verifiable safety harness & visual audit contact sheets
│   ├── eval_ensemble.py                       # Cross-architecture logit/prob fusion & disagreement abstention
│   ├── train_v5.py                            # Reproducible training CLI & frozen presets (v57b_lora, v57b_convnext)
│   ├── benchmark_arena.py                     # Zero-leakage multi-model SOTA arena & scorecard renderer
│   ├── build_v5_splits.py                     # Group-disjoint split builder with pHash deduplication
│   ├── prepare_fast_dataset.py                # Deterministic offline image preprocessing cache builder
│   ├── config.py                              # Immutable base-model pins, taxonomy, and dataclass configs
│   └── test_v5_pipeline.py                    # End-to-end unit test suite
└── tools/
    └── publish_gemi_v5_hf.py                  # Reproducible Hugging Face Hub staging & LFS SHA-256 verifier
```

---

## Licensing & HAI-DEF Terms

- **MedSigLIP-448 derivative (`gemi_v5_lora.pt`)**: Derived from `google/medsiglip-448` and governed by the **Health AI Developer Foundations (HAI-DEF) Terms of Use**: https://developers.google.com/health-ai-developer-foundations/terms. Users of the weights must comply with those terms and the incorporated Prohibited Use Policy. See [`NOTICE`](NOTICE).
- **ConvNeXtV2-Base derivative (`gemi_v5_convnext.pt`)**: Derived from `facebook/convnextv2-base-22k-384` (Apache 2.0).

## Disclaimer

All reported metrics—including Lockbox Fold 5, unseen-hospital LOCO VIDIR, and the Zero-Leakage Dermoscopy SOTA Benchmark Arena—are **retrospective research results**. They do not establish clinical effectiveness, patient safety, regulatory clearance (CE MDR / FDA), or fitness for medical diagnosis or triage. No clinical operating threshold is frozen for deployment.
