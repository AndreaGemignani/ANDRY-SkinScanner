# GEMI V5 — Official Frozen Model Release

> **Research only. Not clinically validated. Not a medical device. Not approved for diagnosis or treatment.**

## 1. Flagship Release: `GEMI V5` (`V5.7b` Cross-Architecture Ensemble)

Canonical frozen weights and full provenance are published on Hugging Face Hub:

- **Repository:** https://huggingface.co/AndreaGemignani/GEMI-V5-SkinScanner
- **Release Tag:** `GEMI_V5_SOURCE_FINAL_V1` (internal build `ANDRY_V57b_SOURCE_FINAL_V1`, frozen `2026-12-22T09:16:10Z`)
- **Frozen Inference Protocol:** `d4_4_roi8020` 6-view deterministic TTA, `logit`-space 50/50 cross-architecture ensemble fusion, zero metadata at inference.

| File in HF Repo | Expert Architecture | Epochs (`n = 25,331`) | Canonical SHA-256 |
|---|---|---:|---|
| `weights/gemi_v5_lora.pt` | `google/medsiglip-448` (`9cea28a1...`) LoRA `r=8` + last 6 blocks + 4-ch Chromophore CNN | 4 | `520d4bec1de414b26a77fe70f7b174e71837cbeb32ba9b11d138afff15f6706b` |
| `weights/gemi_v5_convnext.pt` | `facebook/convnextv2-base-22k-384` (`53ec0af6...`) @448 + 4-ch Chromophore CNN | 3 | `48d8394585bc01a606853c149377fe738f6b7be11a396d6e0f78c725dc9d1890` |

Both checkpoints are cryptographically verified (`SHA-256`) prior to upload and against remote Hugging Face LFS metadata post-upload.

### Terms & Gated Access

`weights/gemi_v5_lora.pt` is a research derivative of `google/medsiglip-448` and remains subject to Google's **Health AI Developer Foundations (HAI-DEF) Terms of Use** (https://developers.google.com/health-ai-developer-foundations/terms). Public distribution uses gated access (`gated: auto`) consistent with HAI-DEF requirements. `weights/gemi_v5_convnext.pt` is derived from `facebook/convnextv2-base-22k-384` (Apache 2.0).

---

## 2. Legacy Release: `ANDRY V3B` (Archived Baseline)

The previous-generation single-backbone ViT checkpoint remains archived on Hugging Face Hub for historical reproducibility and benchmarking:

- **Repository:** https://huggingface.co/AndreaGemignani/ANDRY-V3B-SkinScanner
- **Checkpoint:** `V3B_SOURCE_FINAL_V1.pt`
- **SHA-256:** `755f4ee6a6ac7f3947ab5ee83cd5d641dfec363dc578719a98edeac44e02e667`

See [`README.md`](README.md), [`docs/GEMI_V5_Technical_Report.md`](docs/GEMI_V5_Technical_Report.md), [`NOTICE`](NOTICE), and [`SECURITY.md`](SECURITY.md) for complete documentation, benchmark provenance, and safety boundaries.
