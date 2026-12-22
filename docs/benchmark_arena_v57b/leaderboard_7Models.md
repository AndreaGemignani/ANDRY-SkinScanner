# GEMI V5 — Zero-Leakage Dermoscopy SOTA Leaderboard

> **Research only. Not clinically validated. Not a medical device.**  
> **Domain**: 100% Dermoscopy (zero smartphone / zero PAD-UFES-20).  
> **Leakage Policy**: Every dataset programmatically verified for `0%` overlap against ISIC2019 training (`25,331`) and public SOTA ISIC lists.

## 1. Main SOTA Leaderboard (All Scores in %, except Cal-NLL ↓)

| Rank | Model | Type | Arena Avg ↑ | Avg AUC ↑ | Avg MEL ↑ | Avg Sp@98% ↑ | Avg Cal-NLL ↓ | ISIC2018_Test AUC | ISIC2018_Test MEL | ISIC2018_Test Sp98 | MILK10k_Derm AUC | MILK10k_Derm MEL | MILK10k_Derm Sp98 | PH2 AUC | PH2 MEL | PH2 Sp98 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 🥇 1 | **GEMI V5** | Supervised Dermoscopy | **74.23** | 90.37 | 84.21 | 21.96 | 0.3235 | 94.30 | 92.58 | 26.28 | 90.15 | 83.41 | 22.39 | 88.37 | 88.37 | 2.50 |
| 🥈 2 | GEMI V5 ConvNeXtV2 | Supervised Dermoscopy | **74.15** | 90.50 | 83.72 | 22.29 | 0.3224 | 92.85 | 90.61 | 24.45 | 90.40 | 83.00 | 22.89 | 88.70 | 88.70 | 2.50 |
| 🥉 3 | GEMI V5 MedSigLIP-LoRA | Supervised Dermoscopy | **72.70** | 87.69 | 82.94 | 22.23 | 0.3632 | 94.43 | 93.18 | 24.82 | 87.22 | 82.02 | 22.82 | 86.70 | 86.70 | 1.88 |
| 4 | ANDRY V3B Final (Legacy) | Supervised Dermoscopy | **71.49** | 85.32 | 83.65 | 19.52 | 0.3978 | 92.32 | 90.56 | 63.14 | 84.54 | 82.81 | 15.98 | 91.78 | 91.78 | 25.00 |
| 5 | DermFM-Zero (2026 SOTA) | Zero-Shot Derm VLM | **67.59** | 86.35 | 74.63 | 15.98 | 0.3854 | 89.90 | 86.76 | 5.47 | 85.79 | 72.95 | 16.63 | 93.95 | 93.95 | 20.00 |
| 6 | DermLIP-PanDerm (ICCV'25) | Zero-Shot Derm VLM | **67.06** | 87.35 | 71.85 | 16.88 | 0.3734 | 87.23 | 84.00 | 25.55 | 87.05 | 70.01 | 14.40 | 95.44 | 95.44 | 63.75 |
| 7 | MONET (Nat. Med. '24) | Zero-Shot Derm VLM | **59.37** | 74.98 | 69.36 | 8.15 | 0.4980 | 78.20 | 78.89 | 14.60 | 74.16 | 67.83 | 5.98 | 89.89 | 89.89 | 51.25 |
| 8 | BiomedCLIP (Microsoft) | Zero-Shot Med VLM | **54.49** | 68.41 | 64.56 | 6.53 | 0.5405 | 77.26 | 74.74 | 10.58 | 67.92 | 63.82 | 6.48 | 63.64 | 63.64 | 0.00 |
| 9 | MedSigLIP-448 (Original) | Zero-Shot Med VLM | **46.31** | 63.63 | 50.93 | 2.45 | 0.5575 | 45.62 | 38.94 | 3.65 | 64.71 | 51.06 | 2.38 | 71.20 | 71.20 | 1.88 |

## 2. Historical Continuity Panel — ISIC2018 Task 3 Validation (`n=193`, excluded from Arena Avg)

| Model | ROC-AUC (%) | Avg Precision (%) | MEL AUC (%) | Bal-Acc (%) | Macro-F1 (%) | Cal-NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|
| GEMI V5 | 99.11 | 98.74 | 98.75 | 96.41 | 96.41 | 0.1018 |
| GEMI V5 ConvNeXtV2 | 100.00 | 100.00 | 100.00 | 98.91 | 98.25 | 0.0010 |
| GEMI V5 MedSigLIP-LoRA | 97.92 | 97.35 | 97.08 | 96.41 | 96.41 | 0.1760 |
| ANDRY V3B Final (Legacy) | 97.62 | 95.99 | 96.67 | 72.83 | 68.81 | 0.2009 |
| DermFM-Zero (2026 SOTA) | 97.02 | 96.34 | 95.83 | 69.24 | 65.91 | 0.1813 |
| DermLIP-PanDerm (ICCV'25) | 90.77 | 86.60 | 87.08 | 63.80 | 57.33 | 0.3493 |
| MONET (Nat. Med. '24) | 91.96 | 87.10 | 90.00 | 87.83 | 80.67 | 0.3481 |
| BiomedCLIP (Microsoft) | 81.25 | 75.91 | 73.75 | 49.24 | 43.41 | 0.4934 |
| MedSigLIP-448 (Original) | 41.07 | 46.92 | 30.83 | 27.17 | 5.39 | 0.6584 |

## 3. Zero-Leakage Dataset Provenance Audit

| Dataset | Original N | Overlap Detected | Evaluated Clean N | Zero-Leakage Verified |
|---|---:|---:|---:|:---:|
| `ISIC2018_Test` | 1512 | 1120 | **392** | ✅ PASS |
| `MILK10k_Derm` | 5137 | 0 | **5137** | ✅ PASS |
| `PH2` | 200 | 0 | **200** | ✅ PASS |
| `ISIC2018_Val_Legacy` | 193 | 155 | **38** | ✅ PASS |
