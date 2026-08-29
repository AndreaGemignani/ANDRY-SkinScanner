# ANDRY / SkinScanner — project status as of 29 August 2026

This note supplements the longer technical dossier and records results obtained after the dossier status date.

## Canonical source model

`V3B_SOURCE_FINAL_V1`

SHA256: `755f4ee6a6ac7f3947ab5ee83cd5d641dfec363dc578719a98edeac44e02e667`

Final source fit:

- `FT_LAST6_AUX`
- MedSigLIP-448 foundation
- last 6 vision blocks trainable
- binary suspicious head + auxiliary 8-class head
- 4 fixed epochs
- 25,331 ISIC2019 source images
- PAD training / selection / calibration: 0
- ISIC2018 validation training: 0

## One-time ISIC2018 validation holdout

n=193, including 21 MEL, 15 BCC, 8 AKIEC and no SCC.

| Metric | Result |
|---|---:|
| ROC-AUC suspicious | 0.955918 |
| Average Precision | 0.852479 |
| MEL-vs-lower AUC | 0.952061 |
| BCC-vs-lower AUC | 0.985235 |
| AKIEC-vs-lower AUC | 0.911074 |
| Brier | 0.071812 |
| Log loss | 0.261830 |
| Aux balanced accuracy | 0.648935 |
| Aux macro-F1 | 0.560573 |

This is a small historical sanity holdout and must not be interpreted as prospective clinical validation. The principal source-domain performance estimate remains Stage-12 grouped 5-fold OOF.

## Original MedSigLIP zero-shot vs final V3B on the same 193 images

| Metric | MedSigLIP original zero-shot | V3B final |
|---|---:|---:|
| ROC-AUC suspicious | 0.834350 | 0.955918 |
| Average Precision | 0.595711 | 0.852479 |
| MEL-vs-lower AUC | 0.729306 | 0.952061 |
| BCC-vs-lower AUC | 0.936018 | 0.985235 |
| AKIEC-vs-lower AUC | 0.920302 | 0.911074 |
| 8-class balanced accuracy | 0.305766 | 0.648935 |
| 8-class macro-F1 | 0.214356 | 0.560573 |

The zero-shot and V3B comparison is apples-to-apples on the same images. Small per-class denominators, especially AKIEC, should be interpreted cautiously.

## Read-only PAD-UFES-20 domain-shift result for final V3B

PAD was opened only after the final source model was frozen and did not influence weights, architecture, epoch count, calibration or thresholds.

| Metric | Result |
|---|---:|
| ROC-AUC suspicious | 0.917185 |
| Average Precision | 0.970398 |
| MEL-vs-lower AUC | 0.778545 |
| BCC-vs-lower AUC | 0.938292 |
| AKIEC-vs-lower AUC | 0.906786 |
| SCC-vs-lower AUC | 0.901379 |
| Brier | 0.166126 |
| Log loss | 0.513766 |
| Aux balanced accuracy | 0.457556 |
| Aux macro-F1 | 0.298666 |

Main interpretation: aggregate suspicious-vs-lower ranking transfers reasonably well, but melanoma ranking degrades substantially on ordinary smartphone imagery. This reinforces domain separation and argues against allowing a smartphone-stage LOW-RISK / stop-here output without much stronger independent evidence.

## Current research direction

The project currently favors two logically independent components behind a single UI:

1. **Software A — ordinary smartphone**: quality / adequacy / conservative escalation. A LOW-RISK stop decision remains unvalidated and may ultimately be withheld at this stage.
2. **Software B — controlled macro-lens**: higher-information lesion analysis. The frozen V3B is a source expert and candidate knowledge source, but is not yet validated on the future physical macro-lens domain.

## Main unresolved questions

- How close is the future macro-lens + LED acquisition domain to ISIC dermoscopy, clinical close-up and ordinary smartphone images?
- Which intermediate-domain datasets add useful morphology without damaging source competence?
- How should smartphone shortcut learning be audited without access to dermatologist raters?
- Can a smartphone stage ever support a defensible LOW-RISK output with finite-sample sensitivity guarantees?
- What adaptation ladder is most appropriate for the future macro domain: zero-shot -> frozen probe -> calibration -> PEFT/LoRA -> dedicated expert?
- How should future same-lesion smartphone + macro + dermoscopy + ground-truth data be collected and grouped?

## External review

An independent technical review endorsed the project's group-aware validation discipline, safety-first model-selection logic and decision to preserve the dermoscopic expert rather than naively fine-tune it on PAD. It emphasized the need to treat domain-shift failure of melanoma sensitivity as the primary deployment risk and recommended source-preserving adaptation, anti-shortcut auditing and quantitative domain-distance analysis before further target-domain training.

## Research-only status

No product threshold is frozen. No clinical-safety claim is made. The model has not been prospectively validated and has not been validated on the final physical macro-lens acquisition system.
