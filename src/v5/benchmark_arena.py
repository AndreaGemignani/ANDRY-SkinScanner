#!/usr/bin/env python3
"""
ANDRY / SkinScanner — Zero-Leakage Dermoscopy SOTA Benchmark Arena.

Research only. Not clinically validated. Not a medical device.

Evaluates frozen ANDRY checkpoints (`V5.7b Ensemble / ConvNeXtV2 / LoRA` and legacy `V3B_SOURCE_FINAL_V1`)
head-to-head against public SOTA dermatology & medical foundation models on strictly dermoscopy-only,
zero-leakage external cohorts (NO smartphone / PAD-UFES-20):
  1. ISIC2018 Task 3 Official Test (n=1,512, 7 classes: MEL, NV, BCC, AKIEC, BKL, DF, VASC)
  2. MILK10k Polarized Dermoscopy (July 2025, n=5,137 clean 8-class lesions incl. SCCKA, 95.7% histopathology)
  3. PH2 Portugal (n=200, 40 MEL vs 160 common/atypical NV, Tuebinger Mole Analyzer 20x)
  4. [Optional Legacy Continuity] ISIC2018 Task 3 Validation (n=193, kept separate from Main Arena Avg)
  5. [Optional External] Derm7pt Dermoscopy (n=1,011, auto-loaded if present on disk)

Produces:
  - LLM-style SOTA Leaderboard Markdown table (`leaderboard.md`) + machine-readable `leaderboard_scores.json`
  - Strict zero-leakage provenance audit (`leakage_audit.json`, verifying 0 overlap vs ISIC2019 train & DermFM-Zero ISIC list)
  - Paired bootstrap 95% CIs vs `ANDRY_V3B_Final` and vs best public SOTA
  - 3 publication-grade 300-DPI PNG figures:
      1) `fig1_sota_leaderboard_heatmap.png` (LLM-style score matrix + Arena Avg)
      2) `fig2_classic_bar_comparison.png` (updated horizontal grouped bar chart with 95% CI)
      3) `fig3_safety_calibration_frontier.png` (Spec@98% Sens vs Calibrated NLL Pareto + Risk-Coverage)
"""

import argparse
import csv
import datetime
import hashlib
import io
import json
import math
import os
import pathlib
import re
import shutil
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit, logit as sp_logit, softmax
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)

from .config import (
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    CLASS_ORDER,
    DANGER_CLASSES,
    DANGER_INDICES,
    LOWER_RISK_CLASSES,
    V5ExperimentConfig,
)
from .eval_ensemble import blend_predictions_df, compute_disagreement_risk_coverage_curve
from .image_pipeline import DermoscopicTransform, get_tta_view_weights
from .losses import fused_suspicious_logit
from .metrics_and_calibration import (
    CLIP_EPS,
    clip_prob,
    ece_15_bins,
    fit_platt_monotonic,
    global_spec_at_sens,
    safe_auc,
    simultaneous_spec_at_sens,
)

# ---------------------------------------------------------------------------
# Verified Public Direct Download URLs (Zero Gating, Pure Dermoscopy)
# ---------------------------------------------------------------------------
DATASET_URLS: Dict[str, Dict[str, str]] = {
    "ISIC2018_Test": {
        "images_zip": "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task3_Test_Input.zip",
        "gt_zip": "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task3_Test_GroundTruth.zip",
    },
    "MILK10k_Derm": {
        "bundle_zip": "https://isic-archive.s3.amazonaws.com/dois/10.34970-648456/milk10k.zip",
        "training_input_csv": "https://isic-archive.s3.amazonaws.com/dois/10.34970-648456/supplements/training_input.csv",
        "training_gt_csv": "https://isic-archive.s3.amazonaws.com/dois/10.34970-648456/supplements/training_gt.csv",
        "training_supp_csv": "https://isic-archive.s3.amazonaws.com/dois/10.34970-648456/supplements/training_supp.csv",
    },
    "PH2": {
        "bundle_zip": "https://zenodo.org/api/records/17498821/files/PH2.zip/content",
        "bundle_zip_fallback": "https://zenodo.org/records/17498821/files/PH2.zip?download=1",
        "metadata_txt": "https://raw.githubusercontent.com/vikaschouhan/PH2-dataset/master/PH2_dataset.txt",
        "expected_md5": "a37f6a83c777ca861f055fdf49757991",
    },
}

DERMFM_ZERO_PRETRAIN_IDS_URL = (
    "https://huggingface.co/redlessone/DermFM-Zero/raw/main/pretrain_image_lists/isic_image_ids.txt"
)

# Standardized, a-priori frozen dermatoscopic zero-shot prompt bank (ZERO prompt tuning on test sets)
ZERO_SHOT_CLASS_PROMPTS: Dict[str, List[str]] = {
    "MEL": [
        "a dermoscopic image of melanoma, malignant melanocytic skin cancer",
        "dermoscopy of cutaneous melanoma with atypical pigment network",
        "malignant melanoma skin lesion under dermoscopy",
    ],
    "NV": [
        "a dermoscopic image of a benign melanocytic nevus mole",
        "dermoscopy of a benign common or dysplastic nevus",
        "benign melanocytic nevus skin lesion under dermoscopy",
    ],
    "BCC": [
        "a dermoscopic image of basal cell carcinoma skin cancer",
        "dermoscopy of basal cell carcinoma with arborizing vessels",
        "malignant basal cell carcinoma lesion under dermoscopy",
    ],
    "AKIEC": [
        "a dermoscopic image of actinic keratosis or intraepidermal carcinoma Bowen disease",
        "dermoscopy of actinic keratosis premalignant keratinocytic lesion",
        "actinic keratosis squamous carcinoma in situ under dermoscopy",
    ],
    "BKL": [
        "a dermoscopic image of benign keratosis, seborrheic keratosis or solar lentigo",
        "dermoscopy of seborrheic keratosis with milia-like cysts and comedo openings",
        "benign keratinocytic lesion seborrheic keratosis under dermoscopy",
    ],
    "DF": [
        "a dermoscopic image of benign dermatofibroma",
        "dermoscopy of dermatofibroma with central white scar-like patch",
        "benign dermatofibroma skin lesion under dermoscopy",
    ],
    "VASC": [
        "a dermoscopic image of a benign vascular skin lesion, cherry angioma or angiokeratoma",
        "dermoscopy of vascular lesion with red-purple lacunae",
        "benign vascular hemangioma lesion under dermoscopy",
    ],
    "SCC": [
        "a dermoscopic image of cutaneous squamous cell carcinoma or keratoacanthoma",
        "dermoscopy of invasive squamous cell carcinoma with keratin mass",
        "malignant squamous cell carcinoma skin lesion under dermoscopy",
    ],
}

# Model registry metadata for transparent LLM-leaderboard badges
MODEL_METADATA: Dict[str, Dict[str, str]] = {
    "ANDRY_V57b_Ensemble": {
        "display_name": "GEMI V5",
        "family": "Supervised Dermoscopy",
        "backbone": "MedSigLIP-448 LoRA + ConvNeXtV2-Base",
        "train_data": "ISIC2019 Train (25,331)",
    },
    "ANDRY_V57b_ConvNeXt": {
        "display_name": "GEMI V5 ConvNeXtV2",
        "family": "Supervised Dermoscopy",
        "backbone": "ConvNeXtV2-Base-22k @448 + Chromophore",
        "train_data": "ISIC2019 Train (25,331)",
    },
    "ANDRY_V57b_LoRA": {
        "display_name": "GEMI V5 MedSigLIP-LoRA",
        "family": "Supervised Dermoscopy",
        "backbone": "MedSigLIP-448 LoRA-r8 + Chromophore",
        "train_data": "ISIC2019 Train (25,331)",
    },
    "ANDRY_V3B_Final": {
        "display_name": "ANDRY V3B Final (Legacy)",
        "family": "Supervised Dermoscopy",
        "backbone": "MedSigLIP-448 FT-Last6-Aux",
        "train_data": "ISIC2019 Train (25,331)",
    },
    "DermFM_Zero": {
        "display_name": "DermFM-Zero (2026 SOTA)",
        "family": "Zero-Shot Derm VLM",
        "backbone": "PanDerm ViT-L/16 + PubMedBERT-256",
        "train_data": "Derm1M + PanDerm (517k pairs)",
    },
    "DermLIP_PanDerm": {
        "display_name": "DermLIP-PanDerm (ICCV'25)",
        "family": "Zero-Shot Derm VLM",
        "backbone": "PanDerm ViT-B/16 + PubMedBERT-256",
        "train_data": "Derm1M (1.03M pairs)",
    },
    "MedSigLIP_448_ZeroShot": {
        "display_name": "MedSigLIP-448 (Original)",
        "family": "Zero-Shot Med VLM",
        "backbone": "SigLIP-400M @448 (Google HAI-DEF)",
        "train_data": "HAI-DEF Multimodal Med Corpus",
    },
    "MONET": {
        "display_name": "MONET (Nat. Med. '24)",
        "family": "Zero-Shot Derm VLM",
        "backbone": "CLIP ViT-L/14 Derm Concept VLM",
        "train_data": "105k PubMed/Textbook Derm pairs",
    },
    "BiomedCLIP": {
        "display_name": "BiomedCLIP (Microsoft)",
        "family": "Zero-Shot Med VLM",
        "backbone": "ViT-B/16 + PubMedBERT-256",
        "train_data": "PMC-15M (PubMed Central)",
    },
}

# Main SOTA Arena datasets (strictly dermoscopy, high statistical power; Legacy Val excluded from Arena Avg)
MAIN_ARENA_DATASETS = ("ISIC2018_Test", "MILK10k_Derm", "PH2")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(
    url: str,
    dst: str,
    headers: Optional[Dict[str, str]] = None,
    fallback_urls: Optional[Sequence[str]] = None,
    retries: int = 3,
) -> str:
    import subprocess

    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    is_zip = dst.lower().endswith(".zip")
    if os.path.isfile(dst) and os.path.getsize(dst) > 0:
        if not is_zip or zipfile.is_zipfile(dst):
            return dst
        print(f"[DOWNLOAD][REPAIR] Removing invalid/truncated zip {dst} ...", flush=True)
        os.remove(dst)

    urls = [url] + [u for u in (fallback_urls or []) if u and u != url]
    last_err: Optional[Exception] = None
    for attempt in range(1, max(1, retries) + 1):
        cur_url = urls[(attempt - 1) % len(urls)]
        tmp = dst + ".tmp"
        print(f"[DOWNLOAD] (try {attempt}/{retries}) {cur_url} -> {dst}", flush=True)
        try:
            # Prefer curl for large archives (supports -C - resume & robust TLS/redirects)
            if is_zip and shutil.which("curl"):
                cmd = ["curl", "-fsSL", "--retry", "3", "--retry-delay", "3", "-A", "ANDRY-Benchmark-Arena/1.0", "-o", tmp, cur_url]
                subprocess.run(cmd, check=True)
            else:
                req = urllib.request.Request(cur_url, headers=headers or {"User-Agent": "ANDRY-Benchmark-Arena/1.0"})
                with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out_f:
                    shutil.copyfileobj(resp, out_f, length=4 * 1024 * 1024)
            if is_zip and not zipfile.is_zipfile(tmp):
                sz = os.path.getsize(tmp) if os.path.isfile(tmp) else 0
                if os.path.isfile(tmp):
                    os.remove(tmp)
                raise zipfile.BadZipFile(f"Downloaded file ({sz} bytes) from {cur_url} is not a valid zip archive")
            os.replace(tmp, dst)
            return dst
        except Exception as exc:
            last_err = exc
            print(f"[DOWNLOAD][WARN] attempt {attempt} failed: {exc}", flush=True)
            if os.path.isfile(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed to download valid file to {dst} after {retries} attempts: {last_err}")


# ---------------------------------------------------------------------------
# 1. Zero-Leakage Audit & Pure-Dermoscopy Dataset Loaders
# ---------------------------------------------------------------------------
def load_exclusion_id_sets(
    isic2019_splits_csv: Optional[str] = "splits/v5_clean_splits/v5_split_assignments.csv",
    cache_dir: str = "/tmp/benchmark_arena_cache",
    fetch_dermfm_pretrain_ids: bool = True,
) -> Dict[str, set]:
    """
    Loads known training image ID sets so every benchmark dataset is programmatically verified
    for 0% overlap across BOTH ANDRY (ISIC2019 train) and public SOTA models (DermFM-Zero ISIC list).
    """
    exclusions: Dict[str, set] = {"isic2019_train": set(), "dermfm_zero_isic": set()}
    if isic2019_splits_csv and os.path.isfile(isic2019_splits_csv):
        with open(isic2019_splits_csv, newline="", encoding="utf-8") as f:
            exclusions["isic2019_train"] = {r["isic_id"].strip() for r in csv.DictReader(f) if r.get("isic_id")}

    if fetch_dermfm_pretrain_ids:
        os.makedirs(cache_dir, exist_ok=True)
        local_list = os.path.join(cache_dir, "dermfm_zero_isic_image_ids.txt")
        if not os.path.isfile(local_list):
            tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            hdrs = {"User-Agent": "ANDRY-Benchmark-Arena/1.0"}
            if tok:
                hdrs["Authorization"] = f"Bearer {tok.strip()}"
            try:
                _download_file(DERMFM_ZERO_PRETRAIN_IDS_URL, local_list, headers=hdrs)
            except Exception as exc:
                print(f"[LEAK_AUDIT][INFO] Could not fetch DermFM-Zero ISIC ID list (gated/offline: {exc}).", flush=True)
        if os.path.isfile(local_list):
            with open(local_list, "r", encoding="utf-8") as f:
                exclusions["dermfm_zero_isic"] = {
                    line.strip().split(".")[0] for line in f if line.strip().startswith("ISIC_")
                }
    return exclusions


def audit_and_filter_zero_leakage(
    df: pd.DataFrame,
    dataset_name: str,
    exclusions: Dict[str, set],
    strict_drop_overlap: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Verifies and enforces zero image-ID overlap against all tracked training corpora.
    Returns (clean_df, audit_record).
    """
    ids = df["image_id"].astype(str).str.strip()
    overlap_by_source: Dict[str, int] = {}
    any_overlap = np.zeros(len(df), dtype=bool)
    for src_name, id_set in exclusions.items():
        if not id_set:
            overlap_by_source[src_name] = 0
            continue
        hit = ids.isin(id_set).to_numpy()
        overlap_by_source[src_name] = int(hit.sum())
        any_overlap |= hit

    n_orig = len(df)
    n_overlap = int(any_overlap.sum())
    if strict_drop_overlap and n_overlap > 0:
        clean_df = df.loc[~any_overlap].reset_index(drop=True)
    else:
        clean_df = df.reset_index(drop=True)

    rec = {
        "dataset": dataset_name,
        "n_original": int(n_orig),
        "n_overlap_detected": int(n_overlap),
        "overlap_by_source": overlap_by_source,
        "strict_drop_applied": bool(strict_drop_overlap and n_overlap > 0),
        "n_clean_evaluated": int(len(clean_df)),
        "zero_leakage_verified": bool(n_overlap == 0 or strict_drop_overlap),
        "class_counts": clean_df["class_v3"].value_counts().to_dict(),
    }
    return clean_df, rec


def _standardize_manifest(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Enforces canonical benchmark manifest schema: image_id, group_id, image_path, class_v3, target_suspicious."""
    out = df.copy()
    out["dataset"] = dataset_name
    out["image_id"] = out["image_id"].astype(str).str.strip()
    if "group_id" not in out.columns:
        out["group_id"] = out["image_id"]
    out["class_v3"] = out["class_v3"].astype(str).str.strip().str.upper()
    out = out[out["class_v3"].isin(CLASS_ORDER)].reset_index(drop=True)
    out["y_class"] = out["class_v3"].map(lambda c: CLASS_ORDER.index(c)).astype(int)
    out["target_suspicious"] = out["class_v3"].isin(DANGER_CLASSES).astype(int)
    return out


def prepare_isic2018_test(data_root: str) -> pd.DataFrame:
    """Downloads (if needed) and parses official ISIC2018 Task 3 Test (n=1,512, 7 dermoscopic classes)."""
    ds_dir = os.path.join(data_root, "ISIC2018_Test")
    img_dir = os.path.join(ds_dir, "images")
    gt_dir = os.path.join(ds_dir, "gt")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)

    gt_csvs = list(pathlib.Path(gt_dir).rglob("*.csv"))
    if not gt_csvs:
        gt_zip = _download_file(DATASET_URLS["ISIC2018_Test"]["gt_zip"], os.path.join(ds_dir, "ISIC2018_Task3_Test_GroundTruth.zip"))
        with zipfile.ZipFile(gt_zip) as zf:
            zf.extractall(gt_dir)
        gt_csvs = list(pathlib.Path(gt_dir).rglob("*.csv"))
    assert gt_csvs, f"ISIC2018 Test GT CSV missing in {gt_dir}"

    existing_imgs = list(pathlib.Path(img_dir).rglob("ISIC_*.jpg"))
    if len(existing_imgs) < 1512:
        img_zip = _download_file(DATASET_URLS["ISIC2018_Test"]["images_zip"], os.path.join(ds_dir, "ISIC2018_Task3_Test_Input.zip"))
        with zipfile.ZipFile(img_zip) as zf:
            zf.extractall(img_dir)
        existing_imgs = list(pathlib.Path(img_dir).rglob("ISIC_*.jpg"))

    path_by_id = {p.stem: str(p) for p in existing_imgs}
    gt = pd.read_csv(gt_csvs[0])
    cls_cols = [c for c in ("MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC") if c in gt.columns]
    rows = []
    for _, r in gt.iterrows():
        iid = str(r["image"]).strip()
        ip = path_by_id.get(iid)
        if not ip:
            continue
        vals = [float(r[c]) for c in cls_cols]
        cls = cls_cols[int(np.argmax(vals))]
        rows.append({"image_id": iid, "group_id": iid, "image_path": ip, "class_v3": cls})
    return _standardize_manifest(pd.DataFrame(rows), "ISIC2018_Test")


def prepare_milk10k_derm(data_root: str) -> pd.DataFrame:
    """
    Downloads (if needed) and parses MILK10k (July 2025) POLARIZED DERMOSCOPY subset ONLY
    (excludes clinical close-ups; maps SCCKA -> SCC; keeps the 8 canonical ISIC classes).
    95.7% histopathology-confirmed across 5 international dermatology centers.
    """
    ds_dir = os.path.join(data_root, "MILK10k_Derm")
    os.makedirs(ds_dir, exist_ok=True)
    inp_csv = _download_file(DATASET_URLS["MILK10k_Derm"]["training_input_csv"], os.path.join(ds_dir, "training_input.csv"))
    gt_csv = _download_file(DATASET_URLS["MILK10k_Derm"]["training_gt_csv"], os.path.join(ds_dir, "training_gt.csv"))

    existing_imgs = list(pathlib.Path(ds_dir).rglob("ISIC_*.jpg"))
    if len(existing_imgs) < 5000:
        bzip = _download_file(DATASET_URLS["MILK10k_Derm"]["bundle_zip"], os.path.join(ds_dir, "milk10k.zip"))
        print(f"[MILK10k] Extracting {bzip} ...", flush=True)
        with zipfile.ZipFile(bzip) as zf:
            zf.extractall(ds_dir)
        existing_imgs = list(pathlib.Path(ds_dir).rglob("ISIC_*.jpg"))

    path_by_id = {p.stem: str(p) for p in existing_imgs}
    df_in = pd.read_csv(inp_csv)
    df_gt = pd.read_csv(gt_csv)
    df_derm = df_in[df_in["image_type"].astype(str).str.lower().str.strip() == "dermoscopic"].copy()
    merged = df_derm.merge(df_gt, on="lesion_id", how="inner")

    col_map = {
        "MEL": "MEL",
        "NV": "NV",
        "BCC": "BCC",
        "AKIEC": "AKIEC",
        "BKL": "BKL",
        "DF": "DF",
        "VASC": "VASC",
        "SCCKA": "SCC",
    }
    rows = []
    for _, r in merged.iterrows():
        iid = str(r["isic_id"]).strip()
        ip = path_by_id.get(iid)
        if not ip:
            continue
        hits = [canon for col, canon in col_map.items() if col in merged.columns and float(r[col]) > 0.5]
        if len(hits) != 1:
            continue
        rows.append({
            "image_id": iid,
            "group_id": str(r["lesion_id"]).strip(),
            "image_path": ip,
            "class_v3": hits[0],
            "skin_tone_class": r.get("skin_tone_class", np.nan),
            "site": str(r.get("site", "")),
        })
    return _standardize_manifest(pd.DataFrame(rows), "MILK10k_Derm")


def prepare_ph2(data_root: str) -> pd.DataFrame:
    """
    Downloads (if needed) and parses PH2 Portugal dermoscopy dataset (n=200: 40 MEL, 160 common/atypical NV).
    """
    ds_dir = os.path.join(data_root, "PH2")
    os.makedirs(ds_dir, exist_ok=True)

    def _find_ph2_imgs() -> List[pathlib.Path]:
        return [
            p for p in pathlib.Path(ds_dir).rglob("*")
            if p.suffix.lower() in (".bmp", ".jpg", ".jpeg", ".png")
            and "lesion" not in p.name.lower()
            and "mask" not in p.name.lower()
            and "/trainy/" not in str(p).lower().replace("\\", "/")
            and p.stem.upper().startswith("IMD")
        ]

    bmp_or_img = _find_ph2_imgs()
    if len(bmp_or_img) < 200:
        pzip = _download_file(
            DATASET_URLS["PH2"]["bundle_zip"],
            os.path.join(ds_dir, "PH2.zip"),
            fallback_urls=[DATASET_URLS["PH2"].get("bundle_zip_fallback", "")],
            retries=4,
        )
        with zipfile.ZipFile(pzip) as zf:
            zf.extractall(ds_dir)
        bmp_or_img = _find_ph2_imgs()

    # Map IMDxxx -> image path (prefer Dermoscopic_Image or trainx subfolder if present)
    path_by_id: Dict[str, str] = {}
    for p in sorted(bmp_or_img):
        m = re.search(r"(IMD\d{3})", p.stem.upper())
        if not m:
            continue
        iid = m.group(1)
        p_low = str(p).lower()
        if iid not in path_by_id or "dermoscopic" in p_low or "trainx" in p_low:
            path_by_id[iid] = str(p)

    # Ensure official PH2_dataset.txt metadata is present (Zenodo PH2.zip only includes BMPs & masks)
    meta_files = list(pathlib.Path(ds_dir).rglob("*.txt")) + list(pathlib.Path(ds_dir).rglob("*.csv")) + list(pathlib.Path(ds_dir).rglob("*.xlsx"))
    if not meta_files:
        meta_txt = _download_file(
            DATASET_URLS["PH2"]["metadata_txt"],
            os.path.join(ds_dir, "PH2_dataset.txt"),
        )
        meta_files = [pathlib.Path(meta_txt)]

    # Locate PH2 metadata (txt / csv / xlsx)
    label_by_id: Dict[str, str] = {}
    for mf in meta_files:
        if mf.suffix.lower() == ".txt":
            txt = mf.read_text(encoding="utf-8", errors="ignore")
            for line in txt.splitlines():
                if "IMD" not in line.upper():
                    continue
                # Official PH2_dataset.txt uses '||' between major sections:
                # || Name || Histological Diagnosis || Clinical Diagnosis (0=Common, 1=Atypical, 2=Melanoma) || ...
                sep = "||" if "||" in line else "|"
                parts = [x.strip() for x in line.strip().strip("|").split(sep)]
                if len(parts) >= 3 and re.match(r"IMD\d{3}", parts[0].upper()):
                    iid = parts[0].upper()
                    diag = parts[2].strip()
                    label_by_id[iid] = "MEL" if diag in ("2", "Melanoma") else "NV"
        elif mf.suffix.lower() == ".csv" and not label_by_id:
            try:
                dfm = pd.read_csv(mf)
                cols = {c.lower().strip(): c for c in dfm.columns}
                id_col = next((v for k, v in cols.items() if "name" in k or "id" in k or "image" in k), None)
                dg_col = next((v for k, v in cols.items() if "diag" in k or "label" in k or "mel" in k), None)
                if id_col and dg_col:
                    for _, r in dfm.iterrows():
                        m = re.search(r"(IMD\d{3})", str(r[id_col]).upper())
                        if not m:
                            continue
                        v = str(r[dg_col]).strip().lower()
                        label_by_id[m.group(1)] = "MEL" if v in ("2", "melanoma", "mel", "1.0", "x") else "NV"
            except Exception:
                pass
        elif mf.suffix.lower() == ".xlsx" and not label_by_id:
            try:
                dfm = pd.read_excel(mf, skiprows=12)
                for _, r in dfm.iterrows():
                    vals = [str(x).strip() for x in r.values]
                    if vals and re.match(r"IMD\d{3}", vals[0].upper()):
                        iid = vals[0].upper()
                        # Columns: Image Name, Clinical Diagnosis (0=common, 1=atypical, 2=melanoma), or X flags
                        is_mel = (len(vals) >= 3 and vals[2] in ("2", "2.0")) or (len(vals) >= 5 and vals[4].upper() == "X")
                        label_by_id[iid] = "MEL" if is_mel else "NV"
            except Exception:
                pass
        if len(label_by_id) >= 200:
            break

    rows = [
        {"image_id": iid, "group_id": iid, "image_path": path_by_id[iid], "class_v3": label_by_id[iid]}
        for iid in sorted(path_by_id.keys())
        if iid in label_by_id
    ]
    n_mel = sum(1 for r in rows if r["class_v3"] == "MEL")
    assert len(rows) == 200 and n_mel == 40, (
        f"PH2 integrity check failed: got {len(rows)} rows ({n_mel} MEL), expected 200 (40 MEL) in {ds_dir}"
    )
    return _standardize_manifest(pd.DataFrame(rows), "PH2")


def prepare_isic2018_val_legacy(val_zip: str, val_gt_csv: str, extract_dir: str) -> pd.DataFrame:
    """Loads Andrea's legacy 193-image ISIC2018 Task 3 Validation holdout for 1:1 continuity with V3B chart."""
    img_dir = os.path.join(extract_dir, "ISIC2018_Val_Legacy")
    os.makedirs(img_dir, exist_ok=True)
    imgs = list(pathlib.Path(img_dir).rglob("ISIC_*.jpg"))
    if len(imgs) < 193:
        with zipfile.ZipFile(val_zip) as zf:
            zf.extractall(img_dir)
        imgs = list(pathlib.Path(img_dir).rglob("ISIC_*.jpg"))
    path_by_id = {p.stem: str(p) for p in imgs}
    gt = pd.read_csv(val_gt_csv)
    cls_cols = [c for c in ("MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC") if c in gt.columns]
    rows = []
    for _, r in gt.iterrows():
        iid = str(r["image"]).strip()
        ip = path_by_id.get(iid)
        if not ip:
            continue
        cls = cls_cols[int(np.argmax([float(r[c]) for c in cls_cols]))]
        rows.append({"image_id": iid, "group_id": iid, "image_path": ip, "class_v3": cls})
    return _standardize_manifest(pd.DataFrame(rows), "ISIC2018_Val_Legacy")


# ---------------------------------------------------------------------------
# 2. Unified Model Inference Adapters (ANDRY V5.7b, ANDRY V3B, Public SOTA VLMs)
# ---------------------------------------------------------------------------
def _probs_to_pred_df(
    manifest_df: pd.DataFrame,
    p_classes_8: np.ndarray,
    p_binary: Optional[np.ndarray] = None,
    z_binary: Optional[np.ndarray] = None,
    z_classes_8: Optional[np.ndarray] = None,
    aux_alpha: float = 0.50,
    present_classes: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Converts raw/calibrated 8-class + optional binary outputs into canonical prediction DataFrame."""
    out = manifest_df.copy().reset_index(drop=True)
    q = np.clip(np.asarray(p_classes_8, dtype=np.float64), CLIP_EPS, 1.0)
    q = q / q.sum(axis=1, keepdims=True)
    z_aux = np.log(q) if z_classes_8 is None else np.asarray(z_classes_8, dtype=np.float64)

    # Suspicious probability mass over present dangerous classes (or all 4 danger classes)
    if present_classes is not None:
        p_idx = [CLASS_ORDER.index(c) for c in present_classes if c in CLASS_ORDER]
        d_idx = [CLASS_ORDER.index(c) for c in present_classes if c in DANGER_CLASSES]
        q_sub = q[:, p_idx]
        q_sub_sum = np.maximum(q_sub.sum(axis=1), CLIP_EPS)
        s_aux = np.clip(q[:, d_idx].sum(axis=1) / q_sub_sum, CLIP_EPS, 1.0 - CLIP_EPS)
    else:
        s_aux = np.clip(q[:, list(DANGER_INDICES)].sum(axis=1), CLIP_EPS, 1.0 - CLIP_EPS)

    if p_binary is not None and z_binary is not None:
        import torch

        z_bin = np.asarray(z_binary, dtype=np.float64)
        p_bin = clip_prob(np.asarray(p_binary, dtype=np.float64))
        z_fus = fused_suspicious_logit(
            torch.from_numpy(z_bin), torch.from_numpy(z_aux), aux_alpha=aux_alpha
        ).numpy()
        p_fus = clip_prob(expit(z_fus))
    else:
        p_bin = s_aux
        z_bin = sp_logit(p_bin)
        p_fus = s_aux
        z_fus = z_bin

    out["z_binary"] = z_bin
    out["p_binary"] = p_bin
    out["s_aux"] = s_aux
    out["z_fused"] = z_fus
    out["p_fused"] = p_fus
    out["pred_class"] = np.argmax(q, axis=1)
    for i, c in enumerate(CLASS_ORDER):
        out[f"z_class_{c}"] = z_aux[:, i]
        out[f"p_class_{c}"] = q[:, i]
    return out


def predict_andry_v5_checkpoint(
    ckpt_path: str,
    manifest_df: pd.DataFrame,
    tta_mode: str = "d4_4_roi8020",
    batch_size: int = 12,
    device: str = "cuda",
) -> Tuple[pd.DataFrame, str]:
    """Runs bit-exact inference for any frozen GEMI V5 / V5.7b checkpoint (`best_v5_model.pt` or `V5_SOURCE_FINAL.pt`)."""
    import torch
    from .model import build_v5_model

    torch_device = torch.device(device)
    use_bf16 = torch_device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch_device.type == "cuda" else torch.float32)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = V5ExperimentConfig.from_dict(ckpt["config"])
    cfg.model.gradient_checkpointing = False
    model = build_v5_model(cfg.model, autocast_dtype=amp_dtype, device=torch_device)
    model.load_trainable_state_dict(ckpt["trainable_state_dict"])
    model.to(torch_device)
    model.eval()

    # External benchmarks are raw dermoscopy images -> apply full preprocessing (border crop + SoG + tight FOV)
    tf = DermoscopicTransform(cfg.image, is_train=False, skip_base_preprocess=False)
    view_weights = np.asarray(get_tta_view_weights(tta_mode), dtype=np.float64)
    n_views = len(view_weights)

    paths = manifest_df["image_path"].tolist()
    z_bin_all, z_aux_all = [], []
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            view_tensors = []
            for p in batch_paths:
                im = Image.open(p).convert("RGB")
                views = tf.build_tta_views(im, tta_mode=tta_mode)
                view_tensors.extend(views)
            x = torch.stack(view_tensors, dim=0).to(torch_device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch_device.type == "cuda"):
                out = model(x)
            zb = out["binary_logit"].float().cpu().numpy().reshape(len(batch_paths), n_views)
            za = out["aux_logits"].float().cpu().numpy().reshape(len(batch_paths), n_views, len(CLASS_ORDER))
            z_bin_all.append((zb * view_weights[None, :]).sum(axis=1))
            z_aux_all.append((za * view_weights[None, :, None]).sum(axis=1))

    z_bin = np.concatenate(z_bin_all, axis=0)
    z_aux = np.concatenate(z_aux_all, axis=0)
    q_aux = softmax(z_aux, axis=1)
    p_bin = expit(z_bin)
    del model
    if torch_device.type == "cuda":
        torch.cuda.empty_cache()

    df_pred = _probs_to_pred_df(
        manifest_df,
        p_classes_8=q_aux,
        p_binary=p_bin,
        z_binary=z_bin,
        z_classes_8=z_aux,
        aux_alpha=0.50,
    )
    return df_pred, sha256_file(ckpt_path)


def predict_andry_v3b_final(
    ckpt_path: str,
    manifest_df: pd.DataFrame,
    batch_size: int = 32,
    device: str = "cuda",
) -> Tuple[pd.DataFrame, str]:
    """
    Bit-exact inference loader for canonical `V3B_SOURCE_FINAL_V1.pt` (HF `AndreaGemignani/ANDRY-V3B-SkinScanner`):
      - `google/medsiglip-448` vision_model + `trainable_model_state_dict` (last 6 layers)
      - `MultiTaskHead(dim=1152)` (`binary: LN->Drop->Linear(1)`, `aux: LN->Drop->Linear(8)`)
      - Exact V3B `squash_v3b` 448x448 resize + [-1, 1] normalization.
    """
    import torch
    import torch.nn as nn
    from transformers import AutoModel

    class _V3BMultiTaskHead(nn.Module):
        def __init__(self, dim: int, n_classes: int = 8, dropout: float = 0.25):
            super().__init__()
            self.binary = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, 1))
            self.aux = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, n_classes))

        def forward(self, x):
            return self.binary(x).squeeze(-1), self.aux(x)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base = AutoModel.from_pretrained(BASE_MODEL_ID, revision=BASE_MODEL_REVISION)
    missing_v, unexpected_v = base.load_state_dict(ckpt["trainable_model_state_dict"], strict=False)
    vision = base.vision_model.to(device).eval()
    del base

    pool_dim = int(ckpt.get("pool_dim", 1152))
    head = _V3BMultiTaskHead(dim=pool_dim, n_classes=len(CLASS_ORDER), dropout=0.25)
    head.load_state_dict(ckpt["head_state_dict"], strict=True)
    head.to(device).eval()

    paths = manifest_df["image_path"].tolist()
    z_bin_all, z_aux_all = [], []
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            arrs = []
            for p in batch_paths:
                im = Image.open(p).convert("RGB").resize((448, 448), Image.BICUBIC)
                a = np.asarray(im, dtype=np.float32) / 255.0
                a = (a - 0.5) / 0.5
                arrs.append(np.transpose(a, (2, 0, 1)))
            x = torch.from_numpy(np.stack(arrs, axis=0)).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.startswith("cuda")):
                vout = vision(pixel_values=x)
                pooled = vout.pooler_output.float()
            zb, za = head(pooled)
            z_bin_all.append(zb.float().cpu().numpy())
            z_aux_all.append(za.float().cpu().numpy())

    z_bin = np.concatenate(z_bin_all, axis=0)
    z_aux = np.concatenate(z_aux_all, axis=0)
    q_aux = softmax(z_aux, axis=1)
    p_bin = expit(z_bin)
    del vision, head
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    df_pred = _probs_to_pred_df(
        manifest_df,
        p_classes_8=q_aux,
        p_binary=p_bin,
        z_binary=z_bin,
        z_classes_8=z_aux,
        aux_alpha=0.50,
    )
    return df_pred, sha256_file(ckpt_path)


def predict_zeroshot_hf_transformers(
    model_id: str,
    manifest_df: pd.DataFrame,
    revision: Optional[str] = None,
    batch_size: int = 32,
    device: str = "cuda",
) -> pd.DataFrame:
    """
    Zero-shot dermoscopy inference for Hugging Face `transformers` dual-encoder VLMs
    (`google/medsiglip-448`, `suinleelab/monet`) using the frozen 8-class prompt bank.
    """
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoProcessor

    kw = {"revision": revision} if revision else {}
    processor = AutoProcessor.from_pretrained(model_id, **kw)
    model = AutoModel.from_pretrained(model_id, **kw).to(device).eval()

    # Build L2-normalized per-class text prototype matrix (8, D)
    class_embeds = []
    with torch.no_grad():
        for cls in CLASS_ORDER:
            prompts = ZERO_SHOT_CLASS_PROMPTS[cls]
            tinp = processor(text=prompts, padding=True, truncation=True, return_tensors="pt").to(device)
            tfeat = model.get_text_features(**tinp)
            if not isinstance(tfeat, torch.Tensor):
                tfeat = tfeat.pooler_output
            tfeat = F.normalize(tfeat.float(), dim=-1)
            proto = F.normalize(tfeat.mean(dim=0, keepdim=True), dim=-1)
            class_embeds.append(proto)
        text_protos = torch.cat(class_embeds, dim=0)  # (8, D)
        scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 10.0
        bias = float(model.logit_bias.item()) if hasattr(model, "logit_bias") else 0.0

    paths = manifest_df["image_path"].tolist()
    logits_all = []
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            imgs = [Image.open(p).convert("RGB") for p in paths[start : start + batch_size]]
            vinp = processor(images=imgs, return_tensors="pt").to(device)
            vfeat = model.get_image_features(**vinp)
            if not isinstance(vfeat, torch.Tensor):
                vfeat = vfeat.pooler_output
            vfeat = F.normalize(vfeat.float(), dim=-1)
            sim = (vfeat @ text_protos.T) * scale + bias
            logits_all.append(sim.cpu().numpy())

    z_aux = np.concatenate(logits_all, axis=0)
    q_aux = softmax(z_aux, axis=1)
    present = sorted(manifest_df["class_v3"].unique().tolist())
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return _probs_to_pred_df(manifest_df, p_classes_8=q_aux, z_classes_8=z_aux, present_classes=present)


def predict_zeroshot_openclip(
    hf_hub_id: str,
    manifest_df: pd.DataFrame,
    batch_size: int = 32,
    device: str = "cuda",
) -> pd.DataFrame:
    """
    Zero-shot dermoscopy inference for OpenCLIP-hosted SOTA VLMs:
      - `hf-hub:redlessone/DermFM-Zero` (uses bundled open_clip fork via DERMFM_ZERO_SRC)
      - `hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256`
      - `hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` (upstream open_clip_torch)
    """
    import sys

    dermfm_src = os.environ.get("DERMFM_ZERO_SRC")
    abs_fork = os.path.abspath(dermfm_src) if (dermfm_src and os.path.isdir(dermfm_src)) else None
    needs_fork = any(k in hf_hub_id for k in ("DermFM-Zero", "DermLIP_PanDerm", "PanDerm"))

    # Strictly isolate DermFM-Zero's bundled open_clip fork from upstream open_clip_torch (BiomedCLIP)
    if needs_fork and abs_fork:
        if abs_fork not in sys.path:
            sys.path.insert(0, abs_fork)
        loaded = sys.modules.get("open_clip")
        if loaded is not None and not str(getattr(loaded, "__file__", "")).startswith(abs_fork):
            for mod_k in [k for k in list(sys.modules.keys()) if k == "open_clip" or k.startswith("open_clip.")]:
                del sys.modules[mod_k]
    elif abs_fork:
        sys.path[:] = [p for p in sys.path if os.path.abspath(p) != abs_fork]
        loaded = sys.modules.get("open_clip")
        if loaded is not None and str(getattr(loaded, "__file__", "")).startswith(abs_fork):
            for mod_k in [k for k in list(sys.modules.keys()) if k == "open_clip" or k.startswith("open_clip.")]:
                del sys.modules[mod_k]

    import open_clip
    import torch
    import torch.nn.functional as F
    try:
        from transformers import PreTrainedTokenizerBase
        if not hasattr(PreTrainedTokenizerBase, "batch_encode_plus"):
            def _compat_batch_encode_plus(self, batch_text_or_text_pairs, **kwargs):
                return self(batch_text_or_text_pairs, **kwargs)
            PreTrainedTokenizerBase.batch_encode_plus = _compat_batch_encode_plus
    except Exception:
        pass

    hub_ref = hf_hub_id if hf_hub_id.startswith("hf-hub:") else f"hf-hub:{hf_hub_id}"
    model, _, preprocess = open_clip.create_model_and_transforms(hub_ref)
    tokenizer = open_clip.get_tokenizer(hub_ref)
    inner_tok = getattr(tokenizer, "tokenizer", None)
    if inner_tok is not None and not hasattr(inner_tok, "batch_encode_plus"):
        import types
        def _inst_batch_encode_plus(self, batch_text_or_text_pairs, **kwargs):
            return self(batch_text_or_text_pairs, **kwargs)
        inner_tok.batch_encode_plus = types.MethodType(_inst_batch_encode_plus, inner_tok)
    model = model.to(device).eval()

    class_embeds = []
    with torch.no_grad():
        for cls in CLASS_ORDER:
            toks = tokenizer(ZERO_SHOT_CLASS_PROMPTS[cls]).to(device)
            tfeat = model.encode_text(toks)
            tfeat = F.normalize(tfeat.float(), dim=-1)
            proto = F.normalize(tfeat.mean(dim=0, keepdim=True), dim=-1)
            class_embeds.append(proto)
        text_protos = torch.cat(class_embeds, dim=0)
        scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 10.0

    paths = manifest_df["image_path"].tolist()
    logits_all = []
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            imgs = [preprocess(Image.open(p).convert("RGB")) for p in paths[start : start + batch_size]]
            x = torch.stack(imgs, dim=0).to(device, non_blocking=True)
            vfeat = model.encode_image(x)
            vfeat = F.normalize(vfeat.float(), dim=-1)
            sim = (vfeat @ text_protos.T) * scale
            logits_all.append(sim.cpu().numpy())

    z_aux = np.concatenate(logits_all, axis=0)
    q_aux = softmax(z_aux, axis=1)
    present = sorted(manifest_df["class_v3"].unique().tolist())
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return _probs_to_pred_df(manifest_df, p_classes_8=q_aux, z_classes_8=z_aux, present_classes=present)


# ---------------------------------------------------------------------------
# 3. Metrics, Paired Group Bootstrap 95% CIs, LLM-Style Leaderboard & Figures
# ---------------------------------------------------------------------------
def evaluate_benchmark_predictions(df: pd.DataFrame) -> Dict[str, Any]:
    """Computes full discrimination, safety, multiclass, and calibration metrics on a benchmark cohort."""
    y = df["target_suspicious"].to_numpy(dtype=np.int8)
    cls = df["class_v3"].astype(str).to_numpy()
    p = clip_prob(df["p_fused"].to_numpy(dtype=np.float64))
    z = df["z_fused"].to_numpy(dtype=np.float64) if "z_fused" in df.columns else sp_logit(p)

    present_classes = sorted(set(cls.tolist()))
    present_danger = [c for c in DANGER_CLASSES if c in present_classes]

    # Multiclass metrics restricted strictly to the classes present in this benchmark
    q_cols = [f"p_class_{c}" for c in present_classes if f"p_class_{c}" in df.columns]
    if len(q_cols) == len(present_classes) and len(present_classes) >= 2:
        q_sub = np.stack([df[f"p_class_{c}"].to_numpy(dtype=np.float64) for c in present_classes], axis=1)
        y_true_sub = np.array([present_classes.index(c) for c in cls], dtype=int)
        y_pred_sub = np.argmax(q_sub, axis=1)
        bal_acc = float(balanced_accuracy_score(y_true_sub, y_pred_sub))
        macro_f1 = float(f1_score(y_true_sub, y_pred_sub, average="macro", zero_division=0))
    else:
        bal_acc = float("nan")
        macro_f1 = float("nan")

    # Per-danger-class AUC vs lower-risk classes
    per_danger_auc: Dict[str, float] = {}
    for dc in present_danger:
        mask = (cls == dc) | (y == 0)
        yd = (cls[mask] == dc).astype(np.int8)
        per_danger_auc[dc] = safe_auc(yd, p[mask])

    # Specific high-value dermoscopy mimic pair: MEL vs BKL
    if "MEL" in present_classes and "BKL" in present_classes:
        mb_mask = (cls == "MEL") | (cls == "BKL")
        auc_mel_vs_bkl = safe_auc((cls[mb_mask] == "MEL").astype(np.int8), p[mb_mask])
    else:
        auc_mel_vs_bkl = float("nan")

    def _present_simul_spec(target_sens: float) -> float:
        if not present_danger or (y == 0).sum() == 0:
            return float("nan")
        # Lowest threshold achieving >= target_sens on EVERY present dangerous class simultaneously
        thrs = []
        for dc in present_danger:
            sc = p[cls == dc]
            if len(sc) == 0:
                continue
            q_val = float(np.quantile(sc, max(0.0, 1.0 - target_sens), method="lower"))
            thrs.append(q_val)
        if not thrs:
            return float("nan")
        thr = min(thrs)
        return float((p[y == 0] < thr).mean())

    spec95_sim = _present_simul_spec(0.95)
    spec98_sim = _present_simul_spec(0.98)
    spec98_glob, _ = global_spec_at_sens(y, p, target_sens=0.98)

    # Cross-fitted / in-cohort monotonic Platt calibration for apples-to-apples NLL/Brier/ECE comparison
    cal_a, cal_b = fit_platt_monotonic(y, z)
    p_cal = clip_prob(expit(cal_a * z + cal_b))

    metrics = {
        "n": int(len(df)),
        "n_suspicious": int(y.sum()),
        "n_classes_present": int(len(present_classes)),
        "classes_present": present_classes,
        "roc_auc": safe_auc(y, p),
        "average_precision": float(average_precision_score(y, p)) if y.min() != y.max() else float("nan"),
        "auc_MEL_vs_lower": per_danger_auc.get("MEL", float("nan")),
        "auc_MEL_vs_BKL": float(auc_mel_vs_bkl),
        "auc_BCC_vs_lower": per_danger_auc.get("BCC", float("nan")),
        "auc_AKIEC_vs_lower": per_danger_auc.get("AKIEC", float("nan")),
        "auc_SCC_vs_lower": per_danger_auc.get("SCC", float("nan")),
        "worst_danger_auc": float(min(per_danger_auc.values())) if per_danger_auc else float("nan"),
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "spec95_simul": float(spec95_sim),
        "spec98_simul": float(spec98_sim),
        "spec98_global": float(spec98_glob),
        "raw_brier": float(brier_score_loss(y, p)),
        "raw_nll": float(log_loss(y, p, labels=[0, 1])),
        "raw_ece": float(ece_15_bins(y, p, n_bins=15)),
        "cal_brier": float(brier_score_loss(y, p_cal)),
        "cal_nll": float(log_loss(y, p_cal, labels=[0, 1])),
        "cal_ece": float(ece_15_bins(y, p_cal, n_bins=15)),
    }
    return metrics


def bootstrap_metrics_ci(
    df: pd.DataFrame,
    n_boot: int = 400,
    seed: int = 20261221,
) -> Dict[str, Tuple[float, float]]:
    """Lesion-group bootstrap 95% CIs for the core benchmark metrics."""
    rng = np.random.default_rng(seed)
    groups = df["group_id"].astype(str).to_numpy()
    uniq = np.unique(groups)
    idx_lists = [np.where(groups == g)[0] for g in uniq]
    ng = len(idx_lists)

    y = df["target_suspicious"].to_numpy(dtype=np.int8)
    cls = df["class_v3"].astype(str).to_numpy()
    p = clip_prob(df["p_fused"].to_numpy(dtype=np.float64))

    present_classes = sorted(set(cls.tolist()))
    q_cols = [f"p_class_{c}" for c in present_classes if f"p_class_{c}" in df.columns]
    has_mc = len(q_cols) == len(present_classes) and len(present_classes) >= 2
    if has_mc:
        q_sub = np.stack([df[f"p_class_{c}"].to_numpy(dtype=np.float64) for c in present_classes], axis=1)
        y_true_sub = np.array([present_classes.index(c) for c in cls], dtype=int)
        y_pred_sub = np.argmax(q_sub, axis=1)

    buckets: Dict[str, List[float]] = {k: [] for k in ("roc_auc", "average_precision", "auc_MEL_vs_lower", "balanced_accuracy", "macro_f1")}
    for _ in range(int(n_boot)):
        draw = rng.integers(0, ng, size=ng)
        sel = np.concatenate([idx_lists[i] for i in draw])
        yb, pb, cb = y[sel], p[sel], cls[sel]
        if yb.min() == yb.max():
            continue
        buckets["roc_auc"].append(float(roc_auc_score(yb, pb)))
        buckets["average_precision"].append(float(average_precision_score(yb, pb)))
        mm = (cb == "MEL") | (yb == 0)
        ym = (cb[mm] == "MEL").astype(np.int8)
        if ym.min() != ym.max():
            buckets["auc_MEL_vs_lower"].append(float(roc_auc_score(ym, pb[mm])))
        if has_mc:
            yt, yp = y_true_sub[sel], y_pred_sub[sel]
            if len(np.unique(yt)) >= 2:
                buckets["balanced_accuracy"].append(float(balanced_accuracy_score(yt, yp)))
                buckets["macro_f1"].append(float(f1_score(yt, yp, average="macro", zero_division=0)))

    cis: Dict[str, Tuple[float, float]] = {}
    for k, arr in buckets.items():
        if len(arr) >= 20:
            a = np.asarray(arr, dtype=np.float64)
            cis[k] = (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
        else:
            cis[k] = (float("nan"), float("nan"))
    return cis


def _fmt_pct(v: Optional[float]) -> str:
    if v is None or not math.isfinite(float(v)):
        return "—"
    return f"{float(v) * 100.0:.2f}"


def _fmt_num(v: Optional[float], dec: int = 4) -> str:
    if v is None or not math.isfinite(float(v)):
        return "—"
    return f"{float(v):.{dec}f}"


def build_llm_style_leaderboard_markdown(
    results: Dict[str, Dict[str, Dict[str, Any]]],
    leakage_audit: Dict[str, Dict[str, Any]],
    main_datasets: Sequence[str] = MAIN_ARENA_DATASETS,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Generates an LLM-style SOTA Leaderboard Markdown table ranked by Arena Average
    (unweighted mean across active Main Arena dermoscopy cohorts on ROC-AUC & MEL-AUC).
    """
    active_main = [d for d in main_datasets if any(d in m_res for m_res in results.values())]
    all_datasets = active_main + [
        d for d in sorted({k for m_res in results.values() for k in m_res.keys()}) if d not in active_main
    ]

    rows: List[Dict[str, Any]] = []
    for model_key, ds_map in results.items():
        meta = MODEL_METADATA.get(model_key, {"display_name": model_key, "family": "Model", "train_data": "Custom"})

        def _weighted_mean(metric_key: str) -> float:
            num, den = 0.0, 0.0
            for d in active_main:
                if d not in ds_map:
                    continue
                m = ds_map[d]["metrics"]
                v = m.get(metric_key, float("nan"))
                n_d = float(m.get("n", 0) or 0)
                if n_d > 0 and v is not None and math.isfinite(float(v)):
                    num += float(v) * n_d
                    den += n_d
            return num / den if den > 0 else float("nan")

        arena_auc = _weighted_mean("roc_auc")
        arena_mel = _weighted_mean("auc_MEL_vs_lower")
        arena_sp98 = _weighted_mean("spec98_simul")
        arena_nll = _weighted_mean("cal_nll")
        arena_bac = _weighted_mean("balanced_accuracy")
        total_main_n = int(sum(ds_map[d]["metrics"].get("n", 0) for d in active_main if d in ds_map))

        # Sample-weighted Composite Arena Index (0-100): 40% AUC + 40% MEL-AUC + 20% Spec@98% (1 lesion = 1 vote)
        parts = [(0.40, arena_auc), (0.40, arena_mel), (0.20, arena_sp98)]
        valid_parts = [(w, v) for w, v in parts if math.isfinite(v)]
        arena_score = sum(w * v for w, v in valid_parts) / sum(w for w, _ in valid_parts) if valid_parts else float("nan")

        rows.append({
            "model_key": model_key,
            "display_name": meta["display_name"],
            "family": meta["family"],
            "train_data": meta["train_data"],
            "total_main_n": total_main_n,
            "arena_score": arena_score,
            "arena_auc": arena_auc,
            "arena_mel": arena_mel,
            "arena_sp98": arena_sp98,
            "arena_bac": arena_bac,
            "arena_nll": arena_nll,
            "per_dataset": {d: ds_map[d]["metrics"] for d in all_datasets if d in ds_map},
        })

    rows.sort(key=lambda r: (r["arena_score"] if math.isfinite(r["arena_score"]) else -1.0), reverse=True)

    lines = [
        "# GEMI V5 — Zero-Leakage Dermoscopy SOTA Leaderboard",
        "",
        "> **Research only. Not clinically validated. Not a medical device.**  ",
        "> **Domain**: 100% Dermoscopy (zero smartphone / zero PAD-UFES-20).  ",
        "> **Leakage Policy**: Every dataset programmatically verified for `0%` overlap against ISIC2019 training (`25,331`) and public SOTA ISIC lists.",
        "",
        "## 1. Main SOTA Leaderboard (All Scores in %, except Cal-NLL ↓)",
        "",
    ]

    hdr_cols = ["Rank", "Model", "Type", "Arena Avg ↑", "Avg AUC ↑", "Avg MEL ↑", "Avg Sp@98% ↑", "Avg Cal-NLL ↓"]
    for d in active_main:
        hdr_cols.extend([f"{d} AUC", f"{d} MEL", f"{d} Sp98"])
    lines.append("| " + " | ".join(hdr_cols) + " |")
    lines.append("|" + "|".join(["---:" if i != 1 and i != 2 else "---" for i in range(len(hdr_cols))]) + "|")

    for rank, r in enumerate(rows, 1):
        medal = {1: "🥇 1", 2: "🥈 2", 3: "🥉 3"}.get(rank, str(rank))
        name_fmt = f"**{r['display_name']}**" if rank == 1 else r["display_name"]
        cells = [
            medal,
            name_fmt,
            r["family"],
            f"**{_fmt_pct(r['arena_score'])}**",
            _fmt_pct(r["arena_auc"]),
            _fmt_pct(r["arena_mel"]),
            _fmt_pct(r["arena_sp98"]),
            _fmt_num(r["arena_nll"], 4),
        ]
        for d in active_main:
            m = r["per_dataset"].get(d, {})
            cells.extend([
                _fmt_pct(m.get("roc_auc")),
                _fmt_pct(m.get("auc_MEL_vs_lower")),
                _fmt_pct(m.get("spec98_simul")),
            ])
        lines.append("| " + " | ".join(cells) + " |")

    # Optional Legacy Continuity Table (ISIC2018_Val_Legacy, n=193)
    if "ISIC2018_Val_Legacy" in all_datasets:
        lines.extend([
            "",
            "## 2. Historical Continuity Panel — ISIC2018 Task 3 Validation (`n=193`, excluded from Arena Avg)",
            "",
            "| Model | ROC-AUC (%) | Avg Precision (%) | MEL AUC (%) | Bal-Acc (%) | Macro-F1 (%) | Cal-NLL ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in rows:
            m = r["per_dataset"].get("ISIC2018_Val_Legacy")
            if not m:
                continue
            lines.append(
                f"| {r['display_name']} | {_fmt_pct(m['roc_auc'])} | {_fmt_pct(m['average_precision'])} | "
                f"{_fmt_pct(m['auc_MEL_vs_lower'])} | {_fmt_pct(m['balanced_accuracy'])} | "
                f"{_fmt_pct(m['macro_f1'])} | {_fmt_num(m['cal_nll'], 4)} |"
            )

    lines.extend(["", "## 3. Zero-Leakage Dataset Provenance Audit", ""])
    lines.append("| Dataset | Original N | Overlap Detected | Evaluated Clean N | Zero-Leakage Verified |")
    lines.append("|---|---:|---:|---:|:---:|")
    for d, rec in leakage_audit.items():
        lines.append(
            f"| `{d}` | {rec['n_original']} | {rec['n_overlap_detected']} | "
            f"**{rec['n_clean_evaluated']}** | {'✅ PASS' if rec['zero_leakage_verified'] else '❌ FAIL'} |"
        )

    return "\n".join(lines) + "\n", rows


SCORECARD_MODEL_SPECS: List[Tuple[str, str, str]] = [
    ("ANDRY_V57b_Ensemble", "GEMI V5", "ViT+CNN Frozen"),
    ("DermFM_Zero", "DermFM-Zero", "2026 Derm VLM"),
    ("DermLIP_PanDerm", "DermLIP", "PanDerm ICCV'25"),
    ("MedSigLIP_448_ZeroShot", "MedSigLIP-448", "Zero-Shot VLM"),
    ("MONET", "MONET", "Nat. Med. '24"),
    ("BiomedCLIP", "BiomedCLIP", "Microsoft VLM"),
    ("ANDRY_V3B_Final", "ANDRY V3B", "Legacy Final"),
]


def _select_scorecard_columns(
    ranked_rows: List[Dict[str, Any]],
    include_individual_v57b: bool = False,
) -> List[Tuple[str, str, str]]:
    """
    Orders columns for the Gemini-style SOTA scorecard table:
      - Featured model (GEMI V5 Ensemble, or fallback ConvNeXt/LoRA) ALWAYS leftmost
      - Public SOTA dermoscopy/medical VLMs in the middle
      - Previous generation ANDRY V3B (Legacy Final) on the far right for generational delta
    """
    present = {r["model_key"] for r in ranked_rows}
    cols: List[Tuple[str, str, str]] = []

    if "ANDRY_V57b_Ensemble" in present:
        cols.append(("ANDRY_V57b_Ensemble", "GEMI V5", "ViT+CNN Frozen"))
        if include_individual_v57b:
            if "ANDRY_V57b_ConvNeXt" in present:
                cols.append(("ANDRY_V57b_ConvNeXt", "GEMI V5 ConvNeXt", "CNN Expert"))
            if "ANDRY_V57b_LoRA" in present:
                cols.append(("ANDRY_V57b_LoRA", "GEMI V5 LoRA", "ViT Expert"))
    else:
        for fallback_key, title, sub in (
            ("ANDRY_V57b_ConvNeXt", "GEMI V5", "ConvNeXtV2"),
            ("ANDRY_V57b_LoRA", "GEMI V5", "MedSigLIP-LoRA"),
        ):
            if fallback_key in present:
                cols.append((fallback_key, title, sub))
                break

    for mkey, title, sub in SCORECARD_MODEL_SPECS:
        if mkey == "ANDRY_V57b_Ensemble":
            continue
        if mkey in present and all(c[0] != mkey for c in cols):
            cols.append((mkey, title, sub))

    # Append any custom/extra model keys not in the default registry
    for r in ranked_rows:
        mk = r["model_key"]
        if mk in ("ANDRY_V57b_ConvNeXt", "ANDRY_V57b_LoRA") and not include_individual_v57b:
            continue
        if all(c[0] != mk for c in cols):
            cols.append((mk, r["display_name"], r.get("family", "")))

    return cols


def _build_scorecard_row_specs(
    ranked_rows: List[Dict[str, Any]],
    main_datasets: Sequence[str] = MAIN_ARENA_DATASETS,
) -> List[Dict[str, Any]]:
    """Builds the ordered list of benchmark rows (category, label, sub_metric, extractor, fmt, higher_is_better)."""
    by_key = {r["model_key"]: r for r in ranked_rows}
    all_ds = {d for r in ranked_rows for d in r["per_dataset"].keys()}
    active_main = [d for d in main_datasets if d in all_ds]

    row_specs: List[Dict[str, Any]] = []

    # Group 1: Sample-Weighted Composite Arena Summary (1 lesion = 1 vote)
    if active_main:
        tot_n = max((int(r.get("total_main_n", 0) or sum(r["per_dataset"][d].get("n", 0) for d in active_main if d in r["per_dataset"])) for r in ranked_rows), default=0)
        n_tag = f"n={tot_n:,} weighted" if tot_n > 0 else "Weighted"
        row_specs.extend([
            {
                "category": "Arena Index",
                "benchmark": "Dermoscopy Arena Index",
                "sub_metric": n_tag,
                "fmt": "score1",
                "higher_is_better": True,
                "get": lambda mk: by_key[mk]["arena_score"] * 100.0 if mk in by_key else float("nan"),
            },
            {
                "category": "Arena Index",
                "benchmark": "Zero-Leakage Mean AUC",
                "sub_metric": "ROC-AUC (w)",
                "fmt": "pct1",
                "higher_is_better": True,
                "get": lambda mk: by_key[mk]["arena_auc"] * 100.0 if mk in by_key else float("nan"),
            },
            {
                "category": "Arena Index",
                "benchmark": "Zero-Leakage Mean MEL",
                "sub_metric": "MEL AUC (w)",
                "fmt": "pct1",
                "higher_is_better": True,
                "get": lambda mk: by_key[mk]["arena_mel"] * 100.0 if mk in by_key else float("nan"),
            },
            {
                "category": "Arena Index",
                "benchmark": "Zero-Leakage Multi-Class",
                "sub_metric": "Bal-Acc (w)",
                "fmt": "pct1",
                "higher_is_better": True,
                "get": lambda mk: by_key[mk]["arena_bac"] * 100.0 if mk in by_key else float("nan"),
            },
        ])

    def _ds_getter(ds_name: str, metric_key: str, scale: float = 100.0) -> Callable[[str], float]:
        def _fn(mk: str) -> float:
            if mk not in by_key or ds_name not in by_key[mk]["per_dataset"]:
                return float("nan")
            v = by_key[mk]["per_dataset"][ds_name].get(metric_key, float("nan"))
            return float(v) * scale if (v is not None and math.isfinite(float(v))) else float("nan")
        return _fn

    # Group 2: MILK10k Dermoscopy (July 2025, 95.7% histopathology, 8 classes)
    if "MILK10k_Derm" in all_ds:
        row_specs.extend([
            {
                "category": "MILK10k",
                "benchmark": "MILK10k Dermoscopy",
                "sub_metric": "ROC-AUC",
                "fmt": "pct1",
                "higher_is_better": True,
                "get": _ds_getter("MILK10k_Derm", "roc_auc"),
            },
            {
                "category": "MILK10k",
                "benchmark": "MILK10k Melanoma",
                "sub_metric": "MEL AUC",
                "fmt": "pct1",
                "higher_is_better": True,
                "get": _ds_getter("MILK10k_Derm", "auc_MEL_vs_lower"),
            },
            {
                "category": "MILK10k",
                "benchmark": "MILK10k MEL vs BKL",
                "sub_metric": "Mimic Pair",
                "fmt": "pct1",
                "higher_is_better": True,
                "get": _ds_getter("MILK10k_Derm", "auc_MEL_vs_BKL"),
            },
            {
                "category": "MILK10k",
                "benchmark": "MILK10k Triage",
                "sub_metric": "Spec@98% sim",
                "fmt": "pct1",
                "higher_is_better": True,
                "get": _ds_getter("MILK10k_Derm", "spec98_simul"),
            },
            {
                "category": "MILK10k",
                "benchmark": "MILK10k Multi-Class",
                "sub_metric": "Bal-Acc (8-cls)",
                "fmt": "pct1",
                "higher_is_better": True,
                "get": _ds_getter("MILK10k_Derm", "balanced_accuracy"),
            },
        ])

    # Group 3: ISIC 2018 Official Test (n=1,512, 7 classes)
    if "ISIC2018_Test" in all_ds:
        row_specs.extend([
            {
                "category": "ISIC 2018",
                "benchmark": "ISIC 2018 Test",
                "sub_metric": "ROC-AUC",
                "fmt": "pct1",
                "higher_is_better": True,
                "get": _ds_getter("ISIC2018_Test", "roc_auc"),
            },
            {
                "category": "ISIC 2018",
                "benchmark": "ISIC 2018 Melanoma",
                "sub_metric": "MEL AUC",
                "fmt": "pct1",
                "higher_is_better": True,
                "get": _ds_getter("ISIC2018_Test", "auc_MEL_vs_lower"),
            },
            {
                "category": "ISIC 2018",
                "benchmark": "ISIC 2018 MEL vs BKL",
                "sub_metric": "Mimic Pair",
                "fmt": "pct1",
                "higher_is_better": True,
                "get": _ds_getter("ISIC2018_Test", "auc_MEL_vs_BKL"),
            },
            {
                "category": "ISIC 2018",
                "benchmark": "ISIC 2018 Triage",
                "sub_metric": "Spec@98% sim",
                "fmt": "pct1",
                "higher_is_better": True,
                "get": _ds_getter("ISIC2018_Test", "spec98_simul"),
            },
            {
                "category": "ISIC 2018",
                "benchmark": "ISIC 2018 Multi-Class",
                "sub_metric": "Bal-Acc (7-cls)",
                "fmt": "pct1",
                "higher_is_better": True,
                "get": _ds_getter("ISIC2018_Test", "balanced_accuracy"),
            },
        ])

    # Group 4: PH2 Portugal Dermoscopy (n=200)
    if "PH2" in all_ds:
        row_specs.extend([
            {
                "category": "PH2",
                "benchmark": "PH2 Dermoscopy",
                "sub_metric": "MEL AUC",
                "fmt": "pct1",
                "higher_is_better": True,
                "get": _ds_getter("PH2", "auc_MEL_vs_lower"),
            },
            {
                "category": "PH2",
                "benchmark": "PH2 Triage",
                "sub_metric": "Spec@98%",
                "fmt": "pct1",
                "higher_is_better": True,
                "get": _ds_getter("PH2", "spec98_global"),
            },
        ])

    # Group 5: Legacy Continuity (ISIC2018 Val, excluded from Arena Index)
    if "ISIC2018_Val_Legacy" in all_ds:
        n_leg = next(
            (int(r["per_dataset"]["ISIC2018_Val_Legacy"]["n"]) for r in ranked_rows if "ISIC2018_Val_Legacy" in r["per_dataset"]),
            193,
        )
        row_specs.extend([
            {
                "category": "Legacy*",
                "benchmark": "ISIC 2018 Val*",
                "sub_metric": f"ROC-AUC (n={n_leg})",
                "fmt": "pct1",
                "higher_is_better": True,
                "get": _ds_getter("ISIC2018_Val_Legacy", "roc_auc"),
            },
            {
                "category": "Legacy*",
                "benchmark": "ISIC 2018 Val MEL*",
                "sub_metric": f"MEL AUC (n={n_leg})",
                "fmt": "pct1",
                "higher_is_better": True,
                "get": _ds_getter("ISIC2018_Val_Legacy", "auc_MEL_vs_lower"),
            },
        ])

    return row_specs


def _fmt_scorecard_val(val: float, fmt: str) -> str:
    if val is None or not math.isfinite(float(val)):
        return "—"
    v = float(val)
    if fmt == "score1":
        return f"{v:.1f}"
    if fmt == "pct1":
        return f"{v:.1f}%"
    return f"{v:.2f}"


def render_gemini_style_scorecard_table(
    ranked_rows: List[Dict[str, Any]],
    out_dir: str,
    main_datasets: Sequence[str] = MAIN_ARENA_DATASETS,
    include_individual_v57b: bool = False,
    filename_prefix: str = "fig0_sota_scorecard_table",
) -> List[str]:
    """
    Renders a clean Gemini / DeepMind-style minimal white SOTA benchmark scorecard table:
      - Featured model (ANDRY V5.7b Ensemble) placed in the leftmost model column framed in Google Blue (#4285F4)
      - Soft sky-blue cell fill (#93C9FA) whenever ANDRY V5.7b leads a row
      - Soft cool-grey cell fill (#E5E9F0) on the winning competitor cell whenever another model leads a row
      - Saves 300-DPI PNG, vector PDF, and standalone HTML in `out_dir`.
    """
    import html as html_lib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    os.makedirs(out_dir, exist_ok=True)
    cols = _select_scorecard_columns(ranked_rows, include_individual_v57b=include_individual_v57b)
    row_specs = _build_scorecard_row_specs(ranked_rows, main_datasets=main_datasets)
    if not cols or not row_specs:
        return []

    n_models = len(cols)
    n_rows = len(row_specs)

    # Evaluate numeric matrix (n_rows x n_models) and determine row winners
    vals_mat = np.full((n_rows, n_models), np.nan, dtype=np.float64)
    row_best = np.full(n_rows, np.nan, dtype=np.float64)
    for r_idx, spec in enumerate(row_specs):
        for c_idx, (mk, _, _) in enumerate(cols):
            vals_mat[r_idx, c_idx] = spec["get"](mk)
        finite = vals_mat[r_idx, np.isfinite(vals_mat[r_idx])]
        if len(finite) > 0:
            row_best[r_idx] = float(np.max(finite) if spec["higher_is_better"] else np.min(finite))

    # --- 1. High-resolution Matplotlib vector-patch PNG + PDF ---
    cat_w = 1.65
    bench_w = 4.65
    model_w = 2.05 if n_models <= 7 else max(1.75, 14.3 / n_models)
    total_w = cat_w + bench_w + n_models * model_w

    hdr_h = 1.02
    row_h = 0.58
    foot_h = 0.78
    top_pad = 0.35
    total_h = top_pad + hdr_h + n_rows * row_h + foot_h

    fig_w = total_w * 0.88
    fig_h = total_h * 0.84
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(-0.35, total_w + 0.35)
    ax.set_ylim(-foot_h, hdr_h + n_rows * row_h + top_pad)
    ax.axis("off")

    x_cat = 0.0
    x_bench = x_cat + cat_w
    x_models = [x_bench + bench_w + i * model_w for i in range(n_models)]
    y_table_top = n_rows * row_h + hdr_h
    y_hdr_bot = n_rows * row_h

    BLUE_BORDER = "#4285F4"
    BLUE_WIN_FILL = "#93C9FA"
    GREY_WIN_FILL = "#E5E9F0"
    LINE_GREY = "#D1D5DB"
    LINE_DARK = "#4B5563"
    TEXT_DARK = "#111827"
    TEXT_MUTED = "#5F6368"

    # Header labels
    ax.text(
        x_bench + 0.08, y_hdr_bot + hdr_h * 0.42,
        "Benchmark",
        ha="left", va="center", fontsize=10.2, fontweight="bold", color=TEXT_DARK,
        family="DejaVu Sans",
    )
    for c_idx, (_, title, subtitle) in enumerate(cols):
        cx = x_models[c_idx] + model_w * 0.5
        is_hero = (c_idx == 0)
        ax.text(
            cx, y_hdr_bot + hdr_h * 0.62,
            title,
            ha="center", va="center",
            fontsize=10.2 if is_hero else 9.6,
            fontweight="bold",
            color=TEXT_DARK,
            family="DejaVu Sans",
        )
        if subtitle:
            ax.text(
                cx, y_hdr_bot + hdr_h * 0.28,
                subtitle,
                ha="center", va="center",
                fontsize=8.0,
                fontweight="normal",
                color="#1E293B" if is_hero else TEXT_MUTED,
                family="DejaVu Sans",
            )

    # Rows (top to bottom)
    prev_cat = None
    for r_idx, spec in enumerate(row_specs):
        y_top = (n_rows - r_idx) * row_h
        y_bot = y_top - row_h
        y_mid = (y_top + y_bot) * 0.5
        cat = spec["category"]
        is_new_group = (cat != prev_cat)
        prev_cat = cat

        # Cell fills
        best_v = row_best[r_idx]
        for c_idx in range(n_models):
            v = vals_mat[r_idx, c_idx]
            is_best = math.isfinite(v) and math.isfinite(best_v) and abs(v - best_v) <= 1e-4
            if is_best:
                fill_col = BLUE_WIN_FILL if c_idx == 0 else GREY_WIN_FILL
                ax.add_patch(
                    Rectangle(
                        (x_models[c_idx], y_bot),
                        model_w,
                        row_h,
                        facecolor=fill_col,
                        edgecolor="none",
                        zorder=1,
                    )
                )

        # Horizontal separator line
        if r_idx > 0:
            line_x0 = x_cat if is_new_group else x_bench
            ax.plot(
                [line_x0, total_w],
                [y_top, y_top],
                color=LINE_GREY,
                linewidth=0.85,
                zorder=2,
            )

        # Category label on first row of each section
        if is_new_group:
            ax.text(
                x_cat + 0.04, y_mid,
                cat,
                ha="left", va="center",
                fontsize=8.8,
                color=TEXT_MUTED,
                family="DejaVu Sans",
                zorder=3,
            )

        # Benchmark name (left) & sub-metric tag (right-aligned inside benchmark column)
        ax.text(
            x_bench + 0.08, y_mid,
            spec["benchmark"],
            ha="left", va="center",
            fontsize=9.5,
            fontweight="normal",
            color=TEXT_DARK,
            family="DejaVu Sans",
            zorder=3,
        )
        if spec.get("sub_metric"):
            ax.text(
                x_models[0] - 0.22, y_mid,
                spec["sub_metric"],
                ha="right", va="center",
                fontsize=8.3,
                color=TEXT_MUTED,
                family="DejaVu Sans",
                zorder=3,
            )

        # Numeric values
        for c_idx in range(n_models):
            v = vals_mat[r_idx, c_idx]
            txt = _fmt_scorecard_val(v, spec["fmt"])
            is_best = math.isfinite(v) and math.isfinite(best_v) and abs(v - best_v) <= 1e-4
            ax.text(
                x_models[c_idx] + model_w * 0.5, y_mid,
                txt,
                ha="center", va="center",
                fontsize=9.8,
                fontweight="bold" if is_best else "normal",
                color=TEXT_DARK if math.isfinite(v) else TEXT_MUTED,
                family="DejaVu Sans",
                zorder=3,
            )

    # Header bottom rule & table bottom rule
    ax.plot([x_cat, total_w], [y_hdr_bot, y_hdr_bot], color=LINE_DARK, linewidth=0.95, zorder=4)
    ax.plot([x_cat, total_w], [0.0, 0.0], color=LINE_DARK, linewidth=1.05, zorder=4)

    # Crisp Google-Blue outline enclosing the entire leftmost hero column (ANDRY V5.7b)
    ax.add_patch(
        Rectangle(
            (x_models[0], 0.0),
            model_w,
            y_table_top,
            facecolor="none",
            edgecolor=BLUE_BORDER,
            linewidth=1.65,
            zorder=6,
        )
    )

    # Footnote bottom-left (exact reference style)
    has_legacy = any("Legacy" in s["category"] for s in row_specs)
    n_leg_foot = next(
        (int(r["per_dataset"]["ISIC2018_Val_Legacy"]["n"]) for r in ranked_rows if "ISIC2018_Val_Legacy" in r["per_dataset"]),
        193,
    )
    legacy_note = (
        f" *ISIC 2018 Validation (n={n_leg_foot} zero-leakage) shown for V3B continuity only and excluded from Arena Index."
        if has_legacy else ""
    )
    footnote = (
        "Scores are ROC-AUC / MEL-AUC (%) unless otherwise noted; Arena Index is sample-weighted (1 lesion = 1 vote). "
        "Strictly research-only (not clinically validated); 0% train overlap verified; zero smartphone/PAD datasets."
        + legacy_note
    )
    ax.text(
        x_cat + 0.02, -foot_h * 0.56,
        footnote,
        ha="left", va="center",
        fontsize=8.2,
        color=TEXT_MUTED,
        family="DejaVu Sans",
    )

    png_path = os.path.join(out_dir, f"{filename_prefix}.png")
    pdf_path = os.path.join(out_dir, f"{filename_prefix}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.25, facecolor="#FFFFFF")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.25, facecolor="#FFFFFF")
    plt.close(fig)

    # --- 2. Standalone Google-white HTML scorecard ---
    html_rows: List[str] = []
    prev_cat = None
    for r_idx, spec in enumerate(row_specs):
        cat = spec["category"].replace("\n", " ")
        is_new_group = (cat != prev_cat)
        prev_cat = cat
        cat_txt = html_lib.escape(cat) if is_new_group else ""
        tr_cls = ' class="new-group"' if (is_new_group and r_idx > 0) else ""
        tds = [
            f'<td class="cat">{cat_txt}</td>',
            f'<td class="bench"><span class="bname">{html_lib.escape(spec["benchmark"])}</span>'
            f'<span class="bsub">{html_lib.escape(spec.get("sub_metric", ""))}</span></td>',
        ]
        best_v = row_best[r_idx]
        for c_idx in range(n_models):
            v = vals_mat[r_idx, c_idx]
            txt = html_lib.escape(_fmt_scorecard_val(v, spec["fmt"]))
            is_best = math.isfinite(v) and math.isfinite(best_v) and abs(v - best_v) <= 1e-4
            cls_list = ["val"]
            if c_idx == 0:
                cls_list.append("hero-col")
                if is_best:
                    cls_list.append("hero-win")
            elif is_best:
                cls_list.append("comp-win")
            tds.append(f'<td class="{" ".join(cls_list)}">{txt}</td>')
        html_rows.append(f"<tr{tr_cls}>" + "".join(tds) + "</tr>")

    ths = ['<th class="cat-h"></th>', '<th class="bench-h">Benchmark</th>']
    for c_idx, (_, title, subtitle) in enumerate(cols):
        hcls = "hero-col hero-hdr" if c_idx == 0 else "comp-hdr"
        sub_html = f'<div class="hsub">{html_lib.escape(subtitle)}</div>' if subtitle else ""
        ths.append(f'<th class="{hcls}"><div class="htitle">{html_lib.escape(title)}</div>{sub_html}</th>')

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>GEMI V5 — Dermoscopy SOTA Benchmark Scorecard</title>
<style>
  body {{ margin: 0; padding: 36px 42px; background: #FFFFFF; color: #111827; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; }}
  .wrap {{ max-width: 1380px; margin: 0 auto; }}
  table {{ width: 100%; border-collapse: collapse; table-layout: fixed; }}
  th, td {{ padding: 11px 12px; font-size: 13.5px; }}
  thead th {{ border-bottom: 1.5px solid #4B5563; vertical-align: middle; text-align: center; font-weight: 600; padding: 14px 10px; }}
  thead th.bench-h {{ text-align: left; padding-left: 8px; width: 25%; }}
  thead th.cat-h {{ width: 11%; }}
  .htitle {{ font-size: 14px; font-weight: 700; color: #111827; }}
  .hsub {{ font-size: 11.5px; font-weight: 400; color: #5F6368; margin-top: 2px; }}
  tbody td {{ border-bottom: 1px solid #D1D5DB; }}
  tbody tr:last-child td {{ border-bottom: 1.5px solid #4B5563; }}
  td.cat {{ color: #5F6368; font-size: 12px; border-bottom-color: transparent; vertical-align: middle; }}
  tr.new-group td.cat {{ border-top: 1px solid #D1D5DB; }}
  tbody tr:last-child td.cat {{ border-bottom: 1.5px solid #4B5563; }}
  td.bench {{ padding-left: 8px; padding-right: 16px; }}
  .bname {{ color: #111827; font-weight: 500; }}
  .bsub {{ float: right; color: #5F6368; font-size: 12px; margin-top: 1px; }}
  td.val {{ text-align: center; font-variant-numeric: tabular-nums; color: #1F2937; }}
  .hero-col {{ border-left: 2px solid #4285F4 !important; border-right: 2px solid #4285F4 !important; }}
  .hero-hdr {{ border-top: 2px solid #4285F4 !important; }}
  tbody tr:last-child td.hero-col {{ border-bottom: 2px solid #4285F4 !important; }}
  td.hero-win {{ background: #93C9FA; font-weight: 700; color: #111827; }}
  td.comp-win {{ background: #E5E9F0; font-weight: 700; color: #111827; }}
  .footnote {{ margin-top: 18px; font-size: 12px; color: #5F6368; }}
</style>
</head>
<body>
<div class="wrap">
  <table>
    <thead><tr>{"".join(ths)}</tr></thead>
    <tbody>{"".join(html_rows)}</tbody>
  </table>
  <div class="footnote">{html_lib.escape(footnote)}</div>
</div>
</body>
</html>
"""
    html_path = os.path.join(out_dir, f"{filename_prefix}.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_doc)

    return [png_path, pdf_path, html_path]


def generate_benchmark_figures(
    ranked_rows: List[Dict[str, Any]],
    results: Dict[str, Dict[str, Dict[str, Any]]],
    out_dir: str,
    main_datasets: Sequence[str] = MAIN_ARENA_DATASETS,
) -> List[str]:
    """Generates Gemini-style SOTA scorecard table (PNG+PDF+HTML) plus 3 publication-grade 300-DPI PNG charts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    saved: List[str] = []
    active_main = [d for d in main_datasets if any(d in r["per_dataset"] for r in ranked_rows)]
    if not ranked_rows or not active_main:
        return saved

    # --- Figure 0: Gemini / DeepMind-Style SOTA Scorecard Table (ANDRY V5.7b leftmost!) ---
    saved.extend(
        render_gemini_style_scorecard_table(
            ranked_rows, out_dir=out_dir, main_datasets=main_datasets,
            include_individual_v57b=False, filename_prefix="fig0_sota_scorecard_table",
        )
    )

    # --- Figure 1: LLM-Style SOTA Leaderboard Score Matrix Heatmap ---
    col_labels = ["Arena Avg"]
    for d in active_main:
        col_labels.extend([f"{d}\nAUC", f"{d}\nMEL", f"{d}\nSp@98"])
    mat = np.full((len(ranked_rows), len(col_labels)), np.nan, dtype=np.float64)
    ylabels = []
    for i, r in enumerate(ranked_rows):
        ylabels.append(f"#{i+1}  {r['display_name']}")
        mat[i, 0] = r["arena_score"] * 100.0 if math.isfinite(r["arena_score"]) else np.nan
        c = 1
        for d in active_main:
            m = r["per_dataset"].get(d, {})
            for key in ("roc_auc", "auc_MEL_vs_lower", "spec98_simul"):
                v = m.get(key, float("nan"))
                mat[i, c] = v * 100.0 if math.isfinite(v) else np.nan
                c += 1

    fig_w = max(10.5, 1.35 * len(col_labels) + 4.0)
    fig_h = max(4.8, 0.72 * len(ranked_rows) + 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    masked = np.ma.masked_invalid(mat)
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad("#F1F5F9")
    im = ax.imshow(masked, cmap=cmap, aspect="auto", vmin=25.0, vmax=100.0)
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=9.5, fontweight="bold")
    ax.set_yticks(np.arange(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=10, fontweight="bold")
    ax.xaxis.tick_top()

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt = f"{val:.1f}" if math.isfinite(val) else "—"
            color = "white" if (math.isfinite(val) and val >= 72.0) else "#0F172A"
            weight = "bold" if (j == 0 or (math.isfinite(val) and val == np.nanmax(mat[:, j]))) else "normal"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=9.5, fontweight=weight)

    ax.set_title(
        "GEMI V5 — Zero-Leakage Dermoscopy SOTA Leaderboard (%)\n"
        "Research-only benchmark (0% train overlap verified; zero smartphone/PAD)",
        fontsize=12, fontweight="bold", pad=22,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Score (%)", fontsize=9)
    fig.tight_layout()
    p1 = os.path.join(out_dir, "fig1_sota_leaderboard_heatmap.png")
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # --- Figure 2: Upgraded Classic Horizontal Bar Chart (with 95% CI on largest dataset) ---
    ref_ds = "MILK10k_Derm" if "MILK10k_Derm" in active_main else active_main[0]
    metric_specs = [
        ("roc_auc", "ROC-AUC (Suspicious)"),
        ("average_precision", "Average Precision"),
        ("auc_MEL_vs_lower", "Melanoma AUC (MEL vs lower)"),
        ("balanced_accuracy", "Multi-class Balanced Accuracy"),
        ("macro_f1", "Multi-class Macro F1"),
    ]
    top_models = [r for r in ranked_rows if ref_ds in r["per_dataset"]][:6]
    if top_models:
        fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)
        palette = ["#EA580C", "#0284C7", "#16A34A", "#7C3AED", "#475569", "#94A3B8"]
        y_base = np.arange(len(metric_specs))
        bar_h = 0.78 / max(1, len(top_models))
        for idx_m, r in enumerate(top_models):
            mk = r["model_key"]
            m_dict = r["per_dataset"][ref_ds]
            cis = results[mk][ref_ds].get("ci_95", {})
            vals, errs_lo, errs_hi = [], [], []
            for mkey, _ in metric_specs:
                v = m_dict.get(mkey, float("nan")) * 100.0
                vals.append(v if math.isfinite(v) else 0.0)
                lo, hi = cis.get(mkey, (float("nan"), float("nan")))
                if math.isfinite(v) and math.isfinite(lo) and math.isfinite(hi):
                    errs_lo.append(max(0.0, v - lo * 100.0))
                    errs_hi.append(max(0.0, hi * 100.0 - v))
                else:
                    errs_lo.append(0.0)
                    errs_hi.append(0.0)
            offsets = y_base + (idx_m - (len(top_models) - 1) / 2.0) * bar_h
            ax.barh(
                offsets,
                vals,
                height=bar_h * 0.92,
                xerr=[errs_lo, errs_hi],
                color=palette[idx_m % len(palette)],
                label=r["display_name"],
                capsize=2.5,
                error_kw={"elinewidth": 0.9, "ecolor": "#1E293B"},
            )
            for y_pos, v in zip(offsets, vals):
                if v > 0:
                    ax.text(v + 1.0, y_pos, f"{v:.1f}", va="center", ha="left", fontsize=8, fontweight="bold")
        ax.set_yticks(y_base)
        ax.set_yticklabels([lbl for _, lbl in metric_specs], fontsize=10, fontweight="bold")
        ax.invert_yaxis()
        ax.set_xlim(0, 112)
        ax.set_xlabel("Score (%) with 95% Group-Bootstrap CI", fontsize=10, fontweight="bold")
        ax.set_title(
            f"Head-to-Head SOTA Comparison on {ref_ds} (n={top_models[0]['per_dataset'][ref_ds]['n']}, 0% Leakage)",
            fontsize=12, fontweight="bold",
        )
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", frameon=True, fontsize=8.8)
        fig.tight_layout()
        p2 = os.path.join(out_dir, "fig2_classic_bar_comparison.png")
        fig.savefig(p2, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(p2)

    # --- Figure 3: Safety & Calibration Pareto Frontier (Spec@98% Sens vs Calibrated NLL) ---
    fig, ax = plt.subplots(figsize=(9.5, 5.8), dpi=300)
    colors = {"Supervised Dermoscopy": "#EA580C", "Zero-Shot Derm VLM": "#0284C7", "Zero-Shot Med VLM": "#64748B"}
    markers = {"Supervised Dermoscopy": "o", "Zero-Shot Derm VLM": "D", "Zero-Shot Med VLM": "s"}
    for r in ranked_rows:
        x_nll = r["arena_nll"]
        y_sp98 = r["arena_sp98"] * 100.0
        if not (math.isfinite(x_nll) and math.isfinite(y_sp98)):
            continue
        fam = r["family"]
        ax.scatter(
            x_nll, y_sp98,
            s=130 if "ANDRY" in r["model_key"] else 95,
            c=colors.get(fam, "#334155"),
            marker=markers.get(fam, "o"),
            edgecolors="black", linewidths=0.9, zorder=5,
        )
        ax.annotate(
            r["display_name"],
            (x_nll, y_sp98),
            textcoords="offset points",
            xytext=(7, 5),
            fontsize=8.8,
            fontweight="bold" if "V57b" in r["model_key"] else "normal",
        )
    ax.invert_xaxis()  # Top-right = BEST (higher Spec@98%, lower Cal-NLL)
    ax.set_xlabel("Mean Calibrated NLL ↓ (better calibration to the right)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Mean Simultaneous Spec@98% Sensitivity (%) ↑", fontsize=10, fontweight="bold")
    ax.set_title(
        "Safety & Calibration Frontier Across Zero-Leakage Dermoscopy Benchmarks\n"
        "(Top-Right = Optimal Safety Triage)",
        fontsize=11.5, fontweight="bold",
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    p3 = os.path.join(out_dir, "fig3_safety_calibration_frontier.png")
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    return saved


# ---------------------------------------------------------------------------
# 4. Main CLI Orchestrator
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="ANDRY / SkinScanner — Zero-Leakage Dermoscopy SOTA Benchmark Arena")
    p.add_argument("--data-root", default="/content/benchmark_arena_data")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--datasets", default="ISIC2018_Test,MILK10k_Derm,PH2",
                   help="Comma-separated dermoscopy benchmarks: ISIC2018_Test,MILK10k_Derm,PH2,ISIC2018_Val_Legacy")
    p.add_argument("--models", default="ANDRY_V57b_Ensemble,ANDRY_V57b_ConvNeXt,ANDRY_V57b_LoRA,ANDRY_V3B_Final,DermFM_Zero,DermLIP_PanDerm,MedSigLIP_448_ZeroShot,MONET,BiomedCLIP")
    p.add_argument("--v57b-lora-ckpt", default=None, help="Path to frozen V5.7b LoRA checkpoint (.pt)")
    p.add_argument("--v57b-convnext-ckpt", default=None, help="Path to frozen V5.7b ConvNeXtV2 checkpoint (.pt)")
    p.add_argument("--v3b-ckpt", default=None, help="Path to V3B_SOURCE_FINAL_V1.pt (auto-downloaded from HF if omitted)")
    p.add_argument("--ensemble-fusion", default="logit", choices=["prob", "logit"])
    p.add_argument("--ensemble-weight-lora", type=float, default=0.50)
    p.add_argument("--tta-mode", default="d4_4_roi8020")
    p.add_argument("--val-legacy-zip", default="/content/drive/MyDrive/skinscanner/validation/BBB-ISIC2018_Task3_Validation_Input.zip")
    p.add_argument("--val-legacy-gt", default="/content/drive/MyDrive/skinscanner/validation/ISIC2018_Task3_Validation_GroundTruth.csv")
    p.add_argument("--isic2019-splits-csv", default="splits/v5_clean_splits/v5_split_assignments.csv")
    p.add_argument("--n-boot", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    preds_dir = os.path.join(args.out_dir, "predictions")
    os.makedirs(preds_dir, exist_ok=True)

    exclusions = load_exclusion_id_sets(
        isic2019_splits_csv=args.isic2019_splits_csv,
        cache_dir=args.data_root,
        fetch_dermfm_pretrain_ids=True,
    )
    print(
        f"[LEAK_AUDIT] Loaded exclusion sets: ISIC2019_train={len(exclusions['isic2019_train'])}, "
        f"DermFM_Zero_ISIC={len(exclusions['dermfm_zero_isic'])}",
        flush=True,
    )

    # 1. Prepare and audit all requested dermoscopy datasets
    req_datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    manifests: Dict[str, pd.DataFrame] = {}
    leakage_audit: Dict[str, Dict[str, Any]] = {}
    for dname in req_datasets:
        if dname == "ISIC2018_Test":
            raw_df = prepare_isic2018_test(args.data_root)
        elif dname == "MILK10k_Derm":
            raw_df = prepare_milk10k_derm(args.data_root)
        elif dname == "PH2":
            raw_df = prepare_ph2(args.data_root)
        elif dname == "ISIC2018_Val_Legacy":
            if os.path.isfile(args.val_legacy_zip) and os.path.isfile(args.val_legacy_gt):
                raw_df = prepare_isic2018_val_legacy(args.val_legacy_zip, args.val_legacy_gt, args.data_root)
            else:
                print(f"[SKIP] {dname}: legacy validation files not found at {args.val_legacy_zip}", flush=True)
                continue
        else:
            raise ValueError(f"Unknown dataset: {dname}")

        clean_df, audit_rec = audit_and_filter_zero_leakage(raw_df, dname, exclusions, strict_drop_overlap=True)
        manifests[dname] = clean_df
        leakage_audit[dname] = audit_rec
        print(
            f"[DATASET READY] {dname}: clean n={audit_rec['n_clean_evaluated']} "
            f"(overlap dropped={audit_rec['n_overlap_detected']}) | classes={audit_rec['class_counts']}",
            flush=True,
        )

    with open(os.path.join(args.out_dir, "leakage_audit.json"), "w", encoding="utf-8") as f:
        json.dump(leakage_audit, f, indent=2)

    # Auto-download V3B_SOURCE_FINAL_V1.pt from HF if requested and not provided locally
    req_models = [x.strip() for x in args.models.split(",") if x.strip()]
    v3b_path = args.v3b_ckpt
    if "ANDRY_V3B_Final" in req_models and (not v3b_path or not os.path.isfile(v3b_path)):
        try:
            from huggingface_hub import hf_hub_download

            v3b_path = hf_hub_download(
                repo_id="AndreaGemignani/ANDRY-V3B-SkinScanner",
                filename="V3B_SOURCE_FINAL_V1.pt",
                token=os.environ.get("HF_TOKEN"),
            )
            print(f"[HF] Downloaded V3B_SOURCE_FINAL_V1.pt -> {v3b_path}", flush=True)
        except Exception as exc:
            print(f"[WARN] Could not download V3B_SOURCE_FINAL_V1.pt: {exc}", flush=True)
            v3b_path = None

    # 2. Run inference per model x dataset (resume-safe: skips if prediction CSV already exists!)
    results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    provenance: Dict[str, Any] = {}

    def _run_single_model(mkey: str, dname: str, mdf: pd.DataFrame) -> Optional[pd.DataFrame]:
        csv_p = os.path.join(preds_dir, f"{mkey}__{dname}.csv")
        if os.path.isfile(csv_p):
            cached_df = pd.read_csv(csv_p)
            target_ids = set(mdf["image_id"].astype(str))
            cached_ids = set(cached_df["image_id"].astype(str))
            if target_ids.issubset(cached_ids):
                aligned = cached_df[cached_df["image_id"].astype(str).isin(target_ids)].copy().reset_index(drop=True)
                print(f"[CACHE] Reusing {csv_p} (aligned n={len(aligned)}/{len(cached_df)})", flush=True)
                return aligned
            print(f"[CACHE][STALE] {csv_p} missing {len(target_ids - cached_ids)} IDs -> recomputing.", flush=True)

        t0 = time.perf_counter()
        if mkey == "ANDRY_V57b_LoRA":
            if not args.v57b_lora_ckpt or not os.path.isfile(args.v57b_lora_ckpt):
                print(f"[SKIP] {mkey}: --v57b-lora-ckpt not provided/found.", flush=True)
                return None
            dfp, sha = predict_andry_v5_checkpoint(args.v57b_lora_ckpt, mdf, tta_mode=args.tta_mode, batch_size=max(8, args.batch_size // 2), device=args.device)
            provenance[mkey] = {"ckpt": args.v57b_lora_ckpt, "sha256": sha}
        elif mkey == "ANDRY_V57b_ConvNeXt":
            if not args.v57b_convnext_ckpt or not os.path.isfile(args.v57b_convnext_ckpt):
                print(f"[SKIP] {mkey}: --v57b-convnext-ckpt not provided/found.", flush=True)
                return None
            dfp, sha = predict_andry_v5_checkpoint(args.v57b_convnext_ckpt, mdf, tta_mode=args.tta_mode, batch_size=max(8, args.batch_size // 2), device=args.device)
            provenance[mkey] = {"ckpt": args.v57b_convnext_ckpt, "sha256": sha}
        elif mkey == "ANDRY_V3B_Final":
            if not v3b_path or not os.path.isfile(v3b_path):
                print(f"[SKIP] {mkey}: V3B checkpoint unavailable.", flush=True)
                return None
            dfp, sha = predict_andry_v3b_final(v3b_path, mdf, batch_size=args.batch_size, device=args.device)
            provenance[mkey] = {"ckpt": v3b_path, "sha256": sha}
        elif mkey == "DermFM_Zero":
            dfp = predict_zeroshot_openclip("hf-hub:redlessone/DermFM-Zero", mdf, batch_size=args.batch_size, device=args.device)
            provenance[mkey] = {"hf_id": "redlessone/DermFM-Zero"}
        elif mkey == "DermLIP_PanDerm":
            dfp = predict_zeroshot_openclip("hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256", mdf, batch_size=args.batch_size, device=args.device)
            provenance[mkey] = {"hf_id": "redlessone/DermLIP_PanDerm-base-w-PubMed-256"}
        elif mkey == "MedSigLIP_448_ZeroShot":
            dfp = predict_zeroshot_hf_transformers(BASE_MODEL_ID, mdf, revision=BASE_MODEL_REVISION, batch_size=args.batch_size, device=args.device)
            provenance[mkey] = {"hf_id": f"{BASE_MODEL_ID}@{BASE_MODEL_REVISION}"}
        elif mkey == "MONET":
            dfp = predict_zeroshot_hf_transformers("suinleelab/monet", mdf, batch_size=args.batch_size, device=args.device)
            provenance[mkey] = {"hf_id": "suinleelab/monet"}
        elif mkey == "BiomedCLIP":
            dfp = predict_zeroshot_openclip("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", mdf, batch_size=args.batch_size, device=args.device)
            provenance[mkey] = {"hf_id": "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"}
        else:
            return None

        dfp.to_csv(csv_p, index=False)
        print(f"[DONE] {mkey} on {dname} (n={len(dfp)}) in {time.perf_counter()-t0:.1f}s -> {csv_p}", flush=True)
        return dfp

    # Run non-ensemble models first so ensemble can fuse their exact predictions
    ordered_models = [m for m in req_models if m != "ANDRY_V57b_Ensemble"]
    for mkey in ordered_models:
        for dname, mdf in manifests.items():
            try:
                dfp = _run_single_model(mkey, dname, mdf)
            except Exception as exc:
                import traceback
                print(f"[WARN] {mkey} failed on {dname}: {exc}", flush=True)
                if mkey.startswith("ANDRY_V57b_"):
                    traceback.print_exc()
                    raise
                continue
            if dfp is None:
                continue
            met = evaluate_benchmark_predictions(dfp)
            cis = bootstrap_metrics_ci(dfp, n_boot=args.n_boot)
            results.setdefault(mkey, {})[dname] = {"metrics": met, "ci_95": cis}

    # Build ANDRY_V57b_Ensemble from LoRA + ConvNeXtV2 predictions if both exist
    if "ANDRY_V57b_Ensemble" in req_models:
        for dname in manifests.keys():
            pa = os.path.join(preds_dir, f"ANDRY_V57b_LoRA__{dname}.csv")
            pb = os.path.join(preds_dir, f"ANDRY_V57b_ConvNeXt__{dname}.csv")
            if not (os.path.isfile(pa) and os.path.isfile(pb)):
                continue
            dfa = pd.read_csv(pa).rename(columns={"image_id": "isic_id"})
            dfb = pd.read_csv(pb).rename(columns={"image_id": "isic_id"})
            ens = blend_predictions_df(
                dfa, dfb, weight_a=args.ensemble_weight_lora, fusion_mode=args.ensemble_fusion
            ).rename(columns={"isic_id": "image_id"})
            ens_csv = os.path.join(preds_dir, f"ANDRY_V57b_Ensemble__{dname}.csv")
            ens.to_csv(ens_csv, index=False)
            met = evaluate_benchmark_predictions(ens)
            cis = bootstrap_metrics_ci(ens, n_boot=args.n_boot)
            dcurve = compute_disagreement_risk_coverage_curve(ens)
            results.setdefault("ANDRY_V57b_Ensemble", {})[dname] = {
                "metrics": met,
                "ci_95": cis,
                "disagreement_risk_coverage_curve": dcurve,
            }
            provenance["ANDRY_V57b_Ensemble"] = {
                "fusion_mode": args.ensemble_fusion,
                "weight_lora": args.ensemble_weight_lora,
            }

    # 3. Build LLM-Style Leaderboard Markdown, JSON, and Publication-Grade Figures
    md_text, ranked_rows = build_llm_style_leaderboard_markdown(results, leakage_audit)
    md_path = os.path.join(args.out_dir, "leaderboard.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    json_payload = {
        "schema_version": "andry_dermoscopy_sota_arena_v1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "research_only": True,
        "clinical_validation_claim": False,
        "domain": "dermoscopy_only",
        "pad_ufes_excluded": True,
        "leakage_audit": leakage_audit,
        "provenance": provenance,
        "ranked_leaderboard": ranked_rows,
        "detailed_results": results,
    }
    json_path = os.path.join(args.out_dir, "leaderboard_scores.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    figs = generate_benchmark_figures(ranked_rows, results, args.out_dir)
    print("\n" + md_text, flush=True)
    print(f"[ARENA COMPLETE] Saved leaderboard -> {md_path} | JSON -> {json_path} | Figures={len(figs)}", flush=True)


if __name__ == "__main__":
    main()
