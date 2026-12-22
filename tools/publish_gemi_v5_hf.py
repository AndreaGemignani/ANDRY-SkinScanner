#!/usr/bin/env python3
"""
Publish the frozen GEMI V5 (V5.7b Cross-Architecture Ensemble) weights, provenance,
verified evaluation reports, visual assets, and Model Card to Hugging Face Hub.

Research only. Not clinically validated. Not a medical device.
MedSigLIP-derived weights remain subject to Google's Health AI Developer Foundations
(HAI-DEF) Terms of Use.

Defaults to PRIVATE staging (`--public` explicitly switches to public + gated='auto').
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import List, Tuple

from huggingface_hub import HfApi, create_repo, whoami

CANONICAL_SHA256 = {
    "lora": "520d4bec1de414b26a77fe70f7b174e71837cbeb32ba9b11d138afff15f6706b",
    "convnext": "48d8394585bc01a606853c149377fe738f6b7be11a396d6e0f78c725dc9d1890",
}


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload frozen GEMI V5 release to Hugging Face Hub")
    parser.add_argument("--repo-id", default="AndreaGemignani/GEMI-V5-SkinScanner", help="Target HF model repo ID")
    parser.add_argument("--lora-ckpt", required=True, help="Local path to frozen MedSigLIP-LoRA V5_SOURCE_FINAL.pt")
    parser.add_argument("--convnext-ckpt", required=True, help="Local path to frozen ConvNeXtV2 V5_SOURCE_FINAL.pt")
    parser.add_argument("--manifest", required=True, help="Path to V57b_FROZEN_RELEASE_MANIFEST.json")
    parser.add_argument("--lockbox-report", required=True, help="Path to Lockbox Fold 5 ensemble_verification_report.json")
    parser.add_argument("--provenance-dir", required=True, help="Directory with run_config/epoch_history/sha256 provenance JSON/CSV files")
    parser.add_argument("--model-card", required=True, help="Path to Hugging Face README.md model card")
    parser.add_argument("--repo-root", default=".", help="Path to ANDRY-SkinScanner git repository root")
    parser.add_argument("--public", action="store_true", help="Create/update as PUBLIC + gated='auto' (default: PRIVATE staging)")
    args = parser.parse_args()

    token = os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_WRITE_TOKEN (with write permissions) or HF_TOKEN environment variable is required.")

    repo_root = Path(args.repo_root).resolve()
    lora_path = Path(args.lora_ckpt).resolve()
    convnext_path = Path(args.convnext_ckpt).resolve()
    manifest_path = Path(args.manifest).resolve()
    lockbox_path = Path(args.lockbox_report).resolve()
    prov_dir = Path(args.provenance_dir).resolve()
    card_path = Path(args.model_card).resolve()

    # 1. Cryptographic SHA-256 verification before any upload
    print("[1/4] Verifying canonical SHA-256 digests of frozen checkpoints...")
    lora_sha = sha256_file(lora_path)
    cn_sha = sha256_file(convnext_path)
    if lora_sha != CANONICAL_SHA256["lora"]:
        raise ValueError(f"LoRA SHA-256 mismatch! expected={CANONICAL_SHA256['lora']} got={lora_sha}")
    if cn_sha != CANONICAL_SHA256["convnext"]:
        raise ValueError(f"ConvNeXt SHA-256 mismatch! expected={CANONICAL_SHA256['convnext']} got={cn_sha}")
    print(f"  [OK] gemi_v5_lora.pt     SHA-256 = {lora_sha}")
    print(f"  [OK] gemi_v5_convnext.pt SHA-256 = {cn_sha}")

    # 2. Assemble deterministic upload manifest
    files: List[Tuple[Path, str]] = [
        (card_path, "README.md"),
        (repo_root / "NOTICE", "NOTICE"),
        (repo_root / "MODEL_RELEASE.md", "MODEL_RELEASE.md"),
        (lora_path, "weights/gemi_v5_lora.pt"),
        (convnext_path, "weights/gemi_v5_convnext.pt"),
        (manifest_path, "provenance/GEMI_V5_FROZEN_RELEASE_MANIFEST.json"),
        (prov_dir / "lora_epoch_history.csv", "provenance/lora_epoch_history.csv"),
        (prov_dir / "lora_run_config.json", "provenance/lora_run_config.json"),
        (prov_dir / "lora_sha256.json", "provenance/lora_sha256.json"),
        (prov_dir / "convnext_epoch_history.csv", "provenance/convnext_epoch_history.csv"),
        (prov_dir / "convnext_run_config.json", "provenance/convnext_run_config.json"),
        (prov_dir / "convnext_sha256.json", "provenance/convnext_sha256.json"),
        (lockbox_path, "metrics/lockbox_fold5_ensemble_verification_report.json"),
        (repo_root / "docs" / "benchmark" / "leaderboard_7Models.md", "metrics/sota_benchmark_arena_leaderboard.md"),
        (repo_root / "docs" / "assets" / "gemi_v5_sota_scorecard.png", "docs/assets/gemi_v5_sota_scorecard.png"),
        (repo_root / "docs" / "assets" / "gemi_v5_pipeline_walkthrough.png", "docs/assets/gemi_v5_pipeline_walkthrough.png"),
        (repo_root / "docs" / "assets" / "gemi_v5_forensic_matrix.png", "docs/assets/gemi_v5_forensic_matrix.png"),
        (repo_root / "docs" / "GEMI_V5_Technical_Report.md", "docs/GEMI_V5_Technical_Report.md"),
        (repo_root / "docs" / "ANDRY_V57b_Pipeline_Inferenza_e_Simulazione_Visiva.pdf", "docs/GEMI_V5_Pipeline_Visual_Simulation.pdf"),
    ]

    missing = [str(src) for src, _ in files if not src.is_file()]
    if missing:
        raise FileNotFoundError("Missing files for HF release:\n- " + "\n".join(missing))

    # 3. Create/configure repo
    user = whoami(token=token)["name"]
    is_private = not args.public
    print(f"[2/4] Authenticated as {user}. Ensuring repo {args.repo_id} (private={is_private})...")
    create_repo(
        repo_id=args.repo_id,
        repo_type="model",
        exist_ok=True,
        private=is_private,
        token=token,
    )

    api = HfApi(token=token)
    if args.public:
        api.update_repo_settings(repo_id=args.repo_id, repo_type="model", gated="auto")

    # 4. Upload files cleanly
    print(f"[3/4] Uploading {len(files)} files to https://huggingface.co/{args.repo_id} ...")
    for src, dst in files:
        size_mb = src.stat().st_size / (1024 * 1024)
        print(f"  -> {dst} ({size_mb:.2f} MB)")
        api.upload_file(
            path_or_fileobj=str(src),
            path_in_repo=dst,
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Publish GEMI V5 artifact: {dst}",
        )

    # 5. Post-upload remote LFS SHA-256 verification
    print("[4/4] Verifying remote LFS SHA-256 metadata on Hugging Face Hub...")
    info = api.model_info(repo_id=args.repo_id, files_metadata=True)
    remote_shas = {}
    for sib in info.siblings:
        if sib.rfilename in ("weights/gemi_v5_lora.pt", "weights/gemi_v5_convnext.pt"):
            remote_sha = sib.lfs.sha256 if getattr(sib, "lfs", None) else None
            remote_shas[sib.rfilename] = remote_sha
            print(f"  [REMOTE LFS] {sib.rfilename} -> sha256={remote_sha}")

    if remote_shas.get("weights/gemi_v5_lora.pt") != CANONICAL_SHA256["lora"]:
        raise RuntimeError(f"Remote LFS SHA-256 verification failed for lora: {remote_shas}")
    if remote_shas.get("weights/gemi_v5_convnext.pt") != CANONICAL_SHA256["convnext"]:
        raise RuntimeError(f"Remote LFS SHA-256 verification failed for convnext: {remote_shas}")

    print("\n=== GEMI V5 HUGGING FACE STAGING COMPLETE ===")
    print(f"URL:        https://huggingface.co/{args.repo_id}")
    print(f"Visibility: {'PRIVATE staging' if is_private else 'PUBLIC + gated(auto)'}")
    print("Remote LFS SHA-256 verification: 2/2 EXACT MATCH")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
