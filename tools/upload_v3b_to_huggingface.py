"""Upload the canonical ANDRY V3B checkpoint and provenance files to Hugging Face Hub.

Run from Colab after mounting Google Drive and authenticating with a WRITE token.
By default the script creates a PRIVATE staging model repository. Make it public
only after the MedSigLIP / HAI-DEF distribution requirements are fully satisfied.
Raw datasets are never uploaded.
"""

from pathlib import Path
import os
from huggingface_hub import HfApi, login, create_repo, whoami

BACKUP_ROOT = Path(
    os.environ.get(
        "ANDRY_BACKUP_ROOT",
        "/content/drive/MyDrive/skinscanner/RUNPOD_CANONICAL_BACKUP_2026-08-28",
    )
)

FINAL = BACKUP_ROOT / "V3" / "training" / "V3B_SOURCE_FINAL_V1"

FILES = [
    (FINAL / "V3B_SOURCE_FINAL_V1.pt", "V3B_SOURCE_FINAL_V1.pt"),
    (FINAL / "V3B_SOURCE_FINAL_V1_sha256.json", "provenance/V3B_SOURCE_FINAL_V1_sha256.json"),
    (FINAL / "FROZEN_MODEL_LOCK.json", "provenance/FROZEN_MODEL_LOCK.json"),
    (FINAL / "V3B_SOURCE_FINAL_V1_model_card.json", "provenance/V3B_SOURCE_FINAL_V1_model_card.json"),
    (FINAL / "train_history.csv", "provenance/train_history.csv"),
    (FINAL / "isic2018_validation_holdout_metrics.json", "metrics/isic2018_validation_holdout_metrics.json"),
    (FINAL / "feature_exports" / "pad_ufes20_readonly" / "pad_readonly_metrics.json", "metrics/pad_readonly_metrics.json"),
    (BACKUP_ROOT / "V3" / "training" / "V3B_FROZEN_OUTER_CV_V1" / "pooled_oof_metrics.json", "metrics/stage12_pooled_oof_metrics.json"),
    (BACKUP_ROOT / "V3" / "training" / "V3B_FROZEN_OUTER_CV_V1" / "pooled_oof_group_bootstrap_95ci.json", "metrics/stage12_group_bootstrap_95ci.json"),
]

missing = [str(src) for src, _ in FILES if not src.exists()]
if missing:
    raise FileNotFoundError("Missing canonical files:\n- " + "\n- ".join(missing))

token = os.environ.get("HF_TOKEN")
login(token=token) if token else login()

hf_user = whoami()["name"]
HF_REPO_ID = os.environ.get("ANDRY_HF_REPO", f"{hf_user}/ANDRY-V3B-SkinScanner")
HF_PRIVATE = os.environ.get("ANDRY_HF_PRIVATE", "1") != "0"

create_repo(HF_REPO_ID, repo_type="model", exist_ok=True, private=HF_PRIVATE)
api = HfApi()

for src, remote_path in FILES:
    print(f"Uploading {src.name} -> {remote_path}")
    api.upload_file(
        path_or_fileobj=str(src),
        path_in_repo=remote_path,
        repo_id=HF_REPO_ID,
        repo_type="model",
        commit_message=f"Upload {remote_path}",
    )

print("\nUpload complete:")
print(f"https://huggingface.co/{HF_REPO_ID}")
print("Repository privacy:", "PRIVATE staging" if HF_PRIVATE else "PUBLIC")
